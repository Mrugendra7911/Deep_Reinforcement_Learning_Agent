# trading_env_v2.py - Production-Grade RL Trading Environment
"""
HARD RULES (Research framework v2 Design):
❌ No unrealized PnL reward
❌ No time penalties
❌ No win streak bonuses
❌ No SL/TP inside action space (handled by risk engine)
❌ No dynamic position sizing from RL
❌ No termination except end-of-data or bankruptcy

✅ Sparse reward (close-only)
✅ Convex utility
✅ Persistent DD penalty (capped)
✅ Regime gating
✅ Clean <60 line step()
"""

from __future__ import annotations
import numpy as np
import math
from typing import Optional, Tuple

try:
    import gymnasium as gym
    from gymnasium import spaces
    _GYMNASIUM = True
except ImportError:
    import gym
    from gym import spaces
    _GYMNASIUM = False


class ForexTradingEnvV2(gym.Env):
    """
    Production RL Trading Environment - V2
    
    Key Design Principles (Research framework approved):
    1. Sparse reward - only signal on trade close
    2. Convex asymmetric utility
    3. Persistent drawdown penalty (capped)
    4. Regime-aware execution gating
    5. No termination on drawdown
    6. Simple action space: {WAIT, LONG, SHORT}
    """
    
    metadata = {"render_modes": ["human"]}
    
    def __init__(
        self,
        df,
        feature_columns,
        regime_classifier=None,
        window_size: int = 30,
        pip_value: float = 0.0001,
        spread_pips: float = 1.0,
        initial_balance: float = 10000.0,
        sl_pips: float = 40.0,           # Fixed SL (Layer C responsibility)
        tp_pips: float = 80.0,           # Fixed TP (2:1 R:R)
        random_start: bool = True,
        min_episode_steps: int = 200,
    ):
        super().__init__()
        
        # Data
        self.df = df.reset_index(drop=True)
        self.n_steps = len(self.df)
        self.feature_columns = list(feature_columns)
        self.window_size = int(window_size)
        
        # Regime classifier (Layer A)
        self.regime_classifier = regime_classifier
        self.regime_scalers = {
            'TREND': 1.0,
            'VOLATILE': 0.7,   # Discount noisy wins
            'RANGE': 0.5,
            'DEAD': 0.0
        }
        
        # Market parameters
        self.pip_value = float(pip_value)
        self.spread_pips = float(spread_pips)
        self.initial_balance = float(initial_balance)
        
        # Fixed risk parameters (no RL control)
        self.sl_pips = float(sl_pips)
        self.tp_pips = float(tp_pips)
        
        # Episode control
        self.random_start = bool(random_start)
        self.min_episode_steps = int(min_episode_steps)
        
        # Action space: {0: WAIT, 1: LONG, 2: SHORT}
        self.action_space = spaces.Discrete(3)
        
        # Observation space: window of features
        n_features = len(self.feature_columns)
        obs_shape = (self.window_size, n_features)
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=obs_shape,
            dtype=np.float32
        )
        
        # State (initialized in reset)
        self.current_step = 0
        self.equity = 0.0
        self.peak_equity = 0.0
        self.position = 0  # 0=flat, 1=long, -1=short
        self.entry_price = None
        self.sl_price = None
        self.tp_price = None
        self.current_regime = None
        
    def reset(self, seed=None, options=None):
        """Reset environment to random starting point"""
        super().reset(seed=seed)
        
        # Random start point
        if self.random_start:
            max_start = self.n_steps - self.min_episode_steps - self.window_size - 1
            self.current_step = self.np_random.integers(self.window_size, max_start)
        else:
            self.current_step = self.window_size
        
        # Initialize state
        self.equity = self.initial_balance
        self.peak_equity = self.initial_balance
        self.position = 0
        self.entry_price = None
        self.sl_price = None
        self.tp_price = None
        self.current_regime = None
        
        obs = self._get_observation()
        info = {}
        
        if _GYMNASIUM:
            return obs, info
        else:
            return obs
    
    def step(self, action: int) -> Tuple:
        """
        Execute one step (Research <60 line blueprint)
        """
        # 1) Advance market & check SL/TP
        reward = 0.0
        trade_closed_with_pnl = self._advance_market()
        
        # 2) Convex reward on trade close
        if trade_closed_with_pnl is not None:
            reward = self._calculate_convex_reward(trade_closed_with_pnl)
        
        # 3) Persistent drawdown penalty (capped)
        current_dd = self._calculate_drawdown()
        reward -= self._dd_penalty(current_dd)
        
        # 4) Clip reward (research: prevent Q-function explosions)
        reward = np.clip(reward, -10.0, 10.0)
        
        # 5) Execute new action if flat
        if self.position == 0:
            self._execute_action(action)
        
        # 6) Advance time
        self.current_step += 1
        
        # 7) Termination conditions
        done = self._check_done()
        
        # 8) Observation & info
        obs = self._get_observation()
        info = self._get_info()
        
        if _GYMNASIUM:
            return obs, reward, done, False, info
        else:
            return obs, reward, done, info
    
    def _advance_market(self) -> Optional[float]:
        """
        Advance to next bar, check SL/TP hit.
        Returns realized PnL in pips if trade closed, else None.
        """
        if self.position == 0:
            return None
        
        # Get current bar
        high = self.df.loc[self.current_step, 'High']
        low = self.df.loc[self.current_step, 'Low']
        close = self.df.loc[self.current_step, 'Close']
        
        # Check SL/TP hit (conservative: assume SL hits first if both touched)
        if self.position == 1:  # Long
            if low <= self.sl_price:
                return self._close_position(self.sl_price, hit_sl=True)
            elif high >= self.tp_price:
                return self._close_position(self.tp_price, hit_tp=True)
        else:  # Short
            if high >= self.sl_price:
                return self._close_position(self.sl_price, hit_sl=True)
            elif low <= self.tp_price:
                return self._close_position(self.tp_price, hit_tp=True)
        
        # If end of data, close at close price
        if self.current_step >= self.n_steps - 2:
            return self._close_position(close, forced=True)
        
        return None
    
    def _execute_action(self, action: int):
        """
        Execute action if regime allows trading.
        research: Gate execution, not environment progression.
        """
        if action == 0:  # WAIT
            return
        
        # Get current regime
        self.current_regime = self._get_regime()
        
        # Gate trading based on regime
        if self.current_regime in ['DEAD', 'RANGE']:
            # Don't trade, but don't freeze environment
            return
        
        # Get entry price
        close = self.df.loc[self.current_step, 'Close']
        
        if action == 1:  # LONG
            self.position = 1
            self.entry_price = close + (self.spread_pips * self.pip_value)  # Pay spread
            self.sl_price = self.entry_price - (self.sl_pips * self.pip_value)
            self.tp_price = self.entry_price + (self.tp_pips * self.pip_value)
        elif action == 2:  # SHORT
            self.position = -1
            self.entry_price = close - (self.spread_pips * self.pip_value)  # Pay spread
            self.sl_price = self.entry_price + (self.sl_pips * self.pip_value)
            self.tp_price = self.entry_price - (self.tp_pips * self.pip_value)
    
    def _close_position(self, exit_price: float, hit_sl=False, hit_tp=False, forced=False) -> float:
        """Close position and return realized PnL in pips"""
        if self.position == 0:
            return None
        
        # Calculate P&L in pips
        price_diff = (exit_price - self.entry_price) * self.position
        pnl_pips = price_diff / self.pip_value
        
        # Update equity
        pnl_usd = pnl_pips * 10.0  # Rough: $10 per pip for 1 lot
        self.equity += pnl_usd
        
        # Update peak
        if self.equity > self.peak_equity:
            self.peak_equity = self.equity
        
        # Reset position
        self.position = 0
        self.entry_price = None
        self.sl_price = None
        self.tp_price = None
        
        return pnl_pips
    
    def _calculate_convex_reward(self, realized_pips: float) -> float:
        """
        Research convex utility function.
        - Asymmetric loss penalty (2x)
        - Diminishing returns for wins
        - Regime-scaled
        """
        # Normalize
        R = realized_pips / 100.0
        
        # Convex utility
        if R > 0:
            reward = math.sqrt(abs(R))
            
            # Regime scaling (only for wins)
            if self.current_regime:
                regime_scaler = self.regime_scalers.get(self.current_regime, 0.7)
                reward *= regime_scaler
        else:
            # Asymmetric loss penalty
            reward = -2.0 * abs(R)
        
        return reward
    
    def _calculate_drawdown(self) -> float:
        """Current drawdown as fraction"""
        if self.peak_equity <= 0:
            return 0.0
        dd = (self.peak_equity - self.equity) / self.peak_equity
        return max(0.0, dd)
    
    def _dd_penalty(self, current_dd: float) -> float:
        """
        Persistent drawdown penalty (capped).
        research: Prevent DD from dominating learning late in episodes.
        """
        penalty = 5.0 * current_dd
        return min(penalty, 2.0)  # Cap at 2.0
    
    def _get_regime(self) -> str:
        """Predict current regime using classifier"""
        if self.regime_classifier is None:
            return 'VOLATILE'  # Default if no classifier
        
        # Extract features (simplified - use actual feature extraction in production)
        try:
            from utils.reward_utils import extract_regime_features
            features = extract_regime_features(self.df, self.current_step)
            
            if features is None:
                return 'VOLATILE'
            
            # Convert to array
            feature_array = np.array([
                features['atr_14'],
                features['atr_percentile_50'],
                features['bb_width'],
                features['returns_std_24'],
                features['ma_spread_20_50'],
                features['ma_slope_20'],
                features['directional_consistency'],
                features['volume_ratio'],
                features['session']
            ])
            
            regime = self.regime_classifier.predict(feature_array)
            return regime
        except Exception as e:
            # Fallback if feature extraction fails
            return 'VOLATILE'
    
    def _get_observation(self) -> np.ndarray:
        """Get windowed observation"""
        start = self.current_step - self.window_size
        end = self.current_step
        
        obs = self.df.loc[start:end-1, self.feature_columns].values
        return obs.astype(np.float32)
    
    def _check_done(self) -> bool:
        """
        Termination conditions (Research framework rules):
        1. End of data ✅
        2. Bankruptcy (equity ≤ 0) ✅
        3. NO drawdown termination ❌
        """
        # End of data
        if self.current_step >= self.n_steps - 1:
            return True
        
        # Bankruptcy (hard physics constraint)
        if self.equity <= 0:
            return True
        
        return False
    
    def _get_info(self) -> dict:
        """Diagnostic info"""
        return {
            'equity': float(self.equity),
            'position': int(self.position),
            'regime': self.current_regime,
            'drawdown': float(self._calculate_drawdown()),
            'step': int(self.current_step)
        }

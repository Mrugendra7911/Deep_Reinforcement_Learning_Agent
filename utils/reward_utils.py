"""
Helper functions for Research production-grade reward system
"""

import math


def calculate_convex_reward(
    realized_pips: float,
    current_drawdown: float,
    regime: str,
    regime_scalers: dict,
    trade_closed: bool,
    consecutive_wins: int = 0
) -> tuple[float, int]:
    """
    Research convex utility reward function.
    
    Key properties:
    - Sparse: Only reward on trade close
    - Convex: Asymmetric loss penalty  
    - Regime-aware: Scale by market conditions
    - Persistent DD penalty: Drawdown always hurts
    
    Args:
        realized_pips: Realized P&L in pips (only when trade closes)
        current_drawdown: Current drawdown as fraction (0.0 - 1.0)
        regime: Current market regime ('TREND', 'VOLATILE', etc.)
        regime_scalers: Regime scaling factors
        trade_closed: Whether a trade just closed
        consecutive_wins: Current win streak
        
    Returns:
        (reward, new_consecutive_wins)
    """
    
    if not trade_closed:
        # CRITICAL: No noise while trade is open
        # Only persistent DD penalty applies
        reward = -5.0 * current_drawdown
        return reward, consecutive_wins
    
    # Normalize to roughly [-1, 1] range
    R = realized_pips / 100.0
    
    # Convex utility function (Research framework design)
    if R > 0:
        # Diminishing returns for wins
        base_reward = math.sqrt(abs(R))
        consecutive_wins += 1
    else:
        # Asymmetric loss penalty (2x worse than gains)
        base_reward = -2.0 * abs(R)
        consecutive_wins = 0
    
    # Regime scaling (only positive rewards)
    regime_scaler = regime_scalers.get(regime, 0.7)  # Default to VOLATILE
    if base_reward > 0:
        base_reward *= regime_scaler
    
    # Persistent drawdown penalty (always applies)
    dd_penalty = 5.0 * current_drawdown
    
    # Final reward
    reward = base_reward - dd_penalty
    
    return reward, consecutive_wins


def extract_regime_features(df, current_step: int) -> dict:
    """
    Extract features for regime classification from current state.
    
    Returns dict that regime classifier expects.
    """
    
    if current_step < 50:
        # Not enough history, return defaults
        return None
    
    features = {}
    
    # Extract same features used in training
    features['atr_14'] = df.loc[current_step, 'atr_14']
    
    # ATR percentile
    atr_window = df.loc[max(0, current_step-50):current_step, 'atr_14']
    atr_val = features['atr_14']
    features['atr_percentile_50'] = (
        (atr_val - atr_window.min()) / (atr_window.max() - atr_window.min() + 1e-8)
    )
    
    # BB width
    features['bb_width'] = (
        (df.loc[current_step, 'bb_upper'] - df.loc[current_step, 'bb_lower']) / 
        df.loc[current_step, 'Close']
    )
    
    # Recent volatility
    returns = df.loc[max(0, current_step-24):current_step, 'Close'].pct_change()
    features['returns_std_24'] = returns.std()
    
    # MA spread
    features['ma_spread_20_50'] = (
        (df.loc[current_step, 'ma_20'] - df.loc[current_step, 'ma_50']) / 
        df.loc[current_step, 'Close']
    )
    
    # MA slope
    if current_step >= 5:
        ma_diff = df.loc[current_step, 'ma_20'] - df.loc[current_step-5, 'ma_20']
        features['ma_slope_20'] = ma_diff / df.loc[current_step-5, 'ma_20']
    else:
        features['ma_slope_20'] = 0.0
    
    # Directional consistency
    if current_step >= 20:
        returns_20 = df.loc[current_step-20:current_step, 'Close'].diff()
        features['directional_consistency'] = (
            abs(returns_20.sum()) / (abs(returns_20).sum() + 1e-8)
        )
    else:
        features['directional_consistency'] = 0.5
    
    # Volume ratio (if available)
    if 'Volume' in df.columns:
        vol_window = df.loc[max(0, current_step-20):current_step, 'Volume']
        features['volume_ratio'] = (
            df.loc[current_step, 'Volume'] / (vol_window.mean() + 1e-8)
        )
    else:
        features['volume_ratio'] = 1.0
    
    # Session
    hour = df.index[current_step].hour if hasattr(df.index[current_step], 'hour') else 12
    if 8 <= hour < 12:
        features['session'] = 0  # London
    elif 12 <= hour < 16:
        features['session'] = 1  # NY
    elif 0 <= hour < 8:
        features['session'] = 2  # Asian
    else:
        features['session'] = 3  # Off-hours
    
    return features

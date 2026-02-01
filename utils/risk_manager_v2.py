"""
Risk Management Engine (Layer C) - Rule-Based

CRITICAL FIX (research): Cap risk, not notional size!
"""

import numpy as np
from typing import Tuple, Dict


class RiskEngine:
    """
    Rule-based risk management. NO LEARNING.
    
    Responsibilities:
    - Position sizing (volatility-scaled)
    - SL/TP calculation (ATR-based)
    - Trade limits and cooldowns
    - Session filtering
    """
    
    def __init__(self, config: Dict = None):
        """
        Initialize with production-ready defaults.
        
        Research framework recommended:
        - 0.5% risk per trade (conservative)
        - 2.0× ATR for SL (balanced)
        - Risk:Reward = 2:1
        """
        config = config or {}
        
        # Position sizing
        self.fixed_risk_pct = config.get('risk_per_trade_pct', 0.005)  # 0.5%
        self.max_risk_usd = config.get('max_risk_usd', 100.0)  # Hard cap
        
        # SL/TP parameters
        self.atr_sl_multiplier = config.get('atr_sl_multiplier', 2.0)  # 2× ATR
        self.risk_reward_ratio = config.get('risk_reward_ratio', 2.0)  # TP = 2×SL
        
        # Trade limits
        self.max_trades_per_day = config.get('max_trades_per_day', 3)
        self.max_consecutive_losses = config.get('max_consecutive_losses', 3)
        self.cooldown_after_loss_hours = config.get('cooldown_after_loss_hours', 4)
        
        # Logging
        self.rejected_trades = []  # research: log rejections for diagnostics
    
    def calculate_position_size(
        self,
        equity: float,
        atr: float,
        pip_value: float = 0.0001
    ) -> float:
        """
        Volatility-scaled position sizing.
        
        CRITICAL FIX: Cap RISK, not notional exposure!
        
        Args:
            equity: Current account equity
            atr: Current ATR value
            pip_value: Pip size (0.0001 for EUR/USD)
            
        Returns:
            position_size: In standard lots
        """
        
        # Risk in USD
        risk_usd = equity * self.fixed_risk_pct
        
        # Apply hard cap (Research framework fix)
        risk_usd = min(risk_usd, self.max_risk_usd)
        
        # SL distance in pips
        sl_pips = (atr * self.atr_sl_multiplier) / pip_value
        
        # Position size to risk exactly risk_usd on this SL
        lot_value_per_pip = 10.0  # Standard lot
        position_size = risk_usd / (sl_pips * lot_value_per_pip)
        
        # Floor at minimum
        position_size = max(position_size, 0.01)  # Min 0.01 lots
        
        return position_size
    
    def calculate_sl_tp(
        self,
        entry_price: float,
        atr: float,
        direction: int,
        pip_value: float = 0.0001
    ) -> Tuple[float, float]:
        """
        Calculate SL and TP based on ATR.
        
        Fixed approach (no learning):
        - SL = 2.0× ATR
        - TP = 2.0× SL (4.0× ATR)
        
        Args:
            entry_price: Entry price
            atr: Current ATR
            direction: 1 for long, -1 for short
            pip_value: Pip size
            
        Returns:
            (sl_price, tp_price)
        """
        
        sl_distance = atr * self.atr_sl_multiplier
        tp_distance = sl_distance * self.risk_reward_ratio
        
        if direction == 1:  # Long
            sl = entry_price - sl_distance
            tp = entry_price + tp_distance
        else:  # Short
            sl = entry_price + sl_distance
            tp = entry_price - tp_distance
        
        return sl, tp
    
    def should_allow_trade(
        self,
        hour: int,
        trades_today: int,
        consecutive_losses: int,
        hours_since_loss: float,
        regime: str
    ) -> Tuple[bool, str]:
        """
        Gate-keeping: enforce hard constraints.
        
        research: Log rejection reason for diagnostics!
        
        Returns:
            (allowed, reason)
        """
        
        # Check session (London/NY only: 8-16 UTC)
        if not (8 <= hour <= 16):
            reason = f"Outside trading hours ({hour}h)"
            self.rejected_trades.append({'reason': reason, 'hour': hour})
            return False, reason
        
        # Check daily limit
        if trades_today >= self.max_trades_per_day:
            reason = f"Max trades/day reached ({trades_today})"
            self.rejected_trades.append({'reason': reason})
            return False, reason
        
        # Check cooldown after loss
        if hours_since_loss < self.cooldown_after_loss_hours:
            reason = f"Cooldown active ({hours_since_loss:.1f}h < {self.cooldown_after_loss_hours}h)"
            self.rejected_trades.append({'reason': reason})
            return False, reason
        
        # Check consecutive losses
        if consecutive_losses >= self.max_consecutive_losses:
            reason = f"Max consecutive losses ({consecutive_losses})"
            self.rejected_trades.append({'reason': reason})
            return False, reason
        
        # Check regime (should already be filtered, but double-check)
        if regime not in ['TREND', 'VOLATILE']:
            reason = f"Unfavorable regime ({regime})"
            self.rejected_trades.append({'reason': reason, 'regime': regime})
            return False, reason
        
        return True, "OK"
    
    def get_rejection_stats(self) -> Dict:
        """
        Diagnostic: why are trades being rejected?
        
        Research framework recommendation for debugging undertrading.
        """
        if not self.rejected_trades:
            return {'total_rejections': 0}
        
        from collections import Counter
        reasons = [r['reason'] for r in self.rejected_trades]
        reason_counts = Counter(reasons)
        
        return {
            'total_rejections': len(self.rejected_trades),
            'by_reason': dict(reason_counts),
            'rejection_rate': len(self.rejected_trades) / (len(self.rejected_trades) + 1)  # Approximate
        }
    
    def reset_rejection_log(self):
        """Clear rejection log (call at start of each fold)"""
        self.rejected_trades = []

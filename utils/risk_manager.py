"""
Risk management utilities for position sizing and equity protection.
"""

import numpy as np
from typing import Dict, Optional


class RiskManager:
    """
    Manages position sizing, drawdown limits, and risk metrics.
    """
    
    def __init__(
        self,
        initial_equity: float = 10000.0,
        risk_per_trade_pct: float = 0.02,
        max_position_pct: float = 0.10,
        max_drawdown_pct: float = 0.20,
        max_daily_loss_pct: float = 0.05,
        pip_value: float = 0.0001,
        lot_size: float = 100000.0
    ):
        """
        Initialize risk manager.
        
        Args:
            initial_equity: Starting equity in USD
            risk_per_trade_pct: Risk per trade as percentage of equity (0.02 = 2%)
            max_position_pct: Max position size as percentage of equity (0.10 = 10%)
            max_drawdown_pct: Max drawdown from peak before stopping (0.20 = 20%)
            max_daily_loss_pct: Max daily loss percentage (0.05 = 5%)
            pip_value: Price per pip (0.0001 for most forex pairs)
            lot_size: Units per lot (100000 for standard lot)
        """
        self.initial_equity = initial_equity
        self.current_equity = initial_equity
        self.peak_equity = initial_equity
        
        self.risk_per_trade_pct = risk_per_trade_pct
        self.max_position_pct = max_position_pct
        self.max_drawdown_pct = max_drawdown_pct
        self.max_daily_loss_pct = max_daily_loss_pct
        
        self.pip_value = pip_value
        self.lot_size = lot_size
        self.usd_per_pip_per_lot = pip_value * lot_size
        
        # Tracking
        self.equity_curve = [initial_equity]
        self.daily_start_equity = initial_equity
        
    def calculate_position_size(self, sl_pips: float) -> float:
        """
        Calculate position size in lots based on risk percentage.
        
        Args:
            sl_pips: Stop loss in pips
            
        Returns:
            Position size in lots
        """
        if sl_pips <= 0:
            return 0.0
        
        # Risk in dollars
        risk_dollars = self.current_equity * self.risk_per_trade_pct
        
        # Position size based on risk
        lots_by_risk = risk_dollars / (sl_pips * self.usd_per_pip_per_lot)
        
        # Maximum position by exposure limit
        max_lots = (self.current_equity * self.max_position_pct) / self.lot_size
        
        # Take the smaller value
        position_lots = min(lots_by_risk, max_lots)
        
        return max(position_lots, 0.01)  # Minimum 0.01 lots
    
    def update_equity(self, new_equity: float):
        """
        Update current equity and tracking.
        
        Args:
            new_equity: New equity value
        """
        self.current_equity = new_equity
        self.equity_curve.append(new_equity)
        
        # Update peak
        if new_equity > self.peak_equity:
            self.peak_equity = new_equity
    
    def get_current_drawdown(self) -> float:
        """
        Calculate current drawdown from peak.
        
        Returns:
            Drawdown as percentage (0.15 = 15% drawdown)
        """
        if self.peak_equity == 0:
            return 0.0
        
        drawdown = (self.peak_equity - self.current_equity) / self.peak_equity
        return max(drawdown, 0.0)
    
    def is_max_drawdown_hit(self) -> bool:
        """
        Check if max drawdown limit has been exceeded.
        
        Returns:
            True if max drawdown exceeded
        """
        return self.get_current_drawdown() >= self.max_drawdown_pct
    
    def get_daily_pnl(self) -> float:
        """
        Get today's P&L as percentage.
        
        Returns:
            Daily P&L percentage
        """
        if self.daily_start_equity == 0:
            return 0.0
        
        daily_pnl = (self.current_equity - self.daily_start_equity) / self.daily_start_equity
        return daily_pnl
    
    def is_daily_loss_limit_hit(self) -> bool:
        """
        Check if daily loss limit has been exceeded.
        
        Returns:
            True if daily loss limit exceeded
        """
        return self.get_daily_pnl() <= -self.max_daily_loss_pct
    
    def reset_daily_tracking(self):
        """Reset daily tracking (call at start of new day)."""
        self.daily_start_equity = self.current_equity
    
    def calculate_risk_metrics(self) -> Dict[str, float]:
        """
        Calculate comprehensive risk metrics.
        
        Returns:
            Dictionary of risk metrics
        """
        equity_curve = np.array(self.equity_curve)
        
        if len(equity_curve) < 2:
            return {
                'total_return': 0.0,
                'sharpe_ratio': 0.0,
                'sortino_ratio': 0.0,
                'max_drawdown': 0.0,
                'calmar_ratio': 0.0,
                'current_drawdown': 0.0
            }
        
        # Returns
        returns = np.diff(equity_curve) / equity_curve[:-1]
        total_return = (equity_curve[-1] / equity_curve[0]) - 1
        
        # Sharpe Ratio (annualized, assuming hourly data)
        if len(returns) > 0 and np.std(returns) > 0:
            sharpe = np.mean(returns) / np.std(returns) * np.sqrt(252 * 24)
        else:
            sharpe = 0.0
        
        # Sortino Ratio (downside deviation)
        downside_returns = returns[returns < 0]
        if len(downside_returns) > 0 and np.std(downside_returns) > 0:
            sortino = np.mean(returns) / np.std(downside_returns) * np.sqrt(252 * 24)
        else:
            sortino = 0.0
        
        # Maximum Drawdown
        cumulative_max = np.maximum.accumulate(equity_curve)
        drawdown = (cumulative_max - equity_curve) / cumulative_max
        max_drawdown = np.max(drawdown)
        
        # Calmar Ratio
        if max_drawdown > 0:
            calmar = total_return / max_drawdown
        else:
            calmar = 0.0
        
        return {
            'total_return': float(total_return),
            'sharpe_ratio': float(sharpe),
            'sortino_ratio': float(sortino),
            'max_drawdown': float(max_drawdown),
            'calmar_ratio': float(calmar),
            'current_drawdown': float(self.get_current_drawdown()),
            'peak_equity': float(self.peak_equity),
            'current_equity': float(self.current_equity)
        }
    
    def get_info_dict(self) -> Dict:
        """
        Get current risk state as info dictionary.
        
        Returns:
            Dictionary with risk information
        """
        return {
            'equity': self.current_equity,
            'peak_equity': self.peak_equity,
            'drawdown_pct': self.get_current_drawdown() * 100,
            'daily_pnl_pct': self.get_daily_pnl() * 100,
            'max_drawdown_hit': self.is_max_drawdown_hit(),
            'daily_loss_limit_hit': self.is_daily_loss_limit_hit()
        }
    
    def reset(self):
        """Reset risk manager to initial state."""
        self.current_equity = self.initial_equity
        self.peak_equity = self.initial_equity
        self.equity_curve = [self.initial_equity]
        self.daily_start_equity = self.initial_equity

"""
Comprehensive trading metrics and performance analysis.
"""

import numpy as np
import pandas as pd
from typing import Dict, Optional, List
import matplotlib.pyplot as plt
from pathlib import Path


def calculate_trading_metrics(
    equity_curve: List[float],
    trades_df: Optional[pd.DataFrame] = None,
    initial_equity: float = 10000.0,
    periods_per_year: int = 252 * 24  # Hourly data
) -> Dict[str, float]:
    """
    Calculate comprehensive trading performance metrics.
    
    Args:
        equity_curve: List of equity values over time
        trades_df: DataFrame with closed trades (optional)
        initial_equity: Starting equity
        periods_per_year: Trading periods per year for annualization
        
    Returns:
        Dictionary of performance metrics
    """
    equity = np.array(equity_curve)
    
    if len(equity) < 2:
        return _empty_metrics()
    
    # Returns
    returns = np.diff(equity) / equity[:-1]
    total_return = (equity[-1] / equity[0]) - 1
    
    # Annualized return
    n_periods = len(equity)
    years = n_periods / periods_per_year
    if years > 0:
        annualized_return = (1 + total_return) ** (1 / years) - 1
    else:
        annualized_return = 0.0
    
    # Sharpe Ratio
    if len(returns) > 0 and np.std(returns) > 0:
        sharpe = np.mean(returns) / np.std(returns) * np.sqrt(periods_per_year)
    else:
        sharpe = 0.0
    
    # Sortino Ratio (downside deviation)
    downside_returns = returns[returns < 0]
    if len(downside_returns) > 0 and np.std(downside_returns) > 0:
        sortino = np.mean(returns) / np.std(downside_returns) * np.sqrt(periods_per_year)
    else:
        sortino = 0.0
    
    # Maximum Drawdown
    cumulative_max = np.maximum.accumulate(equity)
    drawdown = (cumulative_max - equity) / cumulative_max
    max_drawdown = np.max(drawdown)
    
    # Average Drawdown
    avg_drawdown = np.mean(drawdown)
    
    # Calmar Ratio
    if max_drawdown > 0:
        calmar = annualized_return / max_drawdown
    else:
        calmar = 0.0
    
    # Compile metrics
    metrics = {
        'total_return': float(total_return),
        'annualized_return': float(annualized_return),
        'sharpe_ratio': float(sharpe),
        'sortino_ratio': float(sortino),
        'max_drawdown': float(max_drawdown),
        'avg_drawdown': float(avg_drawdown),
        'calmar_ratio': float(calmar),
        'final_equity': float(equity[-1]),
        'peak_equity': float(np.max(equity)),
        'profit_loss': float(equity[-1] - initial_equity)
    }
    
    # Add trade-based metrics if available
    if trades_df is not None and len(trades_df) > 0:
        trade_metrics = calculate_trade_metrics(trades_df)
        metrics.update(trade_metrics)
    
    return metrics


def calculate_trade_metrics(trades_df: pd.DataFrame) -> Dict[str, float]:
    """
    Calculate trade-level performance metrics.
    
    Args:
        trades_df: DataFrame with columns: net_pips, entry_price, exit_price, etc.
        
    Returns:
        Dictionary of trade metrics
    """
    if len(trades_df) == 0:
        return {}
    
    # Win/Loss analysis
    wins = trades_df[trades_df['net_pips'] > 0]
    losses = trades_df[trades_df['net_pips'] <= 0]
    
    total_trades = len(trades_df)
    winning_trades = len(wins)
    losing_trades = len(losses)
    
    win_rate = winning_trades / total_trades if total_trades > 0 else 0
    
    # Profit metrics
    gross_profit = wins['net_pips'].sum() if len(wins) > 0 else 0
    gross_loss = abs(losses['net_pips'].sum()) if len(losses) > 0 else 0
    
    profit_factor = gross_profit / gross_loss if gross_loss > 0 else 0
    
    # Average win/loss
    avg_win = wins['net_pips'].mean() if len(wins) > 0 else 0
    avg_loss = losses['net_pips'].mean() if len(losses) > 0 else 0
    
    # Expectancy
    expectancy = (win_rate * avg_win) + ((1 - win_rate) * avg_loss)
    
    # Largest win/loss
    largest_win = wins['net_pips'].max() if len(wins) > 0 else 0
    largest_loss = losses['net_pips'].min() if len(losses) > 0 else 0
    
    # Average trade duration
    if 'time_in_trade' in trades_df.columns:
        avg_duration = trades_df['time_in_trade'].mean()
    else:
        avg_duration = 0
    
    # Win/Loss streaks
    is_win = (trades_df['net_pips'] > 0).astype(int)
    streak_changes = is_win.diff().fillna(0) != 0
    streak_ids = streak_changes.cumsum()
    streaks = is_win.groupby(streak_ids).sum()
    
    max_win_streak = streaks[is_win.groupby(streak_ids).first() == 1].max() if len(streaks) > 0 else 0
    max_loss_streak = streaks[is_win.groupby(streak_ids).first() == 0].count().max() if len(streaks) > 0 else 0
    
    return {
        'total_trades': total_trades,
        'winning_trades': winning_trades,
        'losing_trades': losing_trades,
        'win_rate': float(win_rate),
        'profit_factor': float(profit_factor),
        'gross_profit_pips': float(gross_profit),
        'gross_loss_pips': float(gross_loss),
        'avg_win_pips': float(avg_win),
        'avg_loss_pips': float(avg_loss),
        'expectancy_pips': float(expectancy),
        'largest_win_pips': float(largest_win),
        'largest_loss_pips': float(largest_loss),
        'avg_trade_duration': float(avg_duration),
        'max_win_streak': int(max_win_streak) if not np.isnan(max_win_streak) else 0,
        'max_loss_streak': int(max_loss_streak) if not np.isnan(max_loss_streak) else 0
    }


def _empty_metrics() -> Dict[str, float]:
    """Return empty metrics dictionary."""
    return {
        'total_return': 0.0,
        'annualized_return': 0.0,
        'sharpe_ratio': 0.0,
        'sortino_ratio': 0.0,
        'max_drawdown': 0.0,
        'calmar_ratio': 0.0,
        'final_equity': 0.0
    }


def print_metrics_report(metrics: Dict[str, float], title: str = "Trading Performance Report"):
    """
    Print formatted metrics report.
    
    Args:
        metrics: Dictionary of metrics
        title: Report title
    """
    print("\n" + "=" * 80)
    print(f"{title:^80}")
    print("=" * 80)
    
    # Performance Metrics
    if 'total_return' in metrics:
        print(f"\n{'PERFORMANCE METRICS':^80}")
        print("-" * 80)
        print(f"Total Return:          {metrics.get('total_return', 0)*100:>10.2f}%")
        print(f"Annualized Return:     {metrics.get('annualized_return', 0)*100:>10.2f}%")
        print(f"Final Equity:          ${metrics.get('final_equity', 0):>10,.2f}")
        print(f"Peak Equity:           ${metrics.get('peak_equity', 0):>10,.2f}")
        print(f"Profit/Loss:           ${metrics.get('profit_loss', 0):>10,.2f}")
    
    # Risk Metrics
    if 'sharpe_ratio' in metrics:
        print(f"\n{'RISK METRICS':^80}")
        print("-" * 80)
        print(f"Sharpe Ratio:          {metrics.get('sharpe_ratio', 0):>10.2f}")
        print(f"Sortino Ratio:         {metrics.get('sortino_ratio', 0):>10.2f}")
        print(f"Calmar Ratio:          {metrics.get('calmar_ratio', 0):>10.2f}")
        print(f"Max Drawdown:          {metrics.get('max_drawdown', 0)*100:>10.2f}%")
        print(f"Avg Drawdown:          {metrics.get('avg_drawdown', 0)*100:>10.2f}%")
    
    # Trade Metrics
    if 'total_trades' in metrics:
        print(f"\n{'TRADE STATISTICS':^80}")
        print("-" * 80)
        print(f"Total Trades:          {metrics.get('total_trades', 0):>10}")
        print(f"Winning Trades:        {metrics.get('winning_trades', 0):>10}")
        print(f"Losing Trades:         {metrics.get('losing_trades', 0):>10}")
        print(f"Win Rate:              {metrics.get('win_rate', 0)*100:>10.2f}%")
        print(f"Profit Factor:         {metrics.get('profit_factor', 0):>10.2f}")
        print(f"\nGross Profit:          {metrics.get('gross_profit_pips', 0):>10.2f} pips")
        print(f"Gross Loss:            {metrics.get('gross_loss_pips', 0):>10.2f} pips")
        print(f"Average Win:           {metrics.get('avg_win_pips', 0):>10.2f} pips")
        print(f"Average Loss:          {metrics.get('avg_loss_pips', 0):>10.2f} pips")
        print(f"Expectancy:            {metrics.get('expectancy_pips', 0):>10.2f} pips")
        print(f"\nLargest Win:           {metrics.get('largest_win_pips', 0):>10.2f} pips")
        print(f"Largest Loss:          {metrics.get('largest_loss_pips', 0):>10.2f} pips")
        print(f"Avg Trade Duration:    {metrics.get('avg_trade_duration', 0):>10.1f} bars")
        print(f"Max Win Streak:        {metrics.get('max_win_streak', 0):>10}")
        print(f"Max Loss Streak:       {metrics.get('max_loss_streak', 0):>10}")
    
    print("=" * 80 + "\n")


def plot_performance_dashboard(
    equity_curve: List[float],
    trades_df: Optional[pd.DataFrame] = None,
    save_path: Optional[str] = None
):
    """
    Create comprehensive performance dashboard.
    
    Args:
        equity_curve: List of equity values
        trades_df: DataFrame with trades
        save_path: Path to save figure
    """
    fig = plt.figure(figsize=(16, 12))
    
    equity = np.array(equity_curve)
    
    # 1. Equity Curve
    ax1 = plt.subplot(3, 2, 1)
    ax1.plot(equity, linewidth=2, color='#2E86AB')
    ax1.axhline(equity[0], color='gray', linestyle='--', alpha=0.5, label='Initial Equity')
    ax1.set_title('Equity Curve', fontsize=14, fontweight='bold')
    ax1.set_xlabel('Time Steps')
    ax1.set_ylabel('Equity ($)')
    ax1.grid(True, alpha=0.3)
    ax1.legend()
    
    # 2. Drawdown
    ax2 = plt.subplot(3, 2, 2)
    cumulative_max = np.maximum.accumulate(equity)
    drawdown = (cumulative_max - equity) / cumulative_max * 100
    ax2.fill_between(range(len(drawdown)), drawdown, 0, color='#A23B72', alpha=0.6)
    ax2.set_title('Drawdown', fontsize=14, fontweight='bold')
    ax2.set_xlabel('Time Steps')
    ax2.set_ylabel('Drawdown (%)')
    ax2.grid(True, alpha=0.3)
    
    # 3. Returns Distribution
    ax3 = plt.subplot(3, 2, 3)
    returns = np.diff(equity) / equity[:-1] * 100
    ax3.hist(returns, bins=50, color='#F18F01', alpha=0.7, edgecolor='black')
    ax3.axvline(0, color='red', linestyle='--', linewidth=2)
    ax3.set_title('Returns Distribution', fontsize=14, fontweight='bold')
    ax3.set_xlabel('Return (%)')
    ax3.set_ylabel('Frequency')
    ax3.grid(True, alpha=0.3)
    
    # 4. Cumulative Returns
    ax4 = plt.subplot(3, 2, 4)
    cumulative_returns = (equity / equity[0] - 1) * 100
    ax4.plot(cumulative_returns, linewidth=2, color='#06A77D')
    ax4.axhline(0, color='gray', linestyle='--', alpha=0.5)
    ax4.set_title('Cumulative Returns', fontsize=14, fontweight='bold')
    ax4.set_xlabel('Time Steps')
    ax4.set_ylabel('Return (%)')
    ax4.grid(True, alpha=0.3)
    
    # 5 & 6. Trade Analysis (if available)
    if trades_df is not None and len(trades_df) > 0:
        # Win/Loss Distribution
        ax5 = plt.subplot(3, 2, 5)
        wins = trades_df[trades_df['net_pips'] > 0]['net_pips']
        losses = trades_df[trades_df['net_pips'] <= 0]['net_pips']
        ax5.hist([wins, losses], bins=30, label=['Wins', 'Losses'], 
                color=['green', 'red'], alpha=0.6, edgecolor='black')
        ax5.set_title('Trade P&L Distribution', fontsize=14, fontweight='bold')
        ax5.set_xlabel('P&L (pips)')
        ax5.set_ylabel('Frequency')
        ax5.legend()
        ax5.grid(True, alpha=0.3)
        
        # Cumulative P&L
        ax6 = plt.subplot(3, 2, 6)
        cumulative_pnl = trades_df['net_pips'].cumsum()
        colors = ['green' if x > 0 else 'red' for x in trades_df['net_pips']]
        ax6.bar(range(len(trades_df)), trades_df['net_pips'], color=colors, alpha=0.6)
        ax6.plot(cumulative_pnl, linewidth=2, color='blue', label='Cumulative P&L')
        ax6.set_title('Trade-by-Trade P&L', fontsize=14, fontweight='bold')
        ax6.set_xlabel('Trade Number')
        ax6.set_ylabel('P&L (pips)')
        ax6.legend()
        ax6.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ Performance dashboard saved to: {save_path}")
    
    plt.show()

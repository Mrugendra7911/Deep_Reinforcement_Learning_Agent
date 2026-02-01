"""
Walk-forward analysis for robust model validation.
"""

import numpy as np
import pandas as pd
from typing import List, Dict, Tuple, Callable
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
import logging

logger = logging.getLogger(__name__)


def walk_forward_analysis(
    df: pd.DataFrame,
    n_splits: int = 5,
    train_pct: float = 0.7,
    env_factory: Callable = None,
    train_timesteps: int = 100000,
    ppo_params: Dict = None
) -> List[Dict]:
    """
    Perform walk-forward optimization.
    
    This technique trains the model on a rolling window and tests on the next period,
    providing a more robust validation of model performance across different market regimes.
    
    Args:
        df: Full dataset
        n_splits: Number of walk-forward windows
        train_pct: Percentage of each window to use for training (0-1)
        env_factory: Function that creates environment from DataFrame
        train_timesteps: Timesteps to train per window
        ppo_params: PPO hyperparameters
        
    Returns:
        List of results dictionaries for each window
    """
    if env_factory is None:
        raise ValueError("env_factory function must be provided")
    
    if ppo_params is None:
        ppo_params = {
            'policy': 'MlpPolicy',
            'learning_rate': 0.0003,
            'verbose': 0
        }
    
    results = []
    split_size = len(df) // n_splits
    
    logger.info(f"Starting walk-forward analysis with {n_splits} splits")
    logger.info(f"Split size: ~{split_size} bars, Train %: {train_pct*100:.0f}%")
    
    for i in range(n_splits - 1):
        logger.info(f"\n{'='*60}")
        logger.info(f"Walk-Forward Window {i+1}/{n_splits-1}")
        logger.info(f"{'='*60}")
        
        # Calculate train/test indices for this window
        train_end = (i + 1) * split_size
        train_start = max(0, train_end - int(split_size * train_pct / (1 - train_pct)))
        test_end = min(len(df), train_end + split_size)
        
        train_df = df.iloc[train_start:train_end].copy()
        test_df = df.iloc[train_end:test_end].copy()
        
        logger.info(f"Train: {len(train_df)} bars ({train_df.index[0]} to {train_df.index[-1]})")
        logger.info(f"Test:  {len(test_df)} bars ({test_df.index[0]} to {test_df.index[-1]})")
        
        # Create environments
        train_env = DummyVecEnv([lambda: env_factory(train_df)])
        test_env = DummyVecEnv([lambda: env_factory(test_df)])
        
        # Train model
        logger.info(f"Training for {train_timesteps:,} timesteps...")
        model = PPO(env=train_env, **ppo_params)
        model.learn(total_timesteps=train_timesteps)
        
        # Evaluate on test set
        obs = test_env.reset()
        equity_curve = []
        trades = []
        
        while True:
            action, _ = model.predict(obs, deterministic=True)
            step_out = test_env.step(action)
            
            if len(step_out) == 4:
                obs, rewards, dones, infos = step_out
                done = bool(dones[0])
            else:
                obs, rewards, terminated, truncated, infos = step_out
                done = bool(terminated[0] or truncated[0])
            
            info = infos[0] if isinstance(infos, (list, tuple)) else infos
            equity_curve.append(info.get("equity_usd", test_env.get_attr("equity_usd")[0]))
            
            trade_info = info.get("last_trade_info")
            if isinstance(trade_info, dict) and trade_info.get("event") == "CLOSE":
                trades.append(trade_info['net_pips'])
            
            if done:
                break
        
        # Calculate metrics
        final_equity = equity_curve[-1]
        total_return = (final_equity / 10000.0) - 1
        
        # Max drawdown
        equity_array = np.array(equity_curve)
        cumulative_max = np.maximum.accumulate(equity_array)
        drawdown = (cumulative_max - equity_array) / cumulative_max
        max_dd = np.max(drawdown)
        
        # Sharpe
        returns = np.diff(equity_array) / equity_array[:-1]
        sharpe = np.mean(returns) / (np.std(returns) + 1e-8) * np.sqrt(252 * 24)
        
        result = {
            'window': i + 1,
            'train_start': train_df.index[0],
            'train_end': train_df.index[-1],
            'test_start': test_df.index[0],
            'test_end': test_df.index[-1],
            'train_bars': len(train_df),
            'test_bars': len(test_df),
            'final_equity': final_equity,
            'total_return': total_return,
            'max_drawdown': max_dd,
            'sharpe_ratio': sharpe,
            'num_trades': len(trades),
            'avg_trade_pips': np.mean(trades) if trades else 0
        }
        
        results.append(result)
        
        logger.info(f"Results:")
        logger.info(f"  Final Equity: ${final_equity:,.2f}")
        logger.info(f"  Return: {total_return*100:.2f}%")
        logger.info(f"  Sharpe: {sharpe:.2f}")
        logger.info(f"  Max DD: {max_dd*100:.2f}%")
        logger.info(f"  Trades: {len(trades)}")
    
    # Summary statistics
    logger.info(f"\n{'='*60}")
    logger.info(f"WALK-FORWARD SUMMARY")
    logger.info(f"{'='*60}")
    
    avg_return = np.mean([r['total_return'] for r in results])
    avg_sharpe = np.mean([r['sharpe_ratio'] for r in results])
    avg_max_dd = np.mean([r['max_drawdown'] for r in results])
    
    logger.info(f"Average Return: {avg_return*100:.2f}%")
    logger.info(f"Average Sharpe: {avg_sharpe:.2f}")
    logger.info(f"Average Max DD: {avg_max_dd*100:.2f}%")
    logger.info(f"Win Windows: {sum(1 for r in results if r['total_return'] > 0)}/{len(results)}")
    
    return results


def save_walk_forward_results(results: List[Dict], filepath: str = 'walk_forward_results.csv'):
    """Save walk-forward results to CSV."""
    df = pd.DataFrame(results)
    df.to_csv(filepath, index=False)
    logger.info(f"✓ Walk-forward results saved to: {filepath}")
    return df

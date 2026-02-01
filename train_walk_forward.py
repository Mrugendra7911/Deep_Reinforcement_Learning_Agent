"""
Anchored Walk-Forward Optimization for RL Trading System

This implements the gold-standard validation approach:
1. Train on expanding window (anchored)
2. Test on next 3-month period
3. Slide forward 3 months
4. Ensemble best models from each fold
"""

import os
import yaml
import logging
import numpy as np
import pandas as pd
from datetime import datetime
from typing import List, Dict, Tuple
from pathlib import Path

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv

from indicators import load_and_preprocess_data
from trading_env import ForexTradingEnv
from utils.metrics import calculate_trading_metrics
from utils.data_utils import split_train_test


# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def load_config(config_path='config.yaml'):
    """Load configuration."""
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def create_env(df, config, feature_cols, is_training=True):
    """Create trading environment."""
    env_config = config['environment']
    risk_config = config['risk']
    
    return ForexTradingEnv(
        df=df,
        window_size=env_config['window_size'],
        sl_options=env_config['sl_options'],
        tp_options=env_config['tp_options'],
        feature_columns=feature_cols,
        pip_value=env_config['pip_value'],
        spread_pips=env_config['spread_pips'],
        commission_pips=env_config['commission_pips'],
        max_slippage_pips=env_config['max_slippage_pips'],
        lot_size=env_config['lot_size'],
        reward_scale=env_config['reward_scale'],
        unrealized_delta_weight=env_config['unrealized_delta_weight'],
        random_start=is_training,
        min_episode_steps=1000 if is_training else 100,
        initial_equity=risk_config.get('initial_equity', 10000.0),
        risk_per_trade_pct=risk_config.get('risk_per_trade_pct', 0.02),
        max_position_pct=risk_config.get('max_position_pct', 0.10),
        max_drawdown_pct=risk_config.get('max_drawdown_pct', 0.20),
        use_risk_manager=True
    )


def evaluate_model(model, vec_env):
    """Evaluate model and return equity curve and metrics."""
    obs = vec_env.reset()
    equity_curve = []
    trades = []
    
    while True:
        action, _ = model.predict(obs, deterministic=True)
        step_out = vec_env.step(action)
        
        if len(step_out) == 4:
            obs, rewards, dones, infos = step_out
            done = bool(dones[0])
        else:
            obs, rewards, terminated, truncated, infos = step_out
            done = bool(terminated[0] or truncated[0])
        
        info = infos[0] if isinstance(infos, (list, tuple)) else infos
        equity_curve.append(info.get("equity_usd", vec_env.get_attr("equity_usd")[0]))
        
        trade_info = info.get("last_trade_info")
        if isinstance(trade_info, dict) and trade_info.get("event") == "CLOSE":
            trades.append(trade_info.get('net_pips', 0))
        
        if done:
            break
    
    final_equity = equity_curve[-1]
    trades_df = pd.DataFrame({'net_pips': trades}) if trades else pd.DataFrame()
    metrics = calculate_trading_metrics(equity_curve, trades_df)
    
    return equity_curve, metrics


def anchored_walk_forward(
    df: pd.DataFrame,
    feature_cols: List[str],
    config: Dict,
    initial_train_years: float = 1.0,
    test_months: int = 3,
    step_months: int = 3,
    min_score_threshold: float = 0.5
) -> Tuple[List[PPO], List[Dict]]:
    """
    Perform anchored walk-forward optimization.
    
    Args:
        df: Full dataset
        feature_cols: Feature column names
        config: Configuration dict
        initial_train_years: Initial training period in years
        test_months: Test period in months
        step_months: Slide step in months
        min_score_threshold: Minimum Sharpe ratio to keep a model
        
    Returns:
        models: List of successful models
        results: List of result dictionaries
    """
    
    logger.info("="*80)
    logger.info("ANCHORED WALK-FORWARD OPTIMIZATION")
    logger.info("="*80)
    
    # Calculate periods
    total_bars = len(df)
    bars_per_month = total_bars / ((df.index[-1] - df.index[0]).days / 30)
    
    initial_train_bars = int(initial_train_years * 12 * bars_per_month)
    test_bars = int(test_months * bars_per_month)
    step_bars = int(step_months * bars_per_month)
    
    logger.info(f"Initial training: {initial_train_bars} bars (~{initial_train_years} years)")
    logger.info(f"Test period: {test_bars} bars (~{test_months} months)")
    logger.info(f"Step size: {step_bars} bars (~{step_months} months)")
    
    models = []
    results = []
    fold = 0
    
    train_end = initial_train_bars
    
    while train_end + test_bars <= total_bars:
        fold += 1
        
        # Define fold boundaries (anchored = always start from beginning)
        train_start = 0
        test_start = train_end
        test_end = min(test_start + test_bars, total_bars)
        
        train_df = df.iloc[train_start:train_end].copy()
        test_df = df.iloc[test_start:test_end].copy()
        
        logger.info(f"\n{'='*80}")
        logger.info(f"FOLD {fold}")
        logger.info(f"{'='*80}")
        logger.info(f"Train: {train_df.index[0]} to {train_df.index[-1]} ({len(train_df)} bars)")
        logger.info(f"Test:  {test_df.index[0]} to {test_df.index[-1]} ({len(test_df)} bars)")
        
        # Create environments
        train_env = DummyVecEnv([lambda df=train_df: create_env(df, config, feature_cols, True)])
        test_env = DummyVecEnv([lambda df=test_df: create_env(df, config, feature_cols, False)])
        
        # Train model
        logger.info(f"Training model for fold {fold}...")
        ppo_config = config['ppo']
        
        model = PPO(
            policy=ppo_config['policy'],
            env=train_env,
            learning_rate=ppo_config['learning_rate'],
            n_steps=ppo_config['n_steps'],
            batch_size=ppo_config['batch_size'],
            n_epochs=ppo_config['n_epochs'],
            gamma=ppo_config['gamma'],
            gae_lambda=ppo_config['gae_lambda'],
            clip_range=ppo_config['clip_range'],
            ent_coef=ppo_config['ent_coef'],
            verbose=0
        )
        
        # Use 250K timesteps (empirically found sweet spot)
        model.learn(total_timesteps=250_000)
        
        # Evaluate on test set
        logger.info(f"Evaluating fold {fold}...")
        equity_curve, metrics = evaluate_model(model, test_env)
        
        # Calculate score (Calmar ratio = return / max_drawdown)
        total_return = metrics.get('total_return', 0)
        max_dd = metrics.get('max_drawdown', 1)
        sharpe = metrics.get('sharpe_ratio', 0)
        
        # Use Sharpe as primary score
        score = sharpe
        
        logger.info(f"Results for fold {fold}:")
        logger.info(f"  Return: {total_return*100:.2f}%")
        logger.info(f"  Sharpe: {sharpe:.2f}")
        logger.info(f"  Max DD: {max_dd*100:.2f}%")
        logger.info(f"  Score: {score:.2f}")
        
        # Store results
        result = {
            'fold': fold,
            'train_start': train_df.index[0],
            'train_end': train_df.index[-1],
            'test_start': test_df.index[0],
            'test_end': test_df.index[-1],
            'train_bars': len(train_df),
            'test_bars': len(test_df),
            'final_equity': equity_curve[-1],
            'total_return': total_return,
            'sharpe_ratio': sharpe,
            'max_drawdown': max_dd,
            'score': score,
            **metrics
        }
        results.append(result)
        
        # Keep model if it meets threshold
        if score >= min_score_threshold:
            models.append(model)
            logger.info(f"✓ Model kept (score {score:.2f} >= threshold {min_score_threshold})")
            
            # Save model
            model_path = f"./models/wfo_fold_{fold}_sharpe_{score:.2f}.zip"
            model.save(model_path)
            logger.info(f"  Saved to: {model_path}")
        else:
            logger.info(f"✗ Model rejected (score {score:.2f} < threshold {min_score_threshold})")
        
        # Slide window forward
        train_end += step_bars
    
    logger.info(f"\n{'='*80}")
    logger.info(f"WALK-FORWARD OPTIMIZATION COMPLETE")
    logger.info(f"{'='*80}")
    logger.info(f"Total folds: {fold}")
    logger.info(f"Models kept: {len(models)}")
    
    # Calculate average statistics
    avg_return = np.mean([r['total_return'] for r in results])
    avg_sharpe = np.mean([r['sharpe_ratio'] for r in results])
    std_sharpe = np.std([r['sharpe_ratio'] for r in results])
    win_rate = sum(1 for r in results if r['total_return'] > 0) / len(results)
    
    logger.info(f"\nAggregate Statistics:")
    logger.info(f"  Avg Return: {avg_return*100:.2f}%")
    logger.info(f"  Avg Sharpe: {avg_sharpe:.2f} ± {std_sharpe:.2f}")
    logger.info(f"  Win Rate: {win_rate*100:.1f}% ({sum(1 for r in results if r['total_return'] > 0)}/{len(results)} folds)")
    
    return models, results


def save_wfo_results(results: List[Dict], filepath: str = './results/wfo_results.csv'):
    """Save walk-forward results to CSV."""
    df = pd.DataFrame(results)
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    df.to_csv(filepath, index=False)
    logger.info(f"\n✓ Results saved to: {filepath}")
    return df


def main():
    # Load configuration
    config = load_config('config.yaml')
    
    # Load data
    data_config = config['data']
    train_file = data_config.get('train_file')
    
    logger.info(f"Loading data from: {train_file}")
    df, feature_cols, scaler = load_and_preprocess_data(train_file, normalize=True, add_regime=True)
    
    logger.info(f"Total data: {len(df)} bars")
    logger.info(f"Period: {df.index[0]} to {df.index[-1]}")
    logger.info(f"Features: {len(feature_cols)}")
    
    # Run walk-forward optimization
    models, results = anchored_walk_forward(
        df=df,
        feature_cols=feature_cols,
        config=config,
        initial_train_years=1.0,  # Start with 1 year
        test_months=3,             # Test on 3 months
        step_months=3,             # Slide forward 3 months
        min_score_threshold=0.0    # Keep all models initially (adjust this)
    )
    
    # Save results
    results_df = save_wfo_results(results, './results/wfo_results.csv')
    
    # Create ensemble model (if we have multiple models)
    if len(models) > 1:
        logger.info(f"\n✓ Created ensemble of {len(models)} models")
        logger.info("  Use these models for ensemble predictions in production")
        
        # Save ensemble info
        ensemble_info = {
            'num_models': len(models),
            'folds': [r['fold'] for r in results if r['score'] >= 0.0],
            'avg_sharpe': np.mean([r['sharpe_ratio'] for r in results])
        }
        
        import json
        with open('./results/ensemble_info.json', 'w') as f:
            json.dump(ensemble_info, f, indent=2)
    
    elif len(models) == 1:
        logger.info("\n⚠️  Only 1 model met threshold - consider lowering threshold")
    else:
        logger.warning("\n⚠️  No models met threshold - strategy needs improvement!")
    
    logger.info("\n" + "="*80)
    logger.info("WALK-FORWARD OPTIMIZATION COMPLETE!")
    logger.info("="*80)
    logger.info(f"\nResults saved to: ./results/wfo_results.csv")
    logger.info("Review the fold-by-fold performance to assess strategy robustness")


if __name__ == "__main__":
    main()

"""
Hyperparameter optimization using Optuna.
"""

import optuna
from optuna.pruners import MedianPruner
from optuna.samplers import TPESampler
from typing import Callable, Dict
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.callbacks import EvalCallback
import logging

logger = logging.getLogger(__name__)


def optimize_ppo_hyperparameters(
    train_env_factory: Callable,
    eval_env_factory: Callable,
    n_trials: int = 50,
    n_timesteps: int = 50000,
    n_eval_episodes: int = 5,
    study_name: str = "ppo_optimization"
) -> optuna.Study:
    """
    Optimize PPO hyperparameters using Optuna.
    
    Args:
        train_env_factory: Function that creates training environment
        eval_env_factory: Function that creates evaluation environment
        n_trials: Number of optimization trials
        n_timesteps: Timesteps per trial
        n_eval_episodes: Episodes for evaluation
        study_name: Name of the study
        
    Returns:
        Optuna study object with results
    """
    
    def objective(trial: optuna.Trial) -> float:
        """
        Objective function for Optuna optimization.
        Returns mean reward to maximize.
        """
        # Sample hyperparameters
        learning_rate = trial.suggest_float("learning_rate", 1e-5, 1e-3, log=True)
        n_steps = trial.suggest_categorical("n_steps", [512, 1024, 2048, 4096])
        batch_size = trial.suggest_categorical("batch_size", [32, 64, 128, 256])
        n_epochs = trial.suggest_int("n_epochs", 3, 20)
        gamma = trial.suggest_float("gamma", 0.9, 0.9999)
        gae_lambda = trial.suggest_float("gae_lambda", 0.8, 0.99)
        clip_range = trial.suggest_float("clip_range", 0.1, 0.4)
        ent_coef = trial.suggest_float("ent_coef", 1e-8, 1e-1, log=True)
        vf_coef = trial.suggest_float("vf_coef", 0.1, 1.0)
        max_grad_norm = trial.suggest_float("max_grad_norm", 0.3, 5.0)
        
        # Validate batch_size vs n_steps
        if batch_size > n_steps:
            batch_size = n_steps
        
        logger.info(f"\nTrial {trial.number}:")
        logger.info(f"  LR: {learning_rate:.6f}, Steps: {n_steps}, Batch: {batch_size}")
        
        # Create environments
        train_env = train_env_factory()
        eval_env = eval_env_factory()
        
        # Create model
        model = PPO(
            policy="MlpPolicy",
            env=train_env,
            learning_rate=learning_rate,
            n_steps=n_steps,
            batch_size=batch_size,
            n_epochs=n_epochs,
            gamma=gamma,
            gae_lambda=gae_lambda,
            clip_range=clip_range,
            ent_coef=ent_coef,
            vf_coef=vf_coef,
            max_grad_norm=max_grad_norm,
            verbose=0
        )
        
        # Evaluation callback
        eval_callback = EvalCallback(
            eval_env,
            n_eval_episodes=n_eval_episodes,
            eval_freq=max(n_timesteps // 5, 1),
            deterministic=True,
            render=False,
            verbose=0
        )
        
        try:
            # Train
            model.learn(total_timesteps=n_timesteps, callback=eval_callback)
            
            # Evaluate final performance
            obs = eval_env.reset()
            total_reward = 0.0
            episode_count = 0
            
            while episode_count < n_eval_episodes:
                action, _ = model.predict(obs, deterministic=True)
                step_out = eval_env.step(action)
                
                if len(step_out) == 4:
                    obs, reward, done, _ = step_out
                else:
                    obs, reward, terminated, truncated, _ = step_out
                    done = terminated or truncated
                
                total_reward += reward[0] if isinstance(reward, (list, tuple)) else reward
                
                if done:
                    episode_count += 1
                    if episode_count < n_eval_episodes:
                        obs = eval_env.reset()
            
            mean_reward = total_reward / n_eval_episodes
            
            logger.info(f"  Mean Reward: {mean_reward:.2f}")
            
            return float(mean_reward)
            
        except Exception as e:
            logger.warning(f"  Trial failed: {e}")
            return float('-inf')
    
    # Create study
    sampler = TPESampler(n_startup_trials=10, multivariate=True)
    pruner = MedianPruner(n_startup_trials=5, n_warmup_steps=n_timesteps // 4)
    
    study = optuna.create_study(
        study_name=study_name,
        direction="maximize",
        sampler=sampler,
        pruner=pruner
    )
    
    logger.info(f"Starting hyperparameter optimization with {n_trials} trials")
    
    # Optimize
    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)
    
    # Results
    logger.info("\n" + "="*60)
    logger.info("OPTIMIZATION RESULTS")
    logger.info("="*60)
    logger.info(f"Best trial: {study.best_trial.number}")
    logger.info(f"Best value: {study.best_value:.2f}")
    logger.info(f"\nBest hyperparameters:")
    for key, value in study.best_params.items():
        logger.info(f"  {key}: {value}")
    
    return study


def save_optimization_results(study: optuna.Study, filepath: str = "optuna_results.csv"):
    """Save optimization results to CSV."""
    df = study.trials_dataframe()
    df.to_csv(filepath, index=False)
    logger.info(f"✓ Optimization results saved to: {filepath}")
    return df


def get_best_params(study: optuna.Study) -> Dict:
    """Get best hyperparameters from study."""
    return study.best_params

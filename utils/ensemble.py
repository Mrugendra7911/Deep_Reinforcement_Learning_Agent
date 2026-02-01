"""
Ensemble model for combining multiple walk-forward trained models.
"""

import numpy as np
from typing import List
from stable_baselines3 import PPO


class EnsembleRL:
    """
    Ensemble of RL models for robust predictions.
    Uses majority voting for discrete actions.
    """
    
    def __init__(self, models: List[PPO], weights: List[float] = None):
        """
        Initialize ensemble.
        
        Args:
            models: List of trained PPO models
            weights: Optional weights for each model (default: equal weights)
        """
        self.models = models
        self.n_models = len(models)
        
        if weights is None:
            # Equal weights
            self.weights = np.ones(self.n_models) / self.n_models
        else:
            # Normalize weights
            self.weights = np.array(weights) / np.sum(weights)
    
    def predict(self, observation, deterministic=True):
        """
        Predict action using ensemble.
        
        Strategy: Weighted majority voting
        """
        actions = []
        
        # Get prediction from each model
        for model in self.models:
            action, _ = model.predict(observation, deterministic=deterministic)
            actions.append(action)
        
        # Convert to array
        actions = np.array(actions)
        
        # Majority voting with weights
        if len(actions.shape) > 1:
            # Batch predictions
            ensemble_actions = []
            for i in range(actions.shape[1]):
                action_counts = np.bincount(actions[:, i], weights=self.weights)
                ensemble_actions.append(np.argmax(action_counts))
            return np.array(ensemble_actions), None
        else:
            # Single prediction
            action_counts = np.bincount(actions.flatten(), weights=self.weights)
            return np.argmax(action_counts), None
    
    def save(self, path_prefix: str):
        """Save all models in ensemble."""
        for i, model in enumerate(self.models):
            model.save(f"{path_prefix}_model_{i}.zip")
    
    @classmethod
    def load(cls, path_prefix: str, n_models: int, env=None):
        """Load ensemble from saved models."""
        models = []
        for i in range(n_models):
            model = PPO.load(f"{path_prefix}_model_{i}.zip", env=env)
            models.append(model)
        return cls(models)


def create_weighted_ensemble(models: List[PPO], scores: List[float]):
    """
    Create ensemble with weights proportional to performance.
    
    Args:
        models: List of models
        scores: Performance scores (e.g., Sharpe ratios)
        
    Returns:
        EnsembleRL instance
    """
    # Use softmax to convert scores to weights
    exp_scores = np.exp(np.array(scores))
    weights = exp_scores / np.sum(exp_scores)
    
    return EnsembleRL(models, weights)

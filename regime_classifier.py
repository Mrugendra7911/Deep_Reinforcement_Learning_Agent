"""
Market Regime Classifier - Layer A

Detects market state to gate RL agent trading:
- TREND: Clear directional bias
- VOLATILE: High ATR, wide ranges  
- RANGE: Choppy, mean-reverting
- DEAD: Low volatility, no trading allowed
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
import joblib


class RegimeClassifier:
    """
    Supervised ML classifier for market regime detection.
    """
    
    def __init__(self):
        self.model = RandomForestClassifier(
            n_estimators=100,
            max_depth=6,
            min_samples_split=20,
            random_state=42
        )
        self.scaler = StandardScaler()
        self.feature_names = None
        self.is_fitted = False
    
    def _extract_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Extract regime classification features from OHLC data"""
        
        features = pd.DataFrame(index=df.index)
        
        # 1. Volatility features
        features['atr_14'] = df['atr_14']
        features['atr_percentile_50'] = df['atr_14'].rolling(50).apply(
            lambda x: (x.iloc[-1] - x.min()) / (x.max() - x.min() + 1e-8)
        )
        features['bb_width'] = (df['bb_upper'] - df['bb_lower']) / df['Close']
        features['returns_std_24'] = df['Close'].pct_change().rolling(24).std()
        
        # 2. Trend features
        features['ma_spread_20_50'] = (df['ma_20'] - df['ma_50']) / df['Close']
        features['ma_slope_20'] = df['ma_20'].diff(5) / df['ma_20']
        
        # 3. Directional consistency
        returns = df['Close'].diff()
        features['directional_consistency'] = returns.rolling(20).apply(
            lambda x: abs(x.sum()) / (abs(x).sum() + 1e-8)
        )
        
        # 4. Volume (if available, else use 0)
        if 'Volume' in df.columns:
            features['volume_ratio'] = df['Volume'] / df['Volume'].rolling(20).mean()
        else:
            features['volume_ratio'] = 1.0
        
        # 5. Time features
        if hasattr(df.index, 'hour'):
            features['hour_of_day'] = df.index.hour
        else:
            features['hour_of_day'] = 12  # Default to noon
        
        # 6. Session encoding (London=0, NY=1, Asian=2, Off=3)
        features['session'] = features['hour_of_day'].apply(self._encode_session)
        
        # Drop hour (already encoded in session)
        features = features.drop('hour_of_day', axis=1)
        
        return features.ffill().fillna(0)  # pandas 3.0+ compatible
    
    @staticmethod
    def _encode_session(hour):
        """Map hour to trading session"""
        if 8 <= hour < 12:
            return 0  # London
        elif 12 <= hour < 16:
            return 1  # NY
        elif 0 <= hour < 8:
            return 2  # Asian
        else:
            return 3  # Off-hours
    
    def label_regimes(self, df: pd.DataFrame) -> pd.Series:
        """
        Create regime labels from historical OHLC data.
        
        CRITICAL FIX (research): Use forward-looking dispersion, not MA spread
        to avoid label leakage with RL observations.
        
        Logic:
        - DEAD: ATR < 25th percentile
        - VOLATILE: Future realized range > threshold AND ATR > median
        - TREND: High directional consistency (>65%)
        - RANGE: Everything else (NOT tradeable initially)
        """
        
        labels = []
        
        # Calculate percentiles
        atr_25 = df['atr_14'].quantile(0.25)
        atr_50 = df['atr_14'].quantile(0.50)
        
        # Calculate forward-looking realized range (24 bars ahead)
        future_high = df['High'].shift(-24).rolling(24).max()
        future_low = df['Low'].shift(-24).rolling(24).min()
        future_range = (future_high - future_low) / df['Close']
        future_range_threshold = future_range.quantile(0.65)
        
        for i in range(len(df)):
            atr = df['atr_14'].iloc[i]
            fut_range = future_range.iloc[i] if i < len(future_range) else 0
            
            # Calculate directional consistency (past 20 bars)
            if i >= 20:
                returns = df['Close'].iloc[i-20:i].diff()
                dir_cons = abs(returns.sum()) / (abs(returns).sum() + 1e-8)
            else:
                dir_cons = 0.5
            
            # Labeling logic (no MA spread to avoid leakage!)
            if atr < atr_25:
                labels.append('DEAD')
            elif fut_range > future_range_threshold and atr > atr_50:
                labels.append('VOLATILE')
            elif dir_cons > 0.65:  # Strong directional trend
                labels.append('TREND')
            else:
                labels.append('RANGE')  # Not traded initially
        
        return pd.Series(labels, index=df.index, name='regime')
    
    def fit(self, df: pd.DataFrame):
        """
        Train classifier on labeled historical data.
        
        Args:
            df: DataFrame with OHLC, indicators, and 'regime' column
        """
        
        # Extract features
        X = self._extract_features(df)
        y = df['regime']
        
        # Remove NaN rows
        mask = ~(X.isna().any(axis=1) | y.isna())
        X = X[mask]
        y = y[mask]
        
        # Store feature names
        self.feature_names = X.columns.tolist()
        
        # Scale and train
        X_scaled = self.scaler.fit_transform(X)
        self.model.fit(X_scaled, y)
        
        self.is_fitted = True
        
        # Print training stats
        train_score = self.model.score(X_scaled, y)
        print(f"✓ Regime classifier trained")
        print(f"  Training accuracy: {train_score:.3f}")
        print(f"  Features: {len(self.feature_names)}")
        print(f"  Samples: {len(X)}")
        
        # Class distribution
        print(f"\n  Regime distribution:")
        for regime, count in y.value_counts().items():
            print(f"    {regime}: {count} ({count/len(y)*100:.1f}%)")
    
    def predict(self, features: np.ndarray) -> str:
        """
        Predict regime for current market state.
        
        Args:
            features: Feature vector (must match training features)
            
        Returns:
            regime: One of ['TREND', 'VOLATILE', 'RANGE', 'DEAD']
        """
        if not self.is_fitted:
            raise ValueError("Classifier not trained. Call fit() first.")
        
        # Reshape if needed
        if len(features.shape) == 1:
            features = features.reshape(1, -1)
        
        # Scale and predict
        features_scaled = self.scaler.transform(features)
        regime = self.model.predict(features_scaled)[0]
        
        return regime
    
    def should_allow_trading(self, regime: str) -> bool:
        """
        Gate-keeping: only trade in TREND or VOLATILE regimes.
        
        RANGE trading excluded (Research framework recommendation):
        - RANGE requires mean-reversion logic
        - RL agent designed for trend/momentum
        
        Args:
            regime: Predicted regime
            
        Returns:
            bool: True if safe to trade
        """
        return regime in ['TREND', 'VOLATILE']  # RANGE excluded
    
    def save(self, filepath: str):
        """Save trained model and scaler"""
        if not self.is_fitted:
            raise ValueError("Cannot save unfitted model")
        
        joblib.dump({
            'model': self.model,
            'scaler': self.scaler,
            'feature_names': self.feature_names
        }, filepath)
        print(f"✓ Regime classifier saved to: {filepath}")
    
    def load(self, filepath: str):
        """Load trained model and scaler"""
        data = joblib.load(filepath)
        self.model = data['model']
        self.scaler = data['scaler']
        self.feature_names = data['feature_names']
        self.is_fitted = True
        print(f"✓ Regime classifier loaded from: {filepath}")
    
    def get_feature_importance(self) -> pd.DataFrame:
        """Get feature importance scores"""
        if not self.is_fitted:
            raise ValueError("Classifier not trained")
        
        importance = pd.DataFrame({
            'feature': self.feature_names,
            'importance': self.model.feature_importances_
        }).sort_values('importance', ascending=False)
        
        return importance


# Helper function for training
def train_regime_classifier(df: pd.DataFrame, save_path: str = None) -> RegimeClassifier:
    """
    Train regime classifier on historical data.
    
    Args:
        df: DataFrame with OHLC and indicators
        save_path: Optional path to save trained model
        
    Returns:
        Trained RegimeClassifier
    """
    
    print("Training regime classifier...")
    
    # Create classifier
    classifier = RegimeClassifier()
    
    # Label historical regimes
    print("Labeling historical regimes...")
    df['regime'] = classifier.label_regimes(df)
    
    # Train
    classifier.fit(df)
    
    # Feature importance
    print("\nTop 5 important features:")
    importance = classifier.get_feature_importance()
    print(importance.head())
    
    # Save if requested
    if save_path:
        classifier.save(save_path)
    
    return classifier

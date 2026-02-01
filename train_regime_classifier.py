"""
Train and test the regime classifier
"""

import sys
sys.path.append('.')

from regime_classifier import train_regime_classifier
from indicators import load_and_preprocess_data

# Load data
print("Loading data...")
df, feature_cols, scaler = load_and_preprocess_data(
    'data/EURUSD_Candlestick_1_Hour_BID_01.07.2020-15.07.2023.csv',
    normalize=False,  # Don't normalize for regime classifier
    add_regime=False
)

print(f"Loaded {len(df)} bars")
print(f"Date range: {df.index[0]} to {df.index[-1]}")

# Train classifier
classifier = train_regime_classifier(
    df,
    save_path='./models/regime_classifier.pkl'
)

print("\n" + "="*80)
print("✓ Regime classifier training complete!")
print("="*80)

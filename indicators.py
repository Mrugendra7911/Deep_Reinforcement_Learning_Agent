import pandas as pd
import pandas_ta as ta
import numpy as np
from sklearn.preprocessing import RobustScaler
from typing import Tuple, List
from utils.data_utils import load_csv_robust, clean_ohlc_data, detect_market_regime


def load_and_preprocess_data(
    csv_path: str,
    normalize: bool = True,
    add_regime: bool = True
) -> Tuple[pd.DataFrame, List[str], RobustScaler]:
    """
    Loads EURUSD data from CSV and preprocesses it with ADVANCED technical features.

    Args:
        csv_path: Path to CSV file
        normalize: Whether to normalize features
        add_regime: Whether to add market regime detection

    Returns:
        Tuple of (DataFrame, feature_columns, scaler)
        - DataFrame: OHLCV data with all features
        - feature_columns: List of feature column names to use for training
        - scaler: Fitted RobustScaler (None if normalize=False)
    """
    # Load data with robust encoding detection (auto-detects datetime column)
    df = load_csv_robust(csv_path)

    # Clean data
    df = clean_ohlc_data(df, verbose=True)

    # Ensure numeric
    for col in ["Open", "High", "Low", "Close", "Volume"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # ============================================
    # TECHNICAL INDICATORS
    # ============================================

    # --- Trend Indicators ---
    df["rsi_14"] = ta.rsi(df["Close"], length=14)
    
    # Moving averages
    df["ma_20"] = ta.sma(df["Close"], length=20)
    df["ma_50"] = ta.sma(df["Close"], length=50)
    df["ma_200"] = ta.sma(df["Close"], length=200)

    # MA slopes (rate of change)
    df["ma_20_slope"] = df["ma_20"].diff()
    df["ma_50_slope"] = df["ma_50"].diff()

    # Distance from MAs (relative positioning)
    df["close_ma20_diff"] = df["Close"] - df["ma_20"]
    df["close_ma50_diff"] = df["Close"] - df["ma_50"]
    df["close_ma200_diff"] = df["Close"] - df["ma_200"]

    # MA spread and cross signals
    df["ma_spread"] = df["ma_20"] - df["ma_50"]
    df["ma_spread_slope"] = df["ma_spread"].diff()

    # --- Volatility Indicators ---
    df["atr_14"] = ta.atr(df["High"], df["Low"], df["Close"], length=14)
    
    # Volatility ratio (recent vs historical)
    df["atr_50"] = ta.atr(df["High"], df["Low"], df["Close"], length=50)
    df["volatility_ratio"] = df["atr_14"] / (df["atr_50"] + 1e-8)

    # === BOLLINGER BANDS ===
    bb = ta.bbands(close=df["Close"], length=20, std=2)
    if bb is not None:
        # pandas_ta 0.4.x format: BBL_20_2.0_2.0, BBM_20_2.0_2.0, BBU_20_2.0_2.0, etc.
        bb_cols = list(bb.columns)
        # Find the upper, middle, lower columns
        bb_upper_col = [c for c in bb_cols if c.startswith('BBU_')][0] if any(c.startswith('BBU_') for c in bb_cols) else None
        bb_middle_col = [c for c in bb_cols if c.startswith('BBM_')][0] if any(c.startswith('BBM_') for c in bb_cols) else None
        bb_lower_col = [c for c in bb_cols if c.startswith('BBL_')][0] if any(c.startswith('BBL_') for c in bb_cols) else None
        
        if bb_upper_col and bb_middle_col and bb_lower_col:
            df["bb_upper"] = bb[bb_upper_col]
            df["bb_middle"] = bb[bb_middle_col]
            df["bb_lower"] = bb[bb_lower_col]
            df["bb_width"] = (df["bb_upper"] - df["bb_lower"]) / df["bb_middle"]
            df["bb_pct"] = (df["Close"] - df["bb_lower"]) / (df["bb_upper"] - df["bb_lower"])
        else:
            # Fallback if columns not found
            df["bb_width"] = 0
            df["bb_pct"] = 0.5
    else:
        df["bb_width"] = 0
        df["bb_pct"] = 0.5

    # --- Momentum Indicators ---
    df["roc_5"] = ta.roc(df["Close"], length=5)
    df["roc_10"] = ta.roc(df["Close"], length=10)

    # MACD
    macd = ta.macd(df["Close"], fast=12, slow=26, signal=9)
    if macd is not None:
        df["macd"] = macd["MACD_12_26_9"]
        df["macd_signal"] = macd["MACDs_12_26_9"]
        df["macd_hist"] = macd["MACDh_12_26_9"]
    else:
        df["macd"] = 0
        df["macd_signal"] = 0
        df["macd_hist"] = 0

    # Stochastic
    stoch = ta.stoch(df["High"], df["Low"], df["Close"], k=14, d=3)
    if stoch is not None:
        df["stoch_k"] = stoch["STOCHk_14_3_3"]
        df["stoch_d"] = stoch["STOCHd_14_3_3"]
    else:
        df["stoch_k"] = 50
        df["stoch_d"] = 50

    # --- Price Patterns ---
    df["higher_high"] = (df["High"] > df["High"].shift(1)).astype(int)
    df["lower_low"] = (df["Low"] < df["Low"].shift(1)).astype(int)

    # Candle body/wick ratios
    df["body"] = abs(df["Close"] - df["Open"])
    df["upper_wick"] = df["High"] - df[["Close", "Open"]].max(axis=1)
    df["lower_wick"] = df[["Close", "Open"]].min(axis=1) - df["Low"]
    df["body_to_range"] = df["body"] / (df["High"] - df["Low"] + 1e-8)

    # --- Volume Indicators (if available) ---
    if "Volume" in df.columns:
        df["volume_sma_20"] = df["Volume"].rolling(20).mean()
        df["volume_ratio"] = df["Volume"] / (df["volume_sma_20"] + 1e-8)
    else:
        df["volume_ratio"] = 1.0

    # --- Time-Based Features ---
    df["hour"] = df.index.hour
    df["day_of_week"] = df.index.dayofweek

    # Trading session indicators
    df["is_london_session"] = ((df["hour"] >= 8) & (df["hour"] < 16)).astype(int)
    df["is_ny_session"] = ((df["hour"] >= 13) & (df["hour"] < 21)).astype(int)
    df["is_asian_session"] = ((df["hour"] >= 0) & (df["hour"] < 8)).astype(int)

    # --- Market Regime ---
    if add_regime:
        df = detect_market_regime(df, window=100)
        # Convert regime to numeric
        df["regime_trending"] = (df["regime"] == "trending").astype(int)

    # Drop initial NaNs from indicators
    df.dropna(inplace=True)

    # ============================================
    # FEATURE SELECTION
    # ============================================
    # Select features for the agent (exclude raw price levels and intermediate calculations)
    feature_cols = [
        # Trend
        "rsi_14",
        "ma_20_slope",
        "ma_50_slope",
        "close_ma20_diff",
        "close_ma50_diff",
        "close_ma200_diff",
        "ma_spread",
        "ma_spread_slope",
        
        # Volatility
        "atr_14",
        "volatility_ratio",
        "bb_width",
        "bb_pct",
        
        # Momentum
        "roc_5",
        "roc_10",
        "macd",
        "macd_signal",
        "macd_hist",
        "stoch_k",
        "stoch_d",
        
        # Price patterns
        "higher_high",
        "lower_low",
        "body_to_range",
        
        # Volume
        "volume_ratio",
        
        # Time features
        "hour",
        "day_of_week",
        "is_london_session",
        "is_ny_session",
        "is_asian_session",
    ]

    # Add regime if enabled
    if add_regime:
        feature_cols.append("regime_trending")

    # ============================================
    # NORMALIZATION
    # ============================================
    scaler = None
    if normalize:
        scaler = RobustScaler()  # Robust to outliers
        # Note: Fit on entire dataset here; in production, fit ONLY on train set
        df[feature_cols] = scaler.fit_transform(df[feature_cols])
        print(f"✓ Features normalized using RobustScaler")

    print(f"✓ Loaded {len(df)} bars with {len(feature_cols)} features")
    
    return df, feature_cols, scaler


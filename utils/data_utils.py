"""
Data utilities for loading and validating trading data.
"""

import pandas as pd
import numpy as np
from typing import List, Tuple


def load_csv_robust(file_path: str, datetime_col: str = None) -> pd.DataFrame:
    """
    Load CSV with automatic encoding detection and datetime column auto-detection.
    
    Args:
        file_path: Path to CSV file
        datetime_col: Name of datetime column (optional, will auto-detect if None)
        
    Returns:
        DataFrame with datetime index
    """
    encodings = ['utf-8', 'utf-16', 'utf-16-le', 'latin-1', 'iso-8859-1']
    
    for encoding in encodings:
        try:
            # First, load without parsing dates to check columns
            df = pd.read_csv(file_path, encoding=encoding, nrows=5)
            df.columns = df.columns.str.strip()
            
            # Auto-detect datetime column if not specified
            if datetime_col is None:
                # Common datetime column names
                possible_datetime_cols = ['Time (EET)', 'Gmt time', 'GMT time', 'Date', 'Time', 'Datetime', 'timestamp']
                for col in possible_datetime_cols:
                    if col in df.columns:
                        datetime_col = col
                        print(f"✓ Auto-detected datetime column: '{datetime_col}'")
                        break
            
            # Now load the full file with proper datetime parsing
            if datetime_col and datetime_col in df.columns:
                df = pd.read_csv(
                    file_path,
                    encoding=encoding,
                    parse_dates=[datetime_col],
                    dayfirst=True
                )
            else:
                df = pd.read_csv(file_path, encoding=encoding)
            
            # Strip whitespace from column names
            df.columns = df.columns.str.strip()
            
            # Set datetime index if column exists
            if datetime_col and datetime_col in df.columns:
                df = df.set_index(datetime_col)
                df.sort_index(inplace=True)
            
            print(f"✓ Successfully loaded {file_path} with encoding: {encoding}")
            return df
            
        except (UnicodeDecodeError, UnicodeError):
            continue
        except Exception as e:
            # Only print error if it's not a parse_dates issue (we handle that by trying without dates)
            if "parse_dates" not in str(e):
                print(f"Error with encoding {encoding}: {e}")
            continue
    
    raise ValueError(f"Could not read {file_path} with any standard encoding")


def validate_ohlc_data(df: pd.DataFrame) -> List[str]:
    """
    Validate OHLC data integrity.
    
    Args:
        df: DataFrame with OHLC columns
        
    Returns:
        List of error messages (empty if valid)
    """
    errors = []
    
    required_cols = ['Open', 'High', 'Low', 'Close']
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        errors.append(f"Missing required columns: {missing_cols}")
        return errors
    
    # Check for missing values
    null_counts = df[required_cols].isnull().sum()
    if null_counts.any():
        errors.append(f"Missing values detected: {null_counts[null_counts > 0].to_dict()}")
    
    # Check OHLC consistency
    invalid_ohlc = (
        (df['High'] < df['Low']) |
        (df['Close'] > df['High']) |
        (df['Close'] < df['Low']) |
        (df['Open'] > df['High']) |
        (df['Open'] < df['Low'])
    )
    
    if invalid_ohlc.any():
        n_invalid = invalid_ohlc.sum()
        errors.append(f"Invalid OHLC bars detected: {n_invalid} ({n_invalid/len(df)*100:.2f}%)")
        
        # Show first few invalid bars
        invalid_rows = df[invalid_ohlc].head()
        errors.append(f"Sample invalid bars:\n{invalid_rows[required_cols]}")
    
    # Check for duplicates in index
    if df.index.duplicated().any():
        n_dupes = df.index.duplicated().sum()
        errors.append(f"Duplicate timestamps detected: {n_dupes}")
    
    # Check for zero or negative prices
    price_check = (df[required_cols] <= 0).any(axis=1)
    if price_check.any():
        errors.append(f"Zero or negative prices detected: {price_check.sum()} bars")
    
    return errors


def clean_ohlc_data(df: pd.DataFrame, verbose: bool = True) -> pd.DataFrame:
    """
    Clean OHLC data by removing invalid bars.
    
    Args:
        df: DataFrame with OHLC data
        verbose: Print cleaning actions
        
    Returns:
        Cleaned DataFrame
    """
    initial_len = len(df)
    
    # Remove rows with missing values
    df = df.dropna(subset=['Open', 'High', 'Low', 'Close'])
    
    # Remove invalid OHLC bars
    valid_ohlc = (
        (df['High'] >= df['Low']) &
        (df['Close'] <= df['High']) &
        (df['Close'] >= df['Low']) &
        (df['Open'] <= df['High']) &
        (df['Open'] >= df['Low']) &
        (df['Open'] > 0) &
        (df['High'] > 0) &
        (df['Low'] > 0) &
        (df['Close'] > 0)
    )
    
    df = df[valid_ohlc]
    
    # Remove duplicate indices
    df = df[~df.index.duplicated(keep='first')]
    
    if verbose:
        removed = initial_len - len(df)
        if removed > 0:
            print(f"⚠ Cleaned data: removed {removed} invalid bars ({removed/initial_len*100:.2f}%)")
        else:
            print("✓ Data is clean: no invalid bars found")
    
    return df


def split_train_test(
    df: pd.DataFrame,
    train_pct: float = 0.8
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Split data into train and test sets (temporal split).
    
    Args:
        df: DataFrame to split
        train_pct: Percentage for training (0-1)
        
    Returns:
        Tuple of (train_df, test_df)
    """
    split_idx = int(len(df) * train_pct)
    train_df = df.iloc[:split_idx].copy()
    test_df = df.iloc[split_idx:].copy()
    
    print(f"Train set: {len(train_df)} bars ({train_df.index[0]} to {train_df.index[-1]})")
    print(f"Test set:  {len(test_df)} bars ({test_df.index[0]} to {test_df.index[-1]})")
    
    return train_df, test_df


def detect_market_regime(df: pd.DataFrame, window: int = 100) -> pd.DataFrame:
    """
    Detect market regime (trending vs ranging).
    
    Args:
        df: DataFrame with OHLC data
        window: Lookback window for regime detection
        
    Returns:
        DataFrame with 'regime' column added
    """
    # Average Daily Range over window
    adr = df['High'].rolling(window).max() - df['Low'].rolling(window).min()
    
    # ATR
    high_low = df['High'] - df['Low']
    high_close = np.abs(df['High'] - df['Close'].shift())
    low_close = np.abs(df['Low'] - df['Close'].shift())
    tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    atr = tr.rolling(14).mean()
    
    # If ADR >> ATR, market is trending
    regime_ratio = adr / (atr + 1e-8)
    df['regime'] = np.where(regime_ratio > 3, 'trending', 'ranging')
    df['regime_ratio'] = regime_ratio
    
    return df

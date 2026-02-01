"""
Simple unit tests for the trading environment.
"""

import pytest
import numpy as np
import pandas as pd
from trading_env import ForexTradingEnv


@pytest.fixture
def sample_data():
    """Create sample OHLCV data for testing."""
    n_bars = 500
    dates = pd.date_range('2020-01-01', periods=n_bars, freq='1H')
    
    # Simple random walk prices
    np.random.seed(42)
    close = 1.1000 + np.cumsum(np.random.randn(n_bars) * 0.0001)
    high = close + np.abs(np.random.randn(n_bars) * 0.0002)
    low = close - np.abs(np.random.randn(n_bars) * 0.0002)
    open_price = close + np.random.randn(n_bars) * 0.0001
    volume = np.random.randint(100, 1000, n_bars)
    
    df = pd.DataFrame({
        'Open': open_price,
        'High': high,
        'Low': low,
        'Close': close,
        'Volume': volume,
        'feature1': np.random.randn(n_bars),
        'feature2': np.random.randn(n_bars),
        'feature3': np.random.randn(n_bars),
    }, index=dates)
    
    return df


def test_environment_initialization(sample_data):
    """Test that environment initializes correctly."""
    env = ForexTradingEnv(
        df=sample_data,
        window_size=30,
        sl_options=[10, 20, 30],
        tp_options=[10, 20, 30],
        feature_columns=['feature1', 'feature2', 'feature3']
    )
    
    assert env.window_size == 30
    assert len(env.sl_options) == 3
    assert len(env.tp_options) == 3
    assert env.n_steps == len(sample_data)


def test_position_opening(sample_data):
    """Test opening a position."""
    env = ForexTradingEnv(
        df=sample_data,
        window_size=30,
        sl_options=[20],
        tp_options=[30],
        feature_columns=['feature1', 'feature2', 'feature3']
    )
    
    env.reset()
    
    # Open long position
    env._open_position(direction=1, sl_pips=20, tp_pips=30)
    
    assert env.position == 1
    assert env.entry_price is not None
    assert env.tp_price > env.entry_price
    assert env.sl_price < env.entry_price


def test_position_closing(sample_data):
    """Test closing a position."""
    env = ForexTradingEnv(
        df=sample_data,
        window_size=30,
        sl_options=[20],
        tp_options=[30],
        feature_columns=['feature1', 'feature2', 'feature3']
    )
    
    env.reset()
    
    # Open and close position
    env._open_position(direction=1, sl_pips=20, tp_pips=30)
    initial_equity = env.equity_usd
    
    exit_price = env.entry_price + 10 * env.pip_value  # +10 pips
    net_pips = env._close_position("TEST", exit_price)
    
    assert env.position == 0
    assert env.entry_price is None
    assert env.equity_usd != initial_equity  # Equity changed


def test_observation_shape(sample_data):
    """Test observation space shape."""
    env = ForexTradingEnv(
        df=sample_data,
        window_size=30,
        sl_options=[20],
        tp_options=[30],
        feature_columns=['feature1', 'feature2', 'feature3']
    )
    
    obs, _ = env.reset()
    
    # Should be (window_size, num_features + 3 state features)
    expected_shape = (30, 3 + 3)  # 3 features + 3 state features
    assert obs.shape == expected_shape


def test_step_function(sample_data):
    """Test environment step function."""
    env = ForexTradingEnv(
        df=sample_data,
        window_size=30,
        sl_options=[20],
        tp_options=[30],
        feature_columns=['feature1', 'feature2', 'feature3']
    )
    
    env.reset()
    
    # Take HOLD action
    obs, reward, terminated, truncated, info = env.step(0)
    
    assert obs is not None
    assert isinstance(reward, (int, float))
    assert isinstance(terminated, bool)
    assert isinstance(truncated, bool)
    assert isinstance(info, dict)


def test_max_drawdown_termination(sample_data):
    """Test that environment terminates on max drawdown."""
    env = ForexTradingEnv(
        df=sample_data,
        window_size=30,
        sl_options=[20],
        tp_options=[30],
        feature_columns=['feature1', 'feature2', 'feature3'],
        use_risk_manager=True,
        max_drawdown_pct=0.20  # 20% max drawdown
    )
    
    env.reset()
    
    # Simulate large loss
    env.equity_usd = 5000  # 50% loss
    env.risk_manager.update_equity(5000)
    
    # Step should trigger termination
    obs, reward, terminated, truncated, info = env.step(0)
    
    assert terminated == True
    assert info.get('termination_reason') == 'MAX_DRAWDOWN_HIT'


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

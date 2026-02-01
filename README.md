# Deep Reinforcement Learning Trading Agent

A regime-aware algorithmic trading system for EUR/USD using Deep RL (PPO/DQN) with custom convex reward functions and drawdown constraints. Features market regime classification (TREND/VOLATILE/RANGE/DEAD), bootstrap experience buffer for sparse rewards, and comprehensive walk-forward validation framework.

## 🎯 Project Overview

This project explores **off-policy reinforcement learning** for selective forex trading with risk management. The agent learns to trade EUR/USD 1H by:
- **Classifying market regimes** (Random Forest) to filter tradeable conditions
- **Bootstrap experience** to seed learning with profitable examples
- **Convex reward shaping** for P&L with exponential drawdown penalties
- **Walk-forward optimization** for robust out-of-sample validation

## 📊 Key Features

- **Multi-Algorithm Support**: PPO (on-policy), DQN (off-policy discrete), SAC implementation ready
- **Regime-Based Gating**: Only trades in TREND/VOLATILE regimes (filtered via ML classifier)
- **Risk-Aware Rewards**: Convex P&L rewards with drawdown constraints (target <15% DD)
- **Bootstrap Learning**: Pre-seeds replay buffer with winning trades for sparse reward environments
- **Technical Indicators**: 28 features including EMAs, RSI, ATR, MACD, Bollinger Bands, volatility measures

## 🏗️ Architecture

```
├── trading_env_v2.py          # Custom Gym environment with regime gating
├── regime_classifier.py        # Random Forest regime classifier
├── indicators.py               # Technical indicator calculations
├── train_agent_dqn.py         # DQN training with bootstrap
├── train_agent_v2_bootstrapped.py  # PPO training
├── bootstrap_experience.py     # Bootstrap buffer generation
├── test_agent_dqn.py          # Performance validation
└── train_walk_forward.py      # WFO framework
```

## 🚀 Quick Start

### Installation

```bash
# Clone the repository
git clone https://github.com/Mrugendra7911/Deep_Reinforcement_Learning_Agent.git
cd Deep_Reinforcement_Learning_Agent

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r Requirements.txt
```

### Training

```bash
# 1. Train regime classifier (one-time)
python train_regime_classifier.py

# 2. Generate bootstrap experience
python bootstrap_experience.py

# 3. Train DQN agent (recommended)
python train_agent_dqn.py

# 4. Test performance
python test_agent_dqn.py
```

## 📈 Performance Metrics

The system tracks 4 critical behavioral metrics:
1. **WAIT %**: Target 65-80% (selective trading)
2. **Trades per episode**: Target >0, <50
3. **Max episode reward**: Target persistently >0
4. **Worst drawdown**: Target <15%

## 🔬 Research Status

**Current Findings**:
- ✅ PPO: Too conservative (100% WAIT, 0 trades)
- ⚠️ DQN: Finds profit (+0.68 max reward) but overtrades (85% DD)
- 🔄 **Next**: Fix drawdown penalty + retrain

**Key Insight**: Profit is learnable from EUR/USD 1H data, but risk constraints need strengthening.

## 📁 Project Structure

```
data/                   # EUR/USD 1H OHLCV data
models/                 # Trained models (.zip)
checkpoints_dqn/        # Training checkpoints
tensorboard_log_dqn/    # TensorBoard logs
results_dqn/            # Evaluation results
config.yaml             # Hyperparameters
```

## 🛠️ Configuration

Key parameters in `config.yaml`:
- `gamma`: 0.995 (long-horizon returns)
- `buffer_size`: 1M (for sparse rewards)
- `exploration_final_eps`: 0.05 (DQN exploration)
- `sl_pips`: 30, `tp_pips`: 60 (risk/reward 1:2)

## 📊 Regime Classification

The Random Forest classifier labels bars as:
- **TREND**: Directional movement (trade direction)
- **VOLATILE**: High ATR + breakouts (trade cautiously)
- **RANGE**: Sideways consolidation (WAIT)
- **DEAD**: Low volatility noise (WAIT)

Trading is **only permitted** in TREND and VOLATILE regimes.

## 🎓 Learning Approach

1. **Bootstrap Phase**: Collect 6K transitions with random trading
2. **Seed Replay Buffer**: Initialize DQN with winning examples
3. **Off-Policy Learning**: DQN learns from rare wins repeatedly
4. **Exploration Decay**: ε: 1.0 → 0.05 over 120K steps

## ⚠️ Known Issues

- Drawdown penalty too weak (linear, needs exponential)
- DQN Q-value overestimation (needs Double DQN)
- Regime gating verification needed

## 📚 References

- Stable-Baselines3 for RL algorithms
- Gymnasium for environment interface
- scikit-learn for regime classification

## 📄 License

MIT License

## 👤 Author

**Mrugendra**  
GitHub: [@Mrugendra7911](https://github.com/Mrugendra7911)

---

**Note**: This is a research project. Do not use for live trading without extensive validation and risk management.

# Deep_Reinforcement_Learning_Agent
Deep Reinforcement Learning trading agent (PPO/DQN) for EUR/USD with regime-based gating and risk-aware reward shaping. Implements bootstrap experience buffers, convex P&amp;L rewards, and drawdown constraints for selective algorithmic trading under sparse reward conditions.

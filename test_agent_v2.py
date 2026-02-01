"""
Test V2 agent and analyze BEHAVIORAL METRICS (not just PnL)

Research guidance: Compare behavior, not returns:
- WAIT frequency (target: 60-80%)
- Regime gating (trades only in TREND/VOLATILE)
- Drawdown control (target: <15%)
- Trade count (target: 1-3/day)
"""

import yaml
import numpy as np
import pandas as pd
from stable_baselines3 import PPO
from trading_env_v2 import ForexTradingEnvV2
from indicators import load_and_preprocess_data
from regime_classifier import RegimeClassifier

print("="*80)
print("V2 BEHAVIORAL ANALYSIS")
print("="*80)

# Load config
with open('config.yaml', 'r') as f:
    config = yaml.safe_load(f)

# Load data
print("\n1. Loading test data...")
df, feature_cols, scaler = load_and_preprocess_data(
    config['data']['train_file'],
    normalize=False,
    add_regime=False
)

split_idx = int(len(df) * config['training']['train_test_split'])
test_df = df.iloc[split_idx:].copy()
print(f"✓ Test set: {len(test_df)} bars")

# Load classifier
print("\n2. Loading regime classifier...")
classifier = RegimeClassifier()
classifier.load('./models/regime_classifier.pkl')

# Create test environment
print("\n3. Creating test environment...")
test_env = ForexTradingEnvV2(
    df=test_df,
    feature_columns=feature_cols,
    regime_classifier=classifier,
    window_size=config['environment']['window_size'],
    pip_value=0.0001,
    spread_pips=config['environment']['spread_pips'],
    initial_balance=10000.0,
    sl_pips=config['environment']['sl_options'][1],
    tp_pips=config['environment']['tp_options'][1],
    random_start=False,  # Sequential test
    min_episode_steps=200
)

# Load model
print("\n4. Loading trained model...")
model = PPO.load("./models/ppo_v2_final")
print("✓ Model loaded")

# Run episode
print("\n5. Running test episode...")
print("="*80)

obs, info = test_env.reset()
done = False
step = 0

# Track behavioral metrics
action_counts = {0: 0, 1: 0, 2: 0}  # WAIT, LONG, SHORT
trades_by_regime = {'TREND': 0, 'VOLATILE': 0, 'RANGE': 0, 'DEAD': 0}
equity_curve = [10000.0]
max_dd = 0.0
trade_count = 0
regime_history = []

while not done and step < 5271:  # Full test set
    action, _states = model.predict(obs, deterministic=True)
    action = int(action)
    action_counts[action] += 1
    
    obs, reward, done, truncated, info = test_env.step(action)
    
    # Track regime
    if 'regime' in info and info['regime']:
        regime_history.append(info['regime'])
        if action > 0:  # LONG or SHORT
            trades_by_regime[info['regime']] += 1
    
    # Track equity
    equity_curve.append(info['equity'])
    
    # Track drawdown
    peak = max(equity_curve)
    dd = (peak - info['equity']) / peak
    max_dd = max(max_dd, dd)
    
    step += 1
    
    if step % 1000 == 0:
        print(f"  Step {step:,}: Equity ${info['equity']:.2f}, DD {dd*100:.1f}%, WAIT {action_counts[0]/step*100:.1f}%")

print("="*80)
print("\n✅ TEST COMPLETE - BEHAVIORAL ANALYSIS")
print("="*80)

# Action distribution
total_actions = sum(action_counts.values())
wait_pct = action_counts[0] / total_actions * 100
long_pct = action_counts[1] / total_actions * 100
short_pct = action_counts[2] / total_actions * 100

print("\n📊 ACTION DISTRIBUTION:")
print(f"  WAIT:  {action_counts[0]:,} ({wait_pct:.1f}%)")
print(f"  LONG:  {action_counts[1]:,} ({long_pct:.1f}%)")
print(f"  SHORT: {action_counts[2]:,} ({short_pct:.1f}%)")

# Research framework target: 60-80% WAIT
if 60 <= wait_pct <= 80:
    print(f"  ✅ WAIT frequency in target range (60-80%)")
elif wait_pct > 80:
    print(f"  ⚠️ WAIT too high (>80%) - might be too conservative")
else:
    print(f"  ❌ WAIT too low (<60%) - overtrading")

# Regime gating
print("\n🎯 REGIME GATING:")
total_trades = sum(trades_by_regime.values())
if total_trades > 0:
    for regime, count in trades_by_regime.items():
        pct = count / total_trades * 100
        print(f"  {regime}: {count} trades ({pct:.1f}%)")
    
    # Check if trading in DEAD/RANGE
    bad_trades = trades_by_regime['DEAD'] + trades_by_regime['RANGE']
    if bad_trades == 0:
        print(f"  ✅ No trades in DEAD/RANGE (regime gating works!)")
    else:
        print(f"  ⚠️ {bad_trades} trades in DEAD/RANGE (gating leak)")
else:
    print("  ⚠️ No trades executed (agent too conservative)")

# Drawdown control
print("\n📉 RISK METRICS:")
print(f"  Max Drawdown: {max_dd*100:.2f}%")
if max_dd < 0.15:
    print(f"  ✅ Drawdown < 15% (target)")
elif max_dd < 0.20:
    print(f"  ⚠️ Drawdown 15-20% (acceptable)")
else:
    print(f"  ❌ Drawdown > 20% (too risky)")

# PnL (secondary metric)
final_equity = equity_curve[-1]
total_return = (final_equity - 10000) / 10000 * 100
print(f"\n💰 RETURNS (Secondary):")
print(f"  Initial: $10,000")
print(f"  Final:   ${final_equity:,.2f}")
print(f"  Return:  {total_return:+.2f}%")

# Verdict
print("\n" + "="*80)
print("VERDICT:")
print("="*80)

pass_count = 0
if 60 <= wait_pct <= 80:
    pass_count += 1
if bad_trades == 0:
    pass_count += 1
if max_dd < 0.15:
    pass_count += 1

if pass_count == 3:
    print("✅ ALL BEHAVIORAL METRICS PASS - Ready for Week 3")
elif pass_count >= 2:
    print("⚠️ PARTIAL PASS - Some metrics need attention")
else:
    print("❌ BEHAVIORAL METRICS FAIL - Review logs, don't add shaping")

print(f"\nPassed: {pass_count}/3 behavioral checks")
print("\nRemember: Research framework said 'Compare behavior, not returns'")

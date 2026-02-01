"""
Test DQN Agent - Research 4 Critical Metrics

Same validation, now for DQN (off-policy, discrete actions):
1. WAIT % (target: 65-80%)
2. Trades per episode (target: >0, not excessive)
3. ep_rew_max (target: persistently positive)
4. Worst drawdown (target: <15%)
"""

import yaml
import numpy as np
from stable_baselines3 import DQN
from trading_env_v2 import ForexTradingEnvV2
from indicators import load_and_preprocess_data
from regime_classifier import RegimeClassifier

print("="*80)
print("DQN V2 - BEHAVIORAL VALIDATION")
print("="*80)
print("\nResearch 4 Critical Metrics")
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
    random_start=False,
    min_episode_steps=200
)

# Load model
print("\n4. Loading DQN model...")
model = DQN.load("./models/dqn_v2_final")
print("✓ Model loaded")

# Run test episode
print("\n5. Running test episode...")
print("="*80)

obs, info = test_env.reset()
done = False
step = 0

# Track metrics
action_counts = {0: 0, 1: 0, 2: 0}  # WAIT, LONG, SHORT
equity_curve = [10000.0]
all_rewards = []
max_reward_seen = float('-inf')
max_dd = 0.0
trade_count = 0

while not done and step < 5271:
    action, _states = model.predict(obs, deterministic=True)
    action = int(action)
    action_counts[action] += 1
    
    obs, reward, done, truncated, info = test_env.step(action)
    
    # Track equity
    equity_curve.append(info['equity'])
    
    # Track rewards
    if reward != 0:
        all_rewards.append(reward)
        max_reward_seen = max(max_reward_seen, reward)
        trade_count += 1
    
    # Track drawdown
    peak = max(equity_curve)
    dd = (peak - info['equity']) / peak
    max_dd = max(max_dd, dd)
    
    step += 1
    
    if step % 1000 == 0:
        wait_pct = action_counts[0] / step * 100
        print(f"  Step {step:,}: Equity ${info['equity']:.2f}, DD {dd*100:.1f}%, WAIT {wait_pct:.1f}%")

print("="*80)
print("\n✅ TEST COMPLETE - Research 4 Metrics")
print("="*80)

# 1. WAIT %
total_actions = sum(action_counts.values())
wait_pct = action_counts[0] / total_actions * 100

print(f"\n1️⃣ WAIT %: {wait_pct:.1f}%")
if 65 <= wait_pct <= 80:
    print(f"   ✅ In target range (65-80%)")
elif wait_pct > 90:
    print(f"   ⚠️ Still too high (>90%) - DQN conservative")
elif wait_pct < 40:
    print(f"   ❌ Too low (<40%) - overtrading")
else:
    print(f"   ⚠️ Outside ideal range, but learning")

# 2. Trades per episode
trades_per_episode = trade_count / (step / 5271) if step > 0 else 0

print(f"\n2️⃣ Trades per episode: {trades_per_episode:.1f}")
if trades_per_episode > 0 and trades_per_episode < 50:
    print(f"   ✅ Agent is trading (DQN unlocked trades!)")
elif trades_per_episode == 0:
    print(f"   ❌ Still 0 trades (problem persists)")
else:
    print(f"   ⚠️ High trade count (may be overtrading)")

# 3. ep_rew_max
print(f"\n3️⃣ ep_rew_max: {max_reward_seen:.2f}")
if max_reward_seen > 0:
    print(f"   ✅ Positive rewards observed (PROFIT EXISTS!)")
elif max_reward_seen == float('-inf'):
    print(f"   ❌ No rewards (no trades closed)")
else:
    print(f"   ⚠️ Only negative rewards (all losses)")

# 4. Worst drawdown
print(f"\n4️⃣ Worst drawdown: {max_dd*100:.2f}%")
if max_dd < 0.15:
    print(f"   ✅ Drawdown <15% (risk controlled)")
elif max_dd < 0.20:
    print(f"   ⚠️ Drawdown 15-20% (acceptable)")
else:
    print(f"   ❌ Drawdown >20% (too risky)")

# Final PnL
final_equity = equity_curve[-1]
total_return = (final_equity - 10000) / 10000 * 100

print(f"\n💰 Returns (Secondary):")
print(f"   Final Equity: ${final_equity:,.2f}")
print(f"   Return: {total_return:+.2f}%")

# Action breakdown
print(f"\n📊 Action Distribution:")
print(f"   WAIT:  {action_counts[0]:,} ({action_counts[0]/total_actions*100:.1f}%)")
print(f"   LONG:  {action_counts[1]:,} ({action_counts[1]/total_actions*100:.1f}%)")
print(f"   SHORT: {action_counts[2]:,} ({action_counts[2]/total_actions*100:.1f}%)")

# Research Verdict
print("\n" + "="*80)
print("REPORT TO research:")
print("="*80)
print(f"\n1. WAIT %: {wait_pct:.1f}%")
print(f"2. Trades/episode: {trades_per_episode:.1f}")
print(f"3. ep_rew_max: {max_reward_seen:.2f}")
print(f"4. Worst DD: {max_dd*100:.2f}%")

print("\n" + "="*80)
print("From these 4 numbers, Research framework will diagnose:")
print("  - Whether DQN succeeded where PPO failed")
print("  - Whether system is ready for WFO")
print("  - Whether EUR/USD is viable for production")
print("="*80)

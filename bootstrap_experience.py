"""
Bootstrap Experience Buffer - Root Cause 1 Fix

ChatGPT's prescribed solution:
"Run 1-2 episodes with random actions, collect transitions,
 seed replay buffer, start training normally."

This is NOT reward shaping. This is experience seeding.
Standard practice in sparse RL.
"""

import yaml
import numpy as np
import pickle
from trading_env_v2 import ForexTradingEnvV2
from indicators import load_and_preprocess_data
from regime_classifier import RegimeClassifier

print("="*80)
print("BOOTSTRAP EXPERIENCE BUFFER")
print("="*80)
print("\nPurpose: Let agent see that PROFIT EXISTS")
print("Method:  Random trading WITH regime context")
print("Result:  Seed buffer with wins/losses + regime correlation")
print("")
print("This is NOT shaping. This is information.")
print("="*80)

# Load config
with open('config.yaml', 'r') as f:
    config = yaml.safe_load(f)

# Load data
print("\n1. Loading training data...")
df, feature_cols, scaler = load_and_preprocess_data(
    config['data']['train_file'],
    normalize=False,
    add_regime=False
)

split_idx = int(len(df) * config['training']['train_test_split'])
train_df = df.iloc[:split_idx].copy()
print(f"✓ Loaded {len(train_df)} training bars")

# Load classifier (but we'll ignore it for bootstrap)
print("\n2. Loading regime classifier...")
classifier = RegimeClassifier()
classifier.load('./models/regime_classifier.pkl')

# Create environment WITH regime gating for bootstrap (CRITICAL FIX)
print("\n3. Creating bootstrap environment (regime filter ENABLED)...")
bootstrap_env = ForexTradingEnvV2(
    df=train_df,
    feature_columns=feature_cols,
    regime_classifier=classifier,  # KEEP regime gating ON!
    window_size=config['environment']['window_size'],
    pip_value=0.0001,
    spread_pips=config['environment']['spread_pips'],
    initial_balance=10000.0,
    sl_pips=config['environment']['sl_options'][1],
    tp_pips=config['environment']['tp_options'][1],
    random_start=True,
    min_episode_steps=200
)

print("✓ Environment created (regime gating ENABLED - preserves context)")

# Run random episodes
print("\n4. Running random exploration episodes...")
print("="*80)

num_episodes = 2
all_transitions = []
total_trades = 0
winning_trades = 0
losing_trades = 0

for ep in range(num_episodes):
    obs, info = bootstrap_env.reset()
    done = False
    step = 0
    episode_trades = 0
    episode_wins = 0
    
    print(f"\nEpisode {ep+1}/{num_episodes}:")
    
    while not done and step < 3000:
        # Random action: 70% WAIT, 15% LONG, 15% SHORT
        # (Biased toward action to force trades)
        action = np.random.choice([0, 1, 2], p=[0.70, 0.15, 0.15])
        
        next_obs, reward, done, truncated, info = bootstrap_env.step(action)
        
        # Collect transition
        transition = {
            'obs': obs.copy(),
            'action': action,
            'reward': reward,
            'next_obs': next_obs.copy(),
            'done': done,
            'info': info.copy()
        }
        all_transitions.append(transition)
        
        # Track if this was a trade close with reward
        if reward != 0:
            episode_trades += 1
            if reward > 0:
                episode_wins += 1
                winning_trades += 1
            else:
                losing_trades += 1
        
        obs = next_obs
        step += 1
    
    total_trades += episode_trades
    print(f"  Trades: {episode_trades}, Wins: {episode_wins}, Final equity: ${info['equity']:.2f}")

print("\n" + "="*80)
print("BOOTSTRAP SUMMARY")
print("="*80)
print(f"\nTotal transitions collected: {len(all_transitions):,}")
print(f"Total trades: {total_trades}")
print(f"  Winning: {winning_trades}")
print(f"  Losing: {losing_trades}")

if winning_trades > 0:
    print(f"\n✅ SUCCESS: Agent will now know profit exists!")
    print(f"   Win rate in bootstrap: {winning_trades/total_trades*100:.1f}%")
else:
    print(f"\n⚠️ WARNING: No winning trades in bootstrap")
    print(f"   Consider running more episodes or adjusting SL/TP")

# Save transitions
print(f"\n5. Saving bootstrap experience...")
with open('bootstrap_experience.pkl', 'wb') as f:
    pickle.dump(all_transitions, f)
print(f"✓ Saved to bootstrap_experience.pkl")

print("\n" + "="*80)
print("NEXT STEP")
print("="*80)
print("\nBootstrap complete. Now:")
print("1. Train v2 WITH this seeded experience")
print("2. Regime gating will be RE-ENABLED during training")
print("3. Agent starts knowing profit is possible")
print("")
print("Run: python train_agent_v2_bootstrapped.py")

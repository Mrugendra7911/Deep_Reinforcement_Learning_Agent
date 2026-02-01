"""
SAC Training - Off-Policy Approach (RECOMMENDED)

Why SAC:
- Off-policy: can use bootstrap replay buffer
- Designed for sparse rewards
- Entropy term balances WAIT vs TRADE
- Learns from rare wins repeatedly

What's unchanged:
✓ Environment (trading_env_v2.py)
✓ Reward (_calculate_convex_reward)
✓ Regime gating (classifier enabled)
✓ Risk engine (drawdown penalty)

What's changed:
❌ PPO → ✅ SAC (algorithm only)

research: "PPO served as baseline falsification. It proved
         this environment needs off-policy learning."
"""

import yaml
import pickle
import numpy as np
from stable_baselines3 import DQN
from stable_baselines3.common.callbacks import CheckpointCallback, EvalCallback
from stable_baselines3.common.monitor import Monitor
from trading_env_v2 import ForexTradingEnvV2
from indicators import load_and_preprocess_data
from regime_classifier import RegimeClassifier

print("="*80)
print("DQN TRAINING - Off-Policy Approach (Off-Policy)")
print("="*80)
print("\n'PPO didn't fail. PPO passed its test.'")
print("It proved this environment demands off-policy learning.\n")
print("NOTE: Using DQN instead of SAC (discrete actions)")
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
test_df = df.iloc[split_idx:].copy()
print(f"✓ Train: {len(train_df)} bars")
print(f"✓ Test:  {len(test_df)} bars")

# Load classifier
print("\n2. Loading regime classifier...")
classifier = RegimeClassifier()
classifier.load('./models/regime_classifier.pkl')
print("✓ Regime classifier loaded (gating ENABLED)")

# Create training environment
print("\n3. Creating training environment...")
train_env = ForexTradingEnvV2(
    df=train_df,
    feature_columns=feature_cols,
    regime_classifier=classifier,  # Regime gating ON
    window_size=config['environment']['window_size'],
    pip_value=0.0001,
    spread_pips=config['environment']['spread_pips'],
    initial_balance=10000.0,
    sl_pips=config['environment']['sl_options'][1],
    tp_pips=config['environment']['tp_options'][1],
    random_start=True,
    min_episode_steps=200
)
train_env = Monitor(train_env)
print("✓ Training environment created")

# Create eval environment
print("\n4. Creating evaluation environment...")
eval_env = ForexTradingEnvV2(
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
eval_env = Monitor(eval_env)
print("✓ Evaluation environment created")

# Load bootstrap experience
print("\n5. Loading bootstrap experience...")
try:
    with open('bootstrap_experience.pkl', 'rb') as f:
        bootstrap_transitions = pickle.load(f)
    print(f"✓ Loaded {len(bootstrap_transitions):,} bootstrap transitions")
    print(f"  (This will seed SAC's replay buffer)")
except FileNotFoundError:
    print("⚠️ No bootstrap file found - starting from scratch")
    bootstrap_transitions = None

# Create SAC model
print("\n6. Initializing SAC agent...")
print("\nSAC Hyperparameters (FX regime-gated config):")
print("  buffer_size:       1,000,000 (large for sparse rewards)")
print("  learning_starts:   10,000 (warm-up period)")
print("  batch_size:        256 (larger for stability)")
print("  tau:               0.005 (slow target updates)")
print("  gamma:             0.995 (long-horizon)")
print("  train_freq:        1 (update every step)")
print("  gradient_steps:    1 (balanced)")
print("  ent_coef:          'auto' (WAIT/TRADE balance)")
print("  learning_rate:     3e-4")
print("")

model = SAC(
    policy='MlpPolicy',
    env=train_env,
    learning_rate=3e-4,
    buffer_size=1_000_000,  # Large for sparse rewards
    learning_starts=10_000,  # Warm-up
    batch_size=256,          # Stability
    tau=0.005,               # Slow target updates
    gamma=0.995,             # Long-horizon
    train_freq=1,            # Update every step
    gradient_steps=1,        # Balanced
    ent_coef='auto',         # Auto-tune entropy (WAIT/TRADE balance)
    target_update_interval=1,
    use_sde=False,
    verbose=1,
    tensorboard_log="./tensorboard_log_sac/"
)
print("✓ SAC initialized")

# Seed replay buffer with bootstrap experience
if bootstrap_transitions is not None:
    print("\n7. Seeding replay buffer with bootstrap experience...")
    print(f"   Adding {len(bootstrap_transitions):,} transitions...")
    
    # SAC replay buffer API: add(obs, next_obs, action, reward, done, infos)
    for i, trans in enumerate(bootstrap_transitions):
        model.replay_buffer.add(
            obs=trans['obs'],
            next_obs=trans['next_obs'],
            action=np.array([trans['action']]),  # SAC expects array
            reward=np.array([trans['reward']]),
            done=np.array([trans['done']]),
            infos=[trans['info']]
        )
        
        if (i + 1) % 1000 == 0:
            print(f"   Added {i+1:,}/{len(bootstrap_transitions):,} transitions...")
    
    print(f"✓ Replay buffer seeded successfully")
    print(f"  Buffer size: {model.replay_buffer.size():,}")
else:
    print("\n7. No bootstrap - starting fresh")

# Callbacks
checkpoint_callback = CheckpointCallback(
    save_freq=50_000,
    save_path='./checkpoints_sac/',
    name_prefix='sac_v2'
)

eval_callback = EvalCallback(
    eval_env,
    best_model_save_path='./models/',
    log_path='./results_sac/',
    eval_freq=10_000,
    n_eval_episodes=5,
    deterministic=True,
    render=False
)

# Training
print("\n8. Starting SAC training (400K steps)...")
print("="*80)
print("\nResearch framework Success Criteria:")
print("\n  Early Phase (50-100K):")
print("    - WAIT% starts high (~90-95%)")
print("    - Occasional trades appear")
print("    - Entropy stabilizes")
print("")
print("  Mid Phase (100-250K):")
print("    - WAIT% drops gradually toward 70-80%")
print("    - Trades cluster in TREND/VOLATILE")
print("    - ep_rew_max occasionally positive")
print("")
print("  Late Phase (250-400K):")
print("    - WAIT% stabilizes 65-80%")
print("    - Consistent positive rewards")
print("    - DD penalty respected")
print("")
print("  ✅ SUCCESS:")
print("    1. WAIT%: 65-80%")
print("    2. Trades/episode: >0")
print("    3. ep_rew_max: persistently >0")
print("    4. DD: <15%")
print("")
print("  ❌ RED FLAGS:")
print("    - WAIT <40% (overtrading)")
print("    - DD >20% (risk failure)")
print("    - Entropy collapse (mode collapse)")
print("="*80)

try:
    model.learn(
        total_timesteps=400_000,
        callback=[checkpoint_callback, eval_callback],
        progress_bar=True
    )
    
    print("\n" + "="*80)
    print("✓ TRAINING COMPLETE")
    print("="*80)
    
    # Save final model
    model.save("./models/sac_v2_final")
    print(f"✓ Model saved: ./models/sac_v2_final.zip")
    
except KeyboardInterrupt:
    print("\n⚠ Training interrupted by user")
    model.save("./models/sac_v2_interrupted")
    print(f"✓ Model saved: ./models/sac_v2_interrupted.zip")

print("\n" + "="*80)
print("NEXT: Validate SAC Performance")
print("="*80)
print("\nRun: python test_agent_sac.py")
print("\nReport Research 4 metrics:")
print("  1. WAIT %")
print("  2. Trades per episode")
print("  3. ep_rew_max")
print("  4. Worst drawdown")
print("")
print("If SAC succeeds → WFO preparation")
print("If SAC fails → Revisit EUR/USD viability")
print("="*80)

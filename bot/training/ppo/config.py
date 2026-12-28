"""Every setting PPO training uses. Most can also be changed with a flag (train.py ppo --help).

Constants only at module level. Anything that does work (loading files, building models) lives in
functions, so importing these files - including Windows' multiprocessing re-imports - has no side effects.
"""

GAMMA = 0.995  # discount factor
LAMBDA = 0.95  # GAE parameter
EPSILON = 0.2  # PPO clip range
GAMES = 300   # games to collect per training run

# ---- PPO update hyperparameters ----
LEARNING_RATE = 3e-4   # changed to Karpathy recommended learning rate 
EPOCHS = 4             # passes over the same batch of games
MINIBATCH_SIZE = 512   # turns per gradient step
C_V = 0.5              # value-loss weight
C_ENTR = 0.01          # entropy-bonus weight
MAX_GRAD_NORM = 0.5

# ---- training loop ----
NUM_UPDATES = 300      # collect GAMES games -> 1 PPO update, this many times
MAX_CONCURRENT = 4     # battles in flight at once (set to 1 if Showdown misbehaves)
SNAPSHOT_EVERY = 5     # copy the learner into the self-play opponent every N updates
SAVE_EVERY = 10        # keep a numbered checkpoint every N updates (latest.pt is written every update)
OPPONENT_WEIGHTS = {   # opponent name -> chance a game is played against it
    "Random": 0.05,
    "Weakest": 0.05,
    "Snapshot": 0.4,   # frozen copy of the learner (self-play)
    "SuperEffective": 0.3,
    "SetUp": 0.2,
}

# NOTE: per-battle state (battle_history, policy_decisions) does NOT go here.
# It belongs on each Player instance, so the learner and its frozen copies
# never share/mix their data. See Eevee.__init__ in bot/inference/bots/eevee.py.


if __name__ == "__main__":
    for name, value in sorted(globals().copy().items()):
        if name.isupper():
            print(f"{name:18} {value}")
    print("opponent chances add up to", round(sum(OPPONENT_WEIGHTS.values()), 6))

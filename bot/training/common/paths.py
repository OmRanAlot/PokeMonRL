"""Every file location the bots and trainers share, worked out from this file's own location.

Nothing here depends on the folder you run from.
"""
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]

DATA_DIR = REPO_ROOT / "data"
VOCAB_PATH = DATA_DIR / "DefaultObservationSpace-v1.json"
BC_DATA_DIR = DATA_DIR / "data" / "processed_data"  # behavior cloning shards
BATTLE_EVAL_DIR = DATA_DIR / "battlesEval"  # CSVs written by bot/main.py

MODELS_DIR = REPO_ROOT / "bot" / "models"
PPO_RUNS_DIR = MODELS_DIR / "ppo_runs"  # one sub-folder per run: checkpoints + logs
BC_RUNS_DIR = MODELS_DIR / "bc_runs"
# The trained policy Eevee plays with, and that PPO starts from.
BC_CHECKPOINT_PATH = REPO_ROOT / "bot" / "training" / "behavior_cloning" / "best_bc_policy.pt"


if __name__ == "__main__":
    for name, path in sorted(globals().copy().items()):
        if name.isupper():
            print(f"{'ok     ' if path.exists() else 'missing'} {name:20} {path}")

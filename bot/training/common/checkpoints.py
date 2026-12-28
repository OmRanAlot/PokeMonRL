"""Load trained actor-critics from PPO run folders."""
import sys
from pathlib import Path

import torch

if not __package__:  # running this file directly
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from bot.data.encoder import BCPolicy
from bot.training.common.actor_critic import ActorCritic
from bot.training.common.paths import BC_CHECKPOINT_PATH, PPO_RUNS_DIR


def newest_checkpoint(runs_dir: Path = PPO_RUNS_DIR) -> Path:
    """The latest.pt of the most recently trained PPO run."""
    checkpoints = sorted(Path(runs_dir).glob("*/latest.pt"), key=lambda path: path.stat().st_mtime)
    if not checkpoints:
        raise FileNotFoundError(
            f"no latest.pt in {runs_dir}. Train Espeon first: python bot/training/train.py ppo")
    return checkpoints[-1]


def load_actor_critic(path: Path | None = None) -> ActorCritic:
    """An actor-critic from a latest.pt / update_XXXX.pt file (default: the newest run)."""
    checkpoint = torch.load(path or newest_checkpoint(), map_location="cpu", weights_only=True)
    model = ActorCritic(BCPolicy.from_checkpoint(BC_CHECKPOINT_PATH))
    model.load_state_dict(checkpoint["model"])
    return model.eval()


if __name__ == "__main__":
    newest = newest_checkpoint()
    model = load_actor_critic(newest)
    print(f"loaded {newest} ({sum(p.numel() for p in model.parameters()):,} weights)")

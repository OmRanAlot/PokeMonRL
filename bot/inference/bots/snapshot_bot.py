"""A frozen copy of an ActorCritic. Samples its moves like Espeon but records nothing.

PPO trains against it (self-play), and it is how you play a trained Espeon checkpoint.
"""
import copy
import sys
import typing
from pathlib import Path

import torch
from poke_env.battle import AbstractBattle

if not __package__:  # running this file directly
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from bot.training.common.actor_critic import ActorCritic
from bot.training.common.features import Features
from bot.training.common.template_bot import TemplateBot


class SnapshotBot(TemplateBot):
    """Frozen copy of the learner used as the self-play opponent. Samples like Espeon but records nothing."""

    def __init__(self, actor_critic: ActorCritic, *args: typing.Any, **kwargs: typing.Any) -> None:
        super().__init__(*args, **kwargs)
        self.ac = copy.deepcopy(actor_critic).eval()  # own copy: training the learner must not move this one
        self.ac.requires_grad_(False)

    def refresh(self, actor_critic: ActorCritic) -> None:
        """Copy the learner's current weights into the snapshot."""
        self.ac.load_state_dict(actor_critic.state_dict())

    def select_action(self, battle: AbstractBattle, features: Features, action_mask: torch.Tensor) -> int:
        action, _, _ = self.ac.act(**features, action_mask=action_mask)
        return int(action.item())


if __name__ == "__main__":
    from bot.data.encoder import BCPolicy
    from bot.inference.example_battle import example_battle
    from bot.training.common.paths import BC_CHECKPOINT_PATH

    model = ActorCritic(BCPolicy.from_checkpoint(BC_CHECKPOINT_PATH)).eval()
    bot = SnapshotBot(model, battle_format="gen9randombattle", start_listening=False)  # no server needed
    print("SnapshotBot picks:", bot.choose_move(example_battle()))

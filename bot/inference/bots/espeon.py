"""The PPO learner. Samples its moves from an ActorCritic and records every turn for training.

It samples instead of taking the best move, since always taking the best one would just repeat
how Eevee chooses and never explore. Finished games wait in completed_turns until the trainer
uses them.
"""
import sys
import typing
from pathlib import Path

import torch
from poke_env.battle import AbstractBattle

if not __package__:  # running this file directly
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from bot.training.common.actor_critic import ActorCritic
from bot.training.common.features import Features, Game
from bot.training.common.template_bot import TemplateBot


class Espeon(TemplateBot):
    def __init__(self, actor_critic: ActorCritic, *args: typing.Any, **kwargs: typing.Any) -> None:
        super().__init__(*args, **kwargs)

        self.ac = actor_critic # built in main or wherever it is called

        self.in_progress_turns: dict[str, Game] = {}  # battle_tag -> turns of a game still being played
        self.completed_turns: list[Game] = []  # finished games, one list of turns each; emptied after every update

    def select_action(self, battle: AbstractBattle, features: Features, action_mask: torch.Tensor) -> int:
        action, log_prob, value = self.ac.act(**features, action_mask=action_mask)  
        self.in_progress_turns.setdefault(battle.battle_tag, []).append({ 
            "state": features,
            "action": int(action.item()), # convert tensor to int
            "value": value.item(),
            "log_prob": log_prob.item(),
            "action_mask": action_mask,
            "reward": 0.0,  # will be updated in _battle_finished_callback
        })
        return int(action.item())
        
    def _battle_finished_callback(self, battle: AbstractBattle) -> None:
        if battle.won:
            reward = 1.0
        elif battle.lost:
            reward = -1.0
        else:
            reward = 0.0


        turns = self.in_progress_turns.pop(battle.battle_tag, [])
        if turns:
            turns[-1]["reward"] = reward  # update the last turn's reward
            self.completed_turns.append(turns)  # move the completed turns to the completed list
        else:
            print(f"Warning: No turns recorded for battle {battle.battle_tag} in _battle_finished_callback.")


if __name__ == "__main__":
    from bot.data.encoder import BCPolicy
    from bot.inference.example_battle import example_battle
    from bot.training.common.paths import BC_CHECKPOINT_PATH

    model = ActorCritic(BCPolicy.from_checkpoint(BC_CHECKPOINT_PATH)).eval()
    bot = Espeon(model, battle_format="gen9randombattle", start_listening=False)  # no server needed
    battle = example_battle()
    print("Espeon picks:", bot.choose_move(battle))
    print("turns recorded:", len(bot.in_progress_turns[battle.battle_tag]))

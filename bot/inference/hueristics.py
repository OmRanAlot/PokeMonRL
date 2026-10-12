import json
import logging
import sys
from pathlib import Path
from typing import Any

import torch
from poke_env.player import Player, RandomPlayer

# Support both package imports and running this file directly.
if __package__:
    from bot.data.encoder import (
        SharedEmbedding, PokemonEncoder, FieldEncoder, BattleStateEncoder, BCPolicy,
    )
else:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from data.encoder import (
        SharedEmbedding, PokemonEncoder, FieldEncoder, BattleStateEncoder, BCPolicy,
    )

PATH = Path(__file__).resolve().parents[1] / "training" / "best_bc_policy.pt"

logging.basicConfig(level=logging.WARNING)

class RandomPlayerYo(RandomPlayer):
    def choose_move(self, battle):
        # dump_battle_state(battle)
        return self.choose_random_move(battle)


class SuperEffective(Player):
    #chooses super-effective move
    #else chooses the move with the highest base power
    def choose_move(self, battle):
        opponent = battle.opponent_active_pokemon
        best_move = -1
        score =0
        for move in battle.available_moves:
            effectiveness = opponent.damage_multiplier(move)
            if move.base_power * effectiveness > score:
                score = move.base_power*effectiveness
                best_move = move.id


        if best_move == -1:
            return self.choose_random_move(battle)
        return self.choose_move(best_move)
            



if __name__ == "__main__":
    print("working")

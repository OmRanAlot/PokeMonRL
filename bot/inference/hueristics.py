import json
import logging
import random
import sys
from pathlib import Path
from typing import Any

import torch
from poke_env.player import Player, RandomPlayer, SimpleHeuristicsPlayer, MaxBasePowerPlayer
from poke_env.battle.move_category import MoveCategory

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

class MaxBasePowerPlayerYo(MaxBasePowerPlayer):
    #chooses the first attacking move available
    def choose_move(self, battle):
        return self.choose_best_move(battle)

class SimpleHeuristicsPlayerYo(SimpleHeuristicsPlayer):
    def choose_move(self, battle):
        return self.choose_move(battle)

class SuperEffective(Player):
    #chooses super-effective move
    #else chooses a random move
    def choose_move(self, battle):
        if not battle.available_moves: # check if there are no moves available
            return self.choose_random_move(battle)

        opponent = battle.opponent_active_pokemon
        best_move = None
        score =0
        for move in battle.available_moves:
            if move.category == MoveCategory.STATUS: # skip status moves
                continue

            effectiveness = opponent.damage_multiplier(move) if opponent else 1.0 # 2x or 4x or 0.5x ...
            move_score = move.base_power * effectiveness
            if move_score > score:
                score = move_score
                best_move = move


        if not best_move: # fallback to random move
            return self.choose_random_move(battle)       
        
        # print(f"best move: {best_move.id}, score: {score}")
        return self.create_order(best_move)

class WeakestPlayer(Player):
    #chooses the move that will do the least damage to the opponent
    def choose_move(self, battle):
        if not battle.available_moves: # check if there are no moves available
            return self.choose_random_move(battle)

        opponent = battle.opponent_active_pokemon
        best_move = None
        score = 300
        for move in battle.available_moves:
            effectiveness = opponent.damage_multiplier(move) if opponent else 1.0
            move_score = move.base_power * effectiveness
            if move_score < score and move.category != MoveCategory.STATUS: # skip status moves
                score = move_score
                best_move = move

        if not best_move: # fallback to random move
            return self.choose_random_move(battle)
        
        return self.create_order(best_move)

class SetUp(Player):
    # chooses a setup move(is available) first then an attacking move
    def choose_move(self, battle):
        setup_moves = []
        attacking_moves = []
        for move in battle.available_moves:
            if not move: # check if the move is None
                continue
            if move.category == MoveCategory.STATUS:  # setup move
                setup_moves.append(move)
            else:
                attacking_moves.append(move)
        if battle.turn %2 == 0 and setup_moves: # set up move
            return self.create_order(random.choice(setup_moves))
        elif attacking_moves: # attacking move
            return self.create_order(random.choice(attacking_moves))
        elif battle.available_moves: # fallback to random move
            return self.create_order(random.choice(battle.available_moves))

        return self.choose_default_move()



if __name__ == "__main__":
    print("working")

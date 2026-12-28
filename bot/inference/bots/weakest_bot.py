"""Uses the attack that does the least damage (base power x type effectiveness).

The mirror image of SuperEffective. Without an attack it picks randomly.
"""
import sys
from pathlib import Path

from poke_env.battle.move_category import MoveCategory
from poke_env.player import Player

if not __package__:  # running this file directly
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))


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


if __name__ == "__main__":
    from bot.inference.example_battle import example_battle

    bot = WeakestPlayer(battle_format="gen9randombattle", start_listening=False)  # no server needed
    print("WeakestPlayer picks:", bot.choose_move(example_battle()))

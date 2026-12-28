"""Uses the attack with the highest base power x type effectiveness against the opponent.

Never switches or uses status moves by choice: without a useful attack it picks randomly.
"""
import sys
from pathlib import Path

from poke_env.battle.move_category import MoveCategory
from poke_env.player import Player

if not __package__:  # running this file directly
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))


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


if __name__ == "__main__":
    from bot.inference.example_battle import example_battle

    bot = SuperEffective(battle_format="gen9randombattle", start_listening=False)  # no server needed
    print("SuperEffective picks:", bot.choose_move(example_battle()))

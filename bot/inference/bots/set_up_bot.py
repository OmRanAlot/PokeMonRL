"""Uses a random status move on even turns and a random attack on odd turns.

It never switches unless the server's default choice does.
"""
import random
import sys
from pathlib import Path

from poke_env.battle.move_category import MoveCategory
from poke_env.player import Player

if not __package__:  # running this file directly
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))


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
    from bot.inference.example_battle import example_battle

    bot = SetUp(battle_format="gen9randombattle", start_listening=False)  # no server needed
    print("SetUp picks:", bot.choose_move(example_battle()))

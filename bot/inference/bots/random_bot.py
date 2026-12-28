"""Plays a random legal move or switch every turn."""
import sys
from pathlib import Path

from poke_env.player import RandomPlayer

if not __package__:  # running this file directly
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))


class RandomPlayerYo(RandomPlayer):
    def choose_move(self, battle):
        # dump_battle_state(battle)
        return self.choose_random_move(battle)


if __name__ == "__main__":
    from bot.inference.example_battle import example_battle

    bot = RandomPlayerYo(battle_format="gen9randombattle", start_listening=False)  # no server needed
    print("RandomPlayerYo picks:", bot.choose_move(example_battle()))

"""Uses the available move with the highest base power, ignoring types.

With no move available (a forced switch) it picks randomly.
"""
import sys
from pathlib import Path

from poke_env.player import MaxBasePowerPlayer

if not __package__:  # running this file directly
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))


class MaxBasePowerPlayerYo(MaxBasePowerPlayer):
    # poke-env's own bot already does everything, so use its choose_move
    def choose_move(self, battle):
        return super().choose_move(battle)


if __name__ == "__main__":
    from bot.inference.example_battle import example_battle

    bot = MaxBasePowerPlayerYo(battle_format="gen9randombattle", start_listening=False)  # no server needed
    print("MaxBasePowerPlayerYo picks:", bot.choose_move(example_battle()))

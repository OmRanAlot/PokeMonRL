"""poke-env's rule-based bot: weighs matchups, entry hazards, setup moves, switching and Tera.

All the rules are poke-env's own (SimpleHeuristicsPlayer).
"""
import sys
from pathlib import Path

from poke_env.player import SimpleHeuristicsPlayer

if not __package__:  # running this file directly
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))


class SimpleHeuristicsPlayerYo(SimpleHeuristicsPlayer):
    # poke-env's own bot already does everything, so use its choose_move
    def choose_move(self, battle):
        return super().choose_move(battle)


if __name__ == "__main__":
    from bot.inference.example_battle import example_battle

    bot = SimpleHeuristicsPlayerYo(battle_format="gen9randombattle", start_listening=False)  # no server needed
    print("SimpleHeuristicsPlayerYo picks:", bot.choose_move(example_battle()))

"""Tries every legal action in poke-engine and plays the one with the best average score.

It looks one turn ahead (expectimax) and doesn't use a neural network. The scoring functions
are in bot/training/expectimax/search.py; this file only decides when to use them.
"""
import logging
import sys
import time
from collections import Counter
from pathlib import Path

if not __package__:  # running this file directly
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from bot.training.common.features import TERA_OFFSET
from bot.training.common.template_bot import TemplateBot
from bot.training.expectimax.convert import (
    ConversionError, convert_state, opponent_yet_to_move, unsupported_features,
)
from bot.training.expectimax.opponent_model import guess_moves
from bot.training.expectimax.search import (
    my_actions, opponent_sets, print_search, revive_and_enter, score_action, score_next_turn,
    score_switch, simple_choice,
)

logger = logging.getLogger(__name__)

# Keys in SearchBot.decisions
SEARCHED = "searched a turn"
FORCED = "searched a forced switch"
NO_CHOICE = "had only one option"
FAILED = "couldn't load the position, used the strongest attack"


class SearchBot(TemplateBot):
    """Picks the action with the best average score. It doesn't use a neural network."""

    def __init__(self, *args, show: bool = False, search_tera: bool = True, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.show = show
        self.search_tera = search_tera
        self.decisions: Counter[str] = Counter()  # kind of decision -> how many times
        self.ignored: Counter[str] = Counter()    # things in play the engine doesn't know
        self.teras = 0
        self.search_seconds = 0.0

    def choose_move(self, battle):
        """Like TemplateBot's, but without building the features only a network needs."""
        orders = self.build_orders(battle)
        legal = [slot for slot, order in enumerate(orders) if order is not None]
        if not legal:  # Struggle or a recharge turn: there is only one thing to do
            self.decisions[NO_CHOICE] += 1
            return self.choose_random_move(battle)
        slot = self.select_slot(battle, legal)
        self.teras += slot >= TERA_OFFSET
        return orders[slot]

    def select_slot(self, battle, legal: list[int]) -> int:
        if not self.search_tera:
            legal = [slot for slot in legal if slot < TERA_OFFSET]
        if len(legal) == 1:
            self.decisions[NO_CHOICE] += 1
            return legal[0]
        start = time.perf_counter()
        try:
            scores = self.search(battle, legal)
        except ConversionError as error:
            logger.warning("turn %s of %s: %s", battle.turn, battle.battle_tag, error)
            self.decisions[FAILED] += 1
            return simple_choice(battle, legal)
        self.search_seconds += time.perf_counter() - start
        self.decisions[FORCED if battle.force_switch else SEARCHED] += 1
        return max(scores, key=scores.get)

    def search(self, battle, legal: list[int]) -> dict[int, float]:
        """Action slot -> average score."""
        self.ignored.update(unsupported_features(battle))
        state = convert_state(battle, opponent_sets(battle))
        actions = my_actions(battle, state, legal)
        num_revealed = len(battle.opponent_team)

        opponent: dict[str, float] = {}
        if battle.reviving:
            scores = {slot: score_next_turn(revive_and_enter(state, name), num_revealed)
                      for slot, name in actions.items()}
        elif battle.force_switch:
            they_still_move = opponent_yet_to_move(battle)
            scores = {slot: score_switch(state, name, num_revealed, they_still_move)
                      for slot, name in actions.items()}
        else:
            opponent = guess_moves(state, num_revealed)
            scores = {slot: score_action(state, name, opponent) for slot, name in actions.items()}
        if self.show:
            print_search(state, {actions[slot]: score for slot, score in scores.items()},
                         opponent, f"turn {battle.turn}")
        return scores

    def print_summary(self) -> None:
        """How often it used Tera, how long searches took, and what kinds of decisions it made."""
        games, total = self.n_finished_battles, sum(self.decisions.values())
        searched = self.decisions[SEARCHED] + self.decisions[FORCED]
        print(f"used Tera in {self.teras}/{games} games, "
              f"{1000 * self.search_seconds / max(searched, 1):.0f} ms per search")
        print(f"{total} decisions:")
        for kind, count in self.decisions.most_common():
            print(f"  {count:5}  {kind}")
        if self.ignored:
            print("in play but ignored, because the engine doesn't know them:")
            for name, count in self.ignored.most_common():
                print(f"  {count:5}  {name}")


if __name__ == "__main__":
    from bot.inference.example_battle import example_battle

    bot = SearchBot(show=True, battle_format="gen9randombattle", start_listening=False)  # no server needed
    print("SearchBot picks:", bot.choose_move(example_battle()))
    bot.print_summary()

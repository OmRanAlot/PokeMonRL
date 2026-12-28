import logging
import sys
import unittest
from pathlib import Path
from collections import Counter
from unittest.mock import patch

import poke_engine as pe
from poke_env.battle import Battle, Pokemon

if not __package__:  # running this file directly
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bot.inference.bots.search_bot import FAILED, FORCED, SearchBot
from bot.training.expectimax.convert import ConversionError, convert_state
from bot.training.expectimax.evaluator import evaluate
from bot.training.expectimax.opponent_model import TERA_CHANCE, guess_moves
from bot.training.expectimax.search import (
    copy_with, expected_score, my_actions, opponent_sets, score_action, score_result,
)


def make_mon(name, types, moves, speed=100, hp=300, tera="normal") -> pe.Pokemon:
    return pe.Pokemon(id=name, types=types, base_types=types, hp=hp, maxhp=300, speed=speed,
                      tera_type=tera,
                      attack=200, defense=200, special_attack=200, special_defense=200,
                      moves=[pe.Move(id=move) for move in moves])


def make_state(my_speed=150) -> pe.State:
    fainted = [pe.Pokemon.create_fainted() for _ in range(4)]
    mine = [make_mon("garchomp", ("dragon", "ground"), ["earthquake", "stoneedge", "uturn"], my_speed),
            make_mon("pikachu", ("electric", "typeless"), ["thunderbolt"])]
    theirs = [make_mon("charizard", ("fire", "flying"), ["airslash", "uturn"]),
              make_mon("gyarados", ("water", "flying"), ["waterfall"])]
    return pe.State(side_one=pe.Side(pokemon=mine + fainted),
                    side_two=pe.Side(pokemon=theirs + fainted))


class ScoreTests(unittest.TestCase):
    def test_score_is_weighted_by_the_opponents_chances(self):
        state = make_state()
        stay, switch = (expected_score(state, "stoneedge", a) for a in ("airslash", "gyarados"))
        self.assertAlmostEqual(
            score_action(state, "stoneedge", {"airslash": 0.75, "gyarados": 0.25}),
            0.75 * stay + 0.25 * switch)

    def test_super_effective_move_beats_an_immune_one(self):
        state, opponent = make_state(), {"airslash": 1.0}
        self.assertGreater(score_action(state, "stoneedge", opponent),
                           score_action(state, "earthquake", opponent))

    def test_fast_uturn_still_takes_the_opponents_attack(self):
        state = make_state(my_speed=150)
        outcome = pe.generate_instructions(state, "uturn", "airslash")[0]
        interrupted = state.apply_instructions(outcome)
        self.assertLess(score_result(interrupted), evaluate(interrupted))

    def test_opponents_fast_uturn_still_takes_our_attack(self):
        state = make_state(my_speed=50)
        outcome = pe.generate_instructions(state, "stoneedge", "uturn")[0]
        interrupted = state.apply_instructions(outcome)
        self.assertGreater(score_result(interrupted), evaluate(interrupted))

    def test_tera_is_saved_when_it_gains_little_but_used_when_it_saves_us(self):
        def best(my_hp, tera_type):
            garchomp = make_mon("garchomp", ("dragon", "ground"), ["stoneedge"], 50, my_hp, tera_type)
            charizard = make_mon("charizard", ("fire", "flying"), ["icebeam"])  # 4x on Garchomp
            snorlax = make_mon("snorlax", ("normal", "typeless"), ["tackle"])
            fainted = [pe.Pokemon.create_fainted() for _ in range(4)]
            state = pe.State(side_one=pe.Side(pokemon=[garchomp, snorlax] + fainted),
                             side_two=pe.Side(pokemon=[charizard, snorlax] + fainted))
            return max(("stoneedge", "stoneedge-tera"),
                       key=lambda action: score_action(state, action, {"icebeam": 1.0}))
        self.assertEqual(best(300, "dragon"), "stoneedge")
        self.assertEqual(best(150, "steel"), "stoneedge-tera")  # lives through a sure KO


class OpponentTests(unittest.TestCase):
    def test_attacks_may_come_with_tera_until_it_is_used(self):
        state = make_state()
        guesses = guess_moves(state, 2)
        self.assertAlmostEqual(sum(guesses.values()), 1)
        attack = guesses["airslash"] + guesses["airslash-tera"]
        self.assertAlmostEqual(guesses["airslash-tera"], attack * TERA_CHANCE)

        side = state.side_two
        used = [copy_with(side.pokemon[0], terastallized=True), *side.pokemon[1:]]
        after = copy_with(state, side_two=copy_with(side, pokemon=used))
        self.assertFalse([name for name in guess_moves(after, 2) if name.endswith("-tera")])

    def test_effects_limit_what_they_can_do(self):
        state = make_state()
        def names(effect):
            side = copy_with(state.side_two, volatile_statuses={effect})
            return set(guess_moves(copy_with(state, side_two=side), 2, can_tera=False))
        self.assertEqual(names("mustrecharge"), {"none"})
        self.assertEqual(names("partiallytrapped"), {"airslash", "uturn"})  # no switching
        self.assertEqual(names("confusion"), {"airslash", "uturn", "gyarados"})


class BattleTests(unittest.TestCase):
    def setUp(self):
        self.battle = Battle("battle-1", "tester", logging.getLogger("test"), gen=9)
        self.battle._player_role = "p1"
        self.battle._team = {f"p1: {name}": self.make_own(name, moves) for name, moves in (
            ("garchomp", ("swordsdance", "earthquake")), ("pikachu", ("thunderbolt",)),
            ("gyarados", ("waterfall",)))}
        active, *bench = self.battle._team.values()
        active._active = True
        self.battle._available_moves = [active.moves["earthquake"]]
        self.battle._available_switches = bench

        theirs = Pokemon(gen=9, species="tyranitar")
        theirs._active, theirs._level = True, 80
        theirs._current_hp, theirs._max_hp = 100, 100
        self.battle._opponent_team = {"p2: Tyranitar": theirs}

    @staticmethod
    def make_own(name, moves) -> Pokemon:
        mon = Pokemon(gen=9, species=name)
        mon._level, mon._current_hp, mon._max_hp = 80, 250, 250
        mon._stats = {"hp": 250, "atk": 200, "def": 200, "spa": 200, "spd": 200, "spe": 200}
        mon._ability, mon._item = mon.possible_abilities[0], None
        for move in moves:
            mon._add_move(move)
        return mon

    def test_actions_use_template_bot_slots_and_skip_illegal_ones(self):
        legal = [0, 4, 5, 9]  # Earthquake, both switches, Tera Earthquake (not slot 1 or 10)
        state = convert_state(self.battle, opponent_sets(self.battle))
        self.assertEqual(my_actions(self.battle, state, legal),
                         {0: "earthquake", 4: "gyarados", 5: "pikachu", 9: "earthquake-tera"})

    def make_bot(self) -> SearchBot:
        bot = SearchBot.__new__(SearchBot)  # skip __init__, which would connect to a server
        bot.show, bot.search_tera, bot.teras, bot.search_seconds = False, True, 0, 0.0
        bot.decisions, bot.ignored = Counter(), Counter()
        return bot

    def face_hippowdon(self) -> None:
        theirs = Pokemon(gen=9, species="hippowdon")
        theirs._active, theirs._level = True, 80
        theirs._current_hp, theirs._max_hp = 100, 100
        self.battle._opponent_team = {"p2: Hippowdon": theirs}

    def test_forced_switch_is_searched_and_picks_the_better_matchup(self):
        self.face_hippowdon()
        self.battle.active_pokemon._current_hp = 0
        self.battle._force_switch, self.battle._available_moves = True, []
        bot = self.make_bot()
        # Gyarados (slot 4) is immune to Earthquake; Pikachu (slot 5) is weak and can't hurt it
        self.assertEqual(bot.select_slot(self.battle, [4, 5]), 4)
        self.assertEqual(bot.decisions, {FORCED: 1})

    def test_double_faint_is_searched(self):
        self.battle.active_pokemon._current_hp = 0
        self.battle.opponent_active_pokemon._current_hp = 0
        self.battle._force_switch, self.battle._available_moves = True, []
        bot = self.make_bot()
        self.assertIn(bot.select_slot(self.battle, [4, 5]), (4, 5))
        self.assertEqual(bot.decisions, {FORCED: 1})

    def test_revival_blessing_is_searched(self):
        self.face_hippowdon()
        for mon in self.battle.available_switches:
            mon._current_hp = 0
        self.battle._force_switch, self.battle._reviving = True, True
        bot = self.make_bot()
        self.assertEqual(bot.select_slot(self.battle, [4, 5]), 4)
        self.assertEqual(bot.decisions, {FORCED: 1})

    def test_positions_that_cannot_be_loaded_use_the_strongest_attack(self):
        bot = self.make_bot()
        with patch("bot.inference.bots.search_bot.convert_state", side_effect=ConversionError("x")), \
                self.assertLogs("bot.inference.bots.search_bot", "WARNING"):
            self.assertEqual(bot.select_slot(self.battle, [0, 4, 5]), 0)
        self.assertEqual(bot.decisions, {FAILED: 1})

    def test_six_sets_and_random_ones_stay_fixed(self):
        before = opponent_sets(self.battle)
        self.assertEqual((len(before), next(iter(before))), (6, "tyranitar"))
        self.assertEqual(before, opponent_sets(self.battle))

        revealed = list(before)[3]
        self.battle._opponent_team["p2: Other"] = Pokemon(gen=9, species=revealed)
        self.assertEqual(set(before), set(opponent_sets(self.battle)))


if __name__ == "__main__":
    unittest.main()

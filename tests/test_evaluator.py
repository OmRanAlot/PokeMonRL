"""Checks evaluator.py against Poke-Engine's own (Rust) evaluator.

Python can't call the Rust evaluator, but when a battle is over the engine's search returns
100 * (depth - 1) * winner + evaluation, so finished battles reveal it.
"""
import random
import sys
import unittest
from pathlib import Path

import poke_engine as pe

if not __package__:  # running this file directly
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bot.training.expectimax.evaluator import GAME_OVER, evaluate

ABILITIES = ["none", "guts", "marvelscale", "quickfeet", "toxicboost", "magicguard",
             "poisonheal", "levitate", "blaze"]
ITEMS = ["none", "heavydutyboots", "ironball", "airballoon", "leftovers"]
STATUSES = ["none", "burn", "sleep", "freeze", "paralyze", "poison", "toxic"]
TYPES = ["normal", "flying", "fire", "steel"]
MOVES = ["earthquake", "flamethrower", "swordsdance", "tackle", "terablast", "none"]
BOOST_NAMES = ["attack_boost", "defense_boost", "special_attack_boost",
               "special_defense_boost", "speed_boost"]
CONDITIONS = {"stealth_rock": 1, "spikes": 3, "toxic_spikes": 2, "sticky_web": 1, "reflect": 8,
              "light_screen": 8, "aurora_veil": 8, "safeguard": 5, "tailwind": 4,
              "healing_wish": 1}

DEPTH_WRAP = 256 * 100


def random_mon(rng: random.Random, tera: bool) -> pe.Pokemon:
    types = tuple(rng.sample(TYPES, 2))
    return pe.Pokemon(
        id="snorlax", types=types, base_types=types, maxhp=300,
        hp=rng.choice([0, 1, 20, 150, 300]), ability=rng.choice(ABILITIES),
        item=rng.choice(ITEMS), status=rng.choice(STATUSES), attack=rng.randint(100, 300),
        special_attack=rng.randint(100, 300), terastallized=tera,
        tera_type=rng.choice(TYPES + ["stellar"]),
        moves=[pe.Move(id=name) for name in rng.sample(MOVES, 4)])


def random_side(rng: random.Random) -> pe.Side:
    tera_slot = rng.randrange(12)
    return pe.Side(
        pokemon=[random_mon(rng, i == tera_slot) for i in range(6)],
        active_index=str(rng.randrange(6)),
        volatile_statuses={v for v in ("leechseed", "substitute", "confusion")
                           if rng.random() < 0.4},
        side_conditions=pe.SideConditions(
            **{name: rng.randint(0, most) for name, most in CONDITIONS.items()}),
        **{name: rng.randint(-6, 6) for name in BOOST_NAMES})


def rust_evaluation(state: pe.State, winner: int) -> float:
    result = pe.iterative_deepening_expectiminimax(state, 1)
    score = result.matrix[0] - 100 * (result.depth_searched - 1) * winner
    # The engine counts depth in 8 bits, so it can wrap around and shift the score by 256 * 100.
    # Real scores are far smaller than half of that, so the shift can be removed safely.
    return (score + DEPTH_WRAP / 2) % DEPTH_WRAP - DEPTH_WRAP / 2


class EvaluatorTest(unittest.TestCase):
    def test_matches_rust_evaluator(self):
        rng = random.Random(0)
        loser = pe.Side(pokemon=[pe.Pokemon.create_fainted() for _ in range(6)])
        checked = 0
        for i in range(400):
            side = random_side(rng)
            if all(mon.hp == 0 for mon in side.pokemon):
                continue
            for winner, state in ((1, pe.State(side_one=side, side_two=loser)),
                                  (-1, pe.State(side_one=loser, side_two=side))):
                with self.subTest(case=i, winner=winner):
                    ours = evaluate(state) - GAME_OVER * winner
                    # Rust uses 32-bit floats, and depth adds up to 12,800
                    self.assertAlmostEqual(ours, rust_evaluation(state, winner), delta=0.05)
                    checked += 1
        self.assertGreater(checked, 700)

    def test_same_score_after_engine_uppercases_names(self):
        def side():
            mon = pe.Pokemon(id="snorlax", hp=300, maxhp=300, status="paralyze",
                             item="heavydutyboots", ability="magicguard",
                             moves=[pe.Move(id="splash")])
            return pe.Side(pokemon=[mon] + [pe.Pokemon.create_fainted() for _ in range(5)],
                           volatile_statuses={"substitute"}, substitute_health=50)
        state = pe.State(side_one=side(), side_two=pe.Side(
            pokemon=[pe.Pokemon(id="snorlax", hp=300, maxhp=300, moves=[pe.Move(id="splash")])]
            + [pe.Pokemon.create_fainted() for _ in range(5)]))
        after = state.apply_instructions(pe.generate_instructions(state, "splash", "splash")[0])
        self.assertTrue(after.side_one.pokemon[0].item.isupper())
        self.assertEqual(evaluate(state), evaluate(after))

    def test_swapping_sides_flips_the_score(self):
        rng = random.Random(1)
        for _ in range(50):
            a, b = random_side(rng), random_side(rng)
            self.assertAlmostEqual(evaluate(pe.State(side_one=a, side_two=b)),
                                   -evaluate(pe.State(side_one=b, side_two=a)))


if __name__ == "__main__":
    unittest.main()

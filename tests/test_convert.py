import logging
import sys
import unittest
from pathlib import Path

import poke_engine as pe
from poke_env.battle import Battle, Effect, Field, Pokemon, SideCondition, Status, Weather

if not __package__:  # running this file directly
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bot.training.expectimax.convert import (
    ConversionError, PokemonSet, compute_stats, convert_state, opponent_yet_to_move,
    unsupported_features,
)
from bot.training.expectimax.effects import CONVERTED_EFFECTS

OWN_STATS = {"atk": 200, "def": 150, "spa": 140, "spd": 145, "spe": 180}
FILLERS = ("pikachu", "snorlax", "gengar", "lapras", "scizor")


def make_set(**overrides) -> PokemonSet:
    fields = {"level": 80, "moves": ("tackle", "protect"), "ability": "pressure",
              "item": "leftovers", "tera_type": "steel"}
    return PokemonSet(**(fields | overrides))


class ConvertStateTests(unittest.TestCase):
    def setUp(self):
        self.battle = Battle("test", "tester", logging.getLogger("test"), gen=9)
        self.battle._player_role = "p1"

        self.mine = Pokemon(gen=9, species="garchomp")
        self.mine._active, self.mine._level = True, 74
        self.mine._current_hp, self.mine._max_hp = 180, 261
        self.mine._stats = {"hp": 261, **OWN_STATS}
        self.mine._ability, self.mine._item = "roughskin", "leftovers"
        self.mine._last_request = {"teraType": "Steel"}
        for move in ("swordsdance", "earthquake"):
            self.mine._add_move(move)
        self.battle._team = {"p1: Garchomp": self.mine}
        self.battle._available_moves = [self.mine.moves["earthquake"]]

        self.theirs = Pokemon(gen=9, species="tyranitar")
        self.theirs._active, self.theirs._level = True, 80
        self.theirs._current_hp, self.theirs._max_hp = 50, 100
        self.battle._opponent_team = {"p2: Tyranitar": self.theirs}
        self.sets = {
            "tyranitar": make_set(moves=("crunch", "stoneedge", "icebeam", "earthquake"),
                                  ability="sandstream"),
            **{species: make_set() for species in FILLERS},
        }

    def convert(self) -> pe.State:
        return convert_state(self.battle, self.sets)

    def their_active(self) -> pe.Pokemon:
        return self.convert().side_two.pokemon[0]

    def test_own_pokemon_is_copied_exactly(self):
        mon = self.convert().side_one.pokemon[0]
        self.assertEqual((mon.id, mon.level, mon.hp, mon.maxhp), ("garchomp", 74, 180, 261))
        self.assertEqual((mon.attack, mon.defense, mon.special_attack, mon.special_defense,
                          mon.speed), tuple(OWN_STATS.values()))
        self.assertEqual(mon.types, ("dragon", "ground"))
        self.assertEqual((mon.ability, mon.item), ("roughskin", "leftovers"))

    def test_own_tera_type_is_read_before_it_is_used(self):
        self.assertEqual(self.convert().side_one.pokemon[0].tera_type, "steel")

    def test_own_moves_are_sorted_and_unavailable_ones_disabled(self):
        moves = self.convert().side_one.pokemon[0].moves
        self.assertEqual([(m.id, m.disabled) for m in moves[:2]],
                         [("earthquake", False), ("swordsdance", True)])

    def test_opponent_hp_percentage_becomes_real_hp(self):
        mon = self.their_active()
        self.assertEqual(mon.maxhp, compute_stats(
            self.theirs.base_stats, 80, (85,) * 6, (31,) * 6)["hp"])
        self.assertEqual(mon.hp, round(mon.maxhp * 0.5))

    def test_known_stat_formula_value(self):
        # Level 100 Garchomp with 0 EVs, 31 IVs, neutral nature.
        stats = compute_stats({"hp": 108, "atk": 130, "def": 95, "spa": 80, "spd": 85, "spe": 102},
                              100, (0,) * 6, (31,) * 6)
        self.assertEqual(stats, {"hp": 357, "atk": 296, "def": 226, "spa": 196,
                                 "spd": 206, "spe": 240})

    def test_revealed_moves_come_before_guessed_ones(self):
        self.theirs._add_move("dragondance")
        self.assertEqual([m.id for m in self.their_active().moves],
                         ["dragondance", "crunch", "stoneedge", "icebeam"])

    def test_unknown_item_is_guessed_but_a_removed_item_is_not(self):
        self.assertEqual(self.their_active().item, "leftovers")
        self.theirs.item = None
        self.assertEqual(self.their_active().item, "none")

    def test_status_boosts_and_toxic_count(self):
        self.theirs._status = Status.TOX
        self.battle._replay_data = [["", "-status", "p2a: Tyranitar", "tox"],
                                    ["", "upkeep"], ["", "upkeep"]]
        self.theirs._boosts["spe"] = -1
        side = self.convert().side_two
        self.assertEqual(side.pokemon[0].status, "toxic")
        self.assertEqual((side.side_conditions.toxic_count, side.speed_boost), (2, -1))

    def test_hazards_use_layers_not_start_turns(self):
        self.battle._side_conditions = {SideCondition.SPIKES: 2, SideCondition.STEALTH_ROCK: 7}
        conditions = self.convert().side_one.side_conditions
        self.assertEqual((conditions.spikes, conditions.stealth_rock), (1, 1))

    def test_weather_turns_come_from_upkeep_messages(self):
        self.battle._weather = {Weather.RAINDANCE: 9}
        upkeep = ["", "-weather", "RainDance", "[upkeep]"]
        self.battle._replay_data = [["", "-weather", "RainDance"], upkeep, upkeep]
        state = self.convert()
        self.assertEqual((state.weather, state.weather_turns_remaining), ("rain", 3))
        self.battle._replay_data += [upkeep] * 4  # outlasting 5 turns proves a Damp Rock
        self.assertEqual(self.convert().weather_turns_remaining, 2)

    def test_terrain_turns_count_ended_turns(self):
        self.battle._fields = {Field.GRASSY_TERRAIN: 1}
        self.battle._replay_data = [["", "upkeep"], ["", "-fieldstart", "move: Grassy Terrain"],
                                    ["", "upkeep"], ["", "upkeep"]]
        state = self.convert()
        self.assertEqual((state.terrain, state.terrain_turns_remaining), ("grassyterrain", 3))
        self.assertEqual(unsupported_features(self.battle), [])

    def test_screens_are_per_side_and_use_light_clay(self):
        self.battle._side_conditions = {SideCondition.REFLECT: 1}
        self.battle._opponent_side_conditions = {SideCondition.AURORA_VEIL: 1}
        self.battle._replay_data = [
            ["", "move", "p2a: Tyranitar", "Aurora Veil", "p2a: Tyranitar"],
            ["", "-sidestart", "p2: Foe", "move: Aurora Veil"], ["", "upkeep"],
            ["", "move", "p1a: Garchomp", "Reflect", "p1a: Garchomp"],
            ["", "-sidestart", "p1: Me", "Reflect"], ["", "upkeep"],
        ]
        self.sets["tyranitar"] = make_set(item="lightclay")
        state = self.convert()
        mine, theirs = state.side_one.side_conditions, state.side_two.side_conditions
        self.assertEqual((mine.reflect, mine.aurora_veil), (4, 0))
        self.assertEqual((theirs.reflect, theirs.aurora_veil), (0, 6))
        self.assertEqual(unsupported_features(self.battle), [])

    def test_screens_and_terrain_change_damage(self):
        def damage() -> int:
            return pe.calculate_damage(self.convert(), "earthquake", "crunch", True)[0][0]
        normal = damage()
        self.battle._replay_data = [["", "-sidestart", "p2: Foe", "Reflect"]]
        self.assertLess(damage(), normal)
        self.battle._replay_data = []
        self.battle._fields = {Field.GRASSY_TERRAIN: 1}  # halves Earthquake
        self.assertLess(damage(), normal)

    def test_leech_seed_drains_the_seeded_side(self):
        self.theirs._effects = {Effect.LEECH_SEED: 0}
        state = self.convert()
        self.assertEqual(state.side_one.volatile_statuses, set())
        self.assertEqual({v.lower() for v in state.side_two.volatile_statuses}, {"leechseed"})
        self.assertEqual(unsupported_features(self.battle), [])
        after = state.apply_instructions(pe.generate_instructions(state, "none", "none")[0])
        self.assertLess(after.side_two.pokemon[0].hp, state.side_two.pokemon[0].hp)
        self.assertGreater(after.side_one.pokemon[0].hp, state.side_one.pokemon[0].hp)

    def test_substitute_health_drops_with_each_hit(self):
        start = ["", "-start", "p1a: Garchomp", "Substitute"]
        hit = ["", "-activate", "p1a: Garchomp", "move: Substitute", "[damage]"]
        for hits, expected in ((0, 65), (1, 32), (2, 21)):  # max HP 261
            with self.subTest(hits=hits):
                self.battle._replay_data = [start] + [hit] * hits
                side = self.convert().side_one
                self.assertEqual({v.lower() for v in side.volatile_statuses}, {"substitute"})
                self.assertEqual(side.substitute_health, expected)

    def test_substitute_ends_when_broken_or_switched_out(self):
        start = ["", "-start", "p1a: Garchomp", "Substitute"]
        for end in (["", "-end", "p1a: Garchomp", "Substitute"],
                    ["", "switch", "p1a: Garchomp", "Garchomp, L74, M", "180/261"],
                    ["", "faint", "p1a: Garchomp"]):
            with self.subTest(end=end[1]):
                self.battle._replay_data = [start, end]
                self.assertEqual(self.convert().side_one.volatile_statuses, set())

    def test_shed_tail_passes_the_makers_substitute(self):
        maker = Pokemon(gen=9, species="cyclizar")
        maker._level, maker._current_hp, maker._max_hp = 80, 140, 280
        maker._stats = {"hp": 280, **OWN_STATS}
        self.battle._team["p1: Cyclizar"] = maker
        self.battle._replay_data = [
            ["", "-start", "p1a: Cyclizar", "Substitute", "[from] move: Shed Tail"],
            ["", "switch", "p1a: Garchomp", "Garchomp, L74, M", "180/261", "[from] Shed Tail"],
        ]
        self.assertEqual(self.convert().side_one.substitute_health, 70)

    def test_substitute_absorbs_damage(self):
        self.battle._replay_data = [["", "-start", "p2a: Tyranitar", "Substitute"]]
        state = self.convert()
        for outcome in pe.generate_instructions(state, "earthquake", "none"):
            after = state.apply_instructions(outcome).side_two
            self.assertGreaterEqual(after.pokemon[0].hp, state.side_two.pokemon[0].hp)  # Leftovers
            self.assertLess(after.substitute_health, state.side_two.substitute_health)

    def test_light_clay_only_counts_for_the_setter_even_once_knocked_off(self):
        self.mine._item = "lightclay"
        ally = Pokemon(gen=9, species="cyclizar")
        ally._level, ally._current_hp, ally._max_hp = 80, 280, 280
        ally._stats, ally._item = {"hp": 280, **OWN_STATS}, "leftovers"
        self.battle._team["p1: Cyclizar"] = ally
        for setter, expected in (("Cyclizar", 4), ("Garchomp", 7)):
            with self.subTest(setter=setter):
                self.battle._replay_data = [
                    ["", "move", f"p1a: {setter}", "Reflect", ""],
                    ["", "-sidestart", "p1: Me", "Reflect"], ["", "upkeep"]]
                self.assertEqual(self.convert().side_one.side_conditions.reflect, expected)
        # Losing the item later doesn't shorten a screen.
        self.battle._replay_data = [
            ["", "move", "p1a: Garchomp", "Reflect", ""],
            ["", "-sidestart", "p1: Me", "Reflect"],
            ["", "-enditem", "p1a: Garchomp", "Light Clay", "[from] move: Knock Off"],
            ["", "upkeep"]]
        self.mine._item = None
        self.assertEqual(self.convert().side_one.side_conditions.reflect, 7)

    def test_tricking_light_clay_does_not_change_a_screen(self):
        def trick(mine: str, theirs: str) -> list[list[str]]:
            return [["", "-item", "p1a: Garchomp", mine, "[from] move: Trick"],
                    ["", "-item", "p2a: Tyranitar", theirs, "[from] move: Trick"]]
        start = [["", "move", "p1a: Garchomp", "Reflect", ""],
                 ["", "-sidestart", "p1: Me", "Reflect"]]
        for mine, theirs, expected in (("Choice Scarf", "Light Clay", 8),
                                       ("Light Clay", "Choice Scarf", 5)):
            with self.subTest(now_holding=mine):
                self.mine._item = mine.lower().replace(" ", "")
                self.battle._replay_data = start + trick(mine, theirs)
                self.assertEqual(self.convert().side_one.side_conditions.reflect, expected)

    def test_court_change_moves_screens_with_their_timers(self):
        self.battle._replay_data = [["", "upkeep"]] * 6 + [
            ["", "-sidestart", "p1: Me", "Reflect"], ["", "upkeep"], ["", "-swapsideconditions"]]
        state = self.convert()
        self.assertEqual((state.side_one.side_conditions.reflect,
                          state.side_two.side_conditions.reflect), (0, 4))

    def test_toxic_orb_and_replacements_start_at_zero(self):
        self.theirs._status = Status.TOX
        orb = ["", "-status", "p2a: Tyranitar", "tox", "[from] item: Toxic Orb"]
        entry = ["", "switch", "p2a: Tyranitar", "Tyranitar, L80, M", "50/100 tox"]
        for log in ([orb, ["", "upkeep"]], [["", "upkeep"], entry]):
            with self.subTest(log=log):
                self.battle._replay_data = log
                self.assertEqual(self.convert().side_two.side_conditions.toxic_count, 0)

    def test_three_spikes_layers_cost_a_quarter_in_the_engine(self):
        """Fails if a new poke-engine fixes its Spikes damage: ENGINE_SPIKES must then go."""
        self.battle._opponent_side_conditions = {SideCondition.SPIKES: 3}
        state = self.convert()
        target = next(m for m in state.side_two.pokemon if m.id.lower() == "snorlax")
        outcome = pe.generate_instructions(state, "none", "snorlax")[0]
        after = next(m for m in state.apply_instructions(outcome).side_two.pokemon
                     if m.id.lower() == "snorlax")
        lost = (target.hp - after.hp) / target.maxhp
        self.assertAlmostEqual(lost, 1 / 4 - 1 / 16, places=2)  # Leftovers gives back 1/16

    def test_shed_tail_substitute_survives_the_forced_switch(self):
        ally = Pokemon(gen=9, species="cyclizar")
        ally._level, ally._current_hp, ally._max_hp = 80, 280, 280
        ally._stats = {"hp": 280, **OWN_STATS}
        self.battle._team["p1: Cyclizar"] = ally
        self.battle._force_switch = True
        self.battle._replay_data = [
            ["", "-start", "p1a: Garchomp", "Substitute", "[from] move: Shed Tail"]]
        state = self.convert()
        after = state.apply_instructions(pe.generate_instructions(state, "cyclizar", "none")[0])
        self.assertEqual({v.lower() for v in after.side_one.volatile_statuses}, {"substitute"})

    def test_opponent_choice_item_locks_the_used_move(self):
        self.sets["tyranitar"] = make_set(
            moves=("crunch", "stoneedge", "icebeam", "earthquake"), item="choiceband")
        crunch = ["", "move", "p2a: Tyranitar", "Crunch", "p1a: Garchomp"]
        edge = ["", "move", "p2a: Tyranitar", "Stone Edge", "p1a: Garchomp"]
        entry = ["", "switch", "p2a: Tyranitar", "Tyranitar, L80, M", "50/100"]
        everything = {"crunch", "stoneedge", "icebeam", "earthquake"}
        for log, usable in (([crunch], {"crunch"}), ([crunch, edge], everything),
                            ([crunch, entry], everything)):
            with self.subTest(log=log):
                self.battle._replay_data = log
                self.assertEqual({m.id for m in self.their_active().moves if not m.disabled},
                                 usable)

    def test_hp_is_restored_after_an_illusion_is_revealed(self):
        self.battle._opponent_team["p2: Snorlax"] = snorlax = Pokemon(gen=9, species="snorlax")
        snorlax._level, snorlax._current_hp, snorlax._max_hp = 80, None, None
        self.battle._replay_data = [
            ["", "switch", "p2a: Snorlax", "Snorlax, L80, M", "100/100"],
            ["", "-damage", "p2a: Snorlax", "40/100 par"],
            ["", "switch", "p2a: Snorlax", "Snorlax, L80, M", "40/100 par"],  # really Zoroark
            ["", "-damage", "p2a: Snorlax", "10/100"],
            ["", "replace", "p2a: Zoroark", "Zoroark, L80, M"]]
        mon = self.convert().side_two.pokemon[1]
        self.assertEqual((mon.hp, mon.status), (round(mon.maxhp * 0.4), "paralyze"))

    def test_benched_guessed_regenerator_is_healed(self):
        self.battle._opponent_team["p2: Slowbro"] = slowbro = Pokemon(gen=9, species="slowbro")
        slowbro._level, slowbro._current_hp, slowbro._max_hp = 80, 50, 100
        del self.sets["pikachu"]
        self.sets["slowbro"] = make_set(ability="regenerator")
        mon = self.convert().side_two.pokemon[1]
        self.assertEqual(mon.hp, round(mon.maxhp * 0.5) + mon.maxhp // 3)

    def volatiles(self, side) -> set[str]:
        return {v.lower() for v in side.volatile_statuses}

    def test_situations_the_engine_cannot_represent_are_reported(self):
        self.battle._fields = {Field.NEUTRALIZING_GAS: 1}
        self.assertEqual(unsupported_features(self.battle), ["field:NEUTRALIZING_GAS"])
        self.battle._fields = {}
        self.battle._team["p1: Cyclizar"] = Pokemon(gen=9, species="cyclizar")
        self.battle._replay_data = [["", "switch", "p1a: Cyclizar", "Cyclizar, L80", "1/1"]]
        self.assertEqual(unsupported_features(self.battle), ["ours:Illusion"])

    def test_opponent_still_to_move_after_our_fast_pivot(self):
        self.battle._force_switch = True
        self.battle._replay_data = [["", "turn", "3"],
                                    ["", "move", "p1a: Garchomp", "U-turn", "p2a: Tyranitar"]]
        self.assertTrue(opponent_yet_to_move(self.battle))
        self.battle._replay_data.append(["", "move", "p2a: Tyranitar", "Crunch", ""])
        self.assertFalse(opponent_yet_to_move(self.battle))

    def test_rampage_locks_the_opponent_in(self):
        self.sets["tyranitar"] = make_set(moves=("outrage", "crunch"))
        self.battle._replay_data = [["", "move", "p2a: Tyranitar", "Outrage", "p1a: Garchomp"]]
        side = self.convert().side_two
        self.assertEqual(self.volatiles(side), {"lockedmove"})
        self.assertEqual({m.id for m in side.pokemon[0].moves if not m.disabled}, {"outrage"})

    def test_taunt_blocks_only_status_moves(self):
        self.sets["tyranitar"] = make_set(moves=("stealthrock", "crunch"))
        self.theirs._effects = {Effect.TAUNT: 1}
        side = self.convert().side_two
        self.assertEqual(self.volatiles(side), {"taunt"})
        self.assertEqual({m.id for m in side.pokemon[0].moves if not m.disabled}, {"crunch"})

    def test_yawn_puts_them_to_sleep_at_the_end_of_the_turn(self):
        self.theirs._effects = {Effect.YAWN: 0}
        state = self.convert()
        after = state.apply_instructions(pe.generate_instructions(state, "none", "none")[0])
        self.assertEqual(after.side_two.pokemon[0].status.lower(), "sleep")

    def test_rest_is_told_apart_from_other_sleep(self):
        self.theirs._status, self.theirs._status_counter = Status.SLP, 1
        rest = ["", "-status", "p2a: Tyranitar", "slp", "[from] move: Rest"]
        for log, expected in (([rest], (2, 0)), ([rest[:4]], (0, 1))):
            with self.subTest(log=log):
                self.battle._replay_data = log
                mon = self.their_active()
                self.assertEqual((mon.rest_turns, mon.sleep_turns), expected)

    def test_trick_room_and_tailwind_timers(self):
        self.battle._turn = 5
        self.battle._fields = {Field.TRICK_ROOM: 4}
        self.battle._replay_data = [["", "-fieldstart", "move: Trick Room"], ["", "upkeep"]]
        self.battle._opponent_side_conditions = {SideCondition.TAILWIND: 4}
        state = self.convert()
        self.assertEqual((state.trick_room, state.trick_room_turns_remaining), (True, 4))
        self.assertEqual(state.side_two.side_conditions.tailwind, 3)
        self.assertEqual(unsupported_features(self.battle), [])

    def test_wish_heals_next_turn_and_then_is_gone(self):
        wish = ["", "move", "p1a: Garchomp", "Wish", "p1a: Garchomp"]
        self.battle._replay_data = [wish, ["", "upkeep"]]
        self.assertEqual(self.convert().side_one.wish, (1, 130))
        self.battle._replay_data.append(["", "upkeep"])
        self.assertEqual(self.convert().side_one.wish[0], 0)

    def test_future_sight_lands_two_turns_later(self):
        self.battle._replay_data = [["", "-start", "p2a: Tyranitar", "move: Future Sight"],
                                    ["", "upkeep"], ["", "upkeep"]]
        self.assertEqual(self.convert().side_two.future_sight, (1, "0"))

    def test_every_converted_effect_can_be_simulated(self):
        for effect in CONVERTED_EFFECTS:
            for turns in (0, 1, 2, 6):
                with self.subTest(effect=effect.name, turns=turns):
                    self.theirs._effects = {effect: turns}
                    self.mine._effects = {effect: turns}
                    state = self.convert()
                    self.assertTrue(pe.generate_instructions(state, "earthquake", "crunch"))

    def test_changed_form_is_used_and_temporary_forms_end_on_switch(self):
        self.battle._replay_data = [
            ["", "switch", "p2a: Tyranitar", "Tyranitar, L80, M", "100/100"],
            ["", "-formechange", "p2a: Tyranitar", "Tyranitar-Mega", ""],
        ]
        self.assertEqual(self.their_active().id, "tyranitarmega")
        self.battle._replay_data.append(
            ["", "switch", "p2a: Pikachu", "Pikachu, L80, M", "100/100"])
        self.assertEqual(self.their_active().id, "tyranitar")

    def test_unrevealed_slots_are_healthy(self):
        team = self.convert().side_two.pokemon
        self.assertEqual({m.id for m in team[1:]}, set(FILLERS))
        self.assertTrue(all(m.hp == m.maxhp > 1 for m in team[1:]))

    def test_incomplete_or_unknown_sets_are_rejected(self):
        for sets in ({"tyranitar": make_set()},
                     {species: make_set() for species in (*FILLERS, "mew")},
                     self.sets | {"tyranitar": make_set(moves=("notamove",))}):
            with self.subTest(sets=list(sets)), self.assertRaises(ConversionError):
                convert_state(self.battle, sets)

    def test_unsupported_features_are_reported(self):
        self.assertEqual(unsupported_features(self.battle), [])
        self.theirs._effects = {Effect.CONFUSION: 0, Effect.WHIRLPOOL: 1, Effect.IMPRISON: 0}
        self.assertEqual(unsupported_features(self.battle), ["theirs:IMPRISON"])
        self.assertEqual(self.volatiles(self.convert().side_two), {"confusion", "partiallytrapped"})

    def test_engine_can_simulate_the_state(self):
        outcomes = pe.generate_instructions(self.convert(), "earthquake-tera", "crunch")
        self.assertAlmostEqual(sum(o.percentage for o in outcomes), 100, places=1)


if __name__ == "__main__":
    unittest.main()

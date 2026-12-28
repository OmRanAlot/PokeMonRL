"""
Finds the best move based on average scores

For each of our moves: simulate it against everything the opponent might do, score every
possible result with evaluator.py, and average the scores by how likely each result is.
There is no neural network. The bot that plays with these scores is bot/inference/bots/search_bot.py.

    python -m bot.training.expectimax.search      # score a hand-made position, no server
"""
import inspect
import random
import sys
from dataclasses import fields
from pathlib import Path

import poke_engine as pe

if not __package__:  # running this file directly
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from bot.training.common.features import NUM_MOVES, NUM_SWITCHES, SWITCH_OFFSET, TERA_OFFSET
from bot.training.expectimax.convert import (
    TEAM_SIZE, ConversionError, PokemonSet, _base_species, _set_key,
)
from bot.training.expectimax.evaluator import evaluate
from bot.training.expectimax.opponent_model import guess_moves, guess_set, load_sets


# ----------------------------------------------------------------------- scoring
def score_action(state: pe.State, my_action: str, opponent_actions: dict[str, float]) -> float:
    """Average score of my_action over everything the opponent might do."""
    return sum(chance * expected_score(state, my_action, their_action)
               for their_action, chance in opponent_actions.items())


def expected_score(state: pe.State, my_action: str, their_action: str) -> float:
    """Average score over the possible results (misses, crits, ...) of one pair of actions."""
    return sum(outcome.percentage / 100 * score_result(state.apply_instructions(outcome))
               for outcome in generate(state, my_action, their_action))


def generate(state: pe.State, my_action: str, their_action: str) -> list:
    """Every possible result of one pair of actions."""
    try:
        return pe.generate_instructions(state, my_action, their_action)
    except BaseException as error:  # a Rust panic isn't an Exception
        if type(error).__name__ != "PanicException":
            raise
        raise ConversionError(f"engine crashed on {my_action} vs {their_action}: {error}") from None


def score_result(state: pe.State) -> float:
    """Score a position, finishing the turn first if a pivot move interrupted it.

    After a fast U-turn the engine stops to ask for the switch, with the other side's move
    still to come. Scoring that directly would make it look like the move never happens.
    """
    mine, theirs = state.side_one, state.side_two
    if is_pivoting(mine) and is_waiting(theirs):
        their_move = theirs.switch_out_move_second_saved_move.lower()
        return max(expected_score(state, name, their_move) for name in healthy_bench(mine))
    if is_pivoting(theirs) and is_waiting(mine):
        my_move = mine.switch_out_move_second_saved_move.lower()
        names = healthy_bench(theirs)  # we don't know who they'd bring in, so average
        return sum(expected_score(state, my_move, name) for name in names) / len(names)
    return evaluate(state)


def is_pivoting(side: pe.Side) -> bool:
    """Whether a living Pokemon is switching out mid-turn (U-turn, Volt Switch, ...)."""
    is_alive = side.pokemon[int(side.active_index)].hp > 0
    return side.force_switch and is_alive and bool(healthy_bench(side))


def is_waiting(side: pe.Side) -> bool:
    """Whether this side's move was put on hold by the other side's pivot."""
    return side.switch_out_move_second_saved_move.lower() != "none"


def healthy_bench(side: pe.Side) -> list[str]:
    return [mon.id.lower() for i, mon in enumerate(side.pokemon)
            if i != int(side.active_index) and mon.hp > 0]


# ------------------------------------------------------- what each side could do
def my_actions(battle, state: pe.State, legal: list[int]) -> dict[int, str]:
    """Legal action slot -> engine name, e.g. {0: "earthquake", 4: "gyarados", 9: "earthquake-tera"}.

    Same slot order as TemplateBot.build_orders.
    """
    moves = sorted(battle.active_pokemon.moves)[:NUM_MOVES]
    actions = dict(enumerate(moves))
    actions |= {TERA_OFFSET + i: f"{move}-tera" for i, move in enumerate(moves)}

    # convert_state keeps our team in battle.team order, and knows each Pokemon's engine name
    names = {id(mon): converted.id.lower()
             for mon, converted in zip(battle.team.values(), state.side_one.pokemon)}
    switches = sorted(battle.available_switches, key=lambda mon: mon.base_species)[:NUM_SWITCHES]
    actions |= {SWITCH_OFFSET + i: names[id(mon)] for i, mon in enumerate(switches)}

    return {slot: name for slot, name in actions.items() if slot in legal}


def to_pokemon_set(guess: dict) -> PokemonSet:
    """guess_set's dictionary -> the class convert_state takes."""
    values = {field.name: guess[field.name] for field in fields(PokemonSet)}
    return PokemonSet(**{name: tuple(value) if isinstance(value, list) else value
                         for name, value in values.items()})


def opponent_sets(battle) -> dict[str, PokemonSet]:
    """Species -> guessed set for six Pokemon: the revealed ones first, then random ones."""
    known_sets = load_sets()
    revealed = {
        mon.species: to_pokemon_set(guess_set(_set_key(mon.species, known_sets), list(mon.moves)))
        for mon in battle.opponent_team.values()
    }
    # Seeding with the battle's name gives the same random Pokemon every turn of a battle.
    order = sorted(known_sets)
    random.Random(battle.battle_tag).shuffle(order)

    sets, seen = dict(revealed), {_base_species(species) for species in revealed}
    for species in order:
        if len(sets) >= TEAM_SIZE:
            break
        if _base_species(species) not in seen:  # a team never has two forms of one Pokemon
            seen.add(_base_species(species))
            sets[species] = to_pokemon_set(guess_set(species))
    return sets


# ------------------------------------------------------------- forced switches
def score_switch(state: pe.State, name: str, num_revealed: int, they_still_move: bool) -> float:
    """Score bringing in a Pokemon when we have to switch (after a faint, U-turn, ...).

    Right after a switch every choice looks about the same, so also look at the turn after it.
    """
    if they_still_move:  # e.g. our fast U-turn: they already picked a move, so no Tera or switch
        replies = guess_moves(state, num_revealed, can_tera=False, can_switch=False)
    elif state.side_two.pokemon[int(state.side_two.active_index)].hp <= 0:  # both fainted
        names = likely_replacements(state.side_two, num_revealed)
        replies = {reply: 1 / len(names) for reply in names} or {"none": 1.0}
    else:
        replies = {"none": 1.0}
    return sum(chance * outcome.percentage / 100
               * score_next_turn(state.apply_instructions(outcome), num_revealed)
               for reply, chance in replies.items()
               for outcome in generate(state, name, reply))


def likely_replacements(side: pe.Side, num_revealed: int) -> list[str]:
    """Who they could bring in: Pokemon we've seen, or our guesses if none of those are left."""
    known = [mon.id.lower() for mon in side.pokemon[:num_revealed] if mon.hp > 0]
    return known or healthy_bench(side)


def score_next_turn(state: pe.State, num_revealed: int) -> float:
    """Average score of our best attack next turn, or of the position if someone has fainted."""
    mine, theirs = (side.pokemon[int(side.active_index)]
                    for side in (state.side_one, state.side_two))
    moves = [move.id.lower() for move in mine.moves
             if not move.disabled and move.id.lower() != "none"]
    if mine.hp <= 0 or theirs.hp <= 0 or not moves:
        return evaluate(state)
    opponent = guess_moves(state, num_revealed, can_tera=False)
    return max(score_action(state, move, opponent) for move in moves)


def revive(state: pe.State, name: str) -> pe.State:
    """The position after Revival Blessing brings this Pokemon back with half its HP."""
    def healed(mon: pe.Pokemon) -> pe.Pokemon:
        return copy_with(mon, hp=mon.maxhp // 2, status="none") if mon.id.lower() == name else mon
    side = state.side_one
    return copy_with(state, side_one=copy_with(
        side, force_switch=False, pokemon=[healed(mon) for mon in side.pokemon]))


def copy_with(engine_object, **changes):
    """A copy of a poke-engine object with some fields changed. They can't be edited in place."""
    names = [name for name, value in inspect.getmembers(type(engine_object))
             if inspect.isdatadescriptor(value) and not name.startswith("_")]
    return type(engine_object)(**{name: getattr(engine_object, name) for name in names} | changes)


def revive_and_enter(state: pe.State, name: str) -> pe.State:
    """Compare revival targets by how well each would do against their active Pokemon."""
    revived = revive(state, name)
    outcomes = generate(revived, name, "none")
    return revived.apply_instructions(outcomes[0]) if outcomes else revived


def simple_choice(battle, legal: list[int]) -> int:
    """The strongest legal attack, for the rare position the engine can't load."""
    moves = sorted(battle.active_pokemon.moves.values(), key=lambda move: move.id)[:NUM_MOVES]
    target = battle.opponent_active_pokemon

    def power(slot: int) -> float:
        if slot >= NUM_MOVES:
            return 0.0
        effectiveness = target.damage_multiplier(moves[slot]) if target else 1.0
        return moves[slot].base_power * effectiveness
    return max(legal, key=power)


# ------------------------------------------------------------ checking it by hand
def print_search(state: pe.State, scores: dict[str, float], opponent: dict[str, float],
                 title: str) -> None:
    mine, theirs = (side.pokemon[int(side.active_index)]
                    for side in (state.side_one, state.side_two))
    print(f"\n{title}: our {mine.id} {mine.hp}/{mine.maxhp} vs {theirs.id} "
          f"{theirs.hp}/{theirs.maxhp}   (score now {evaluate(state):+.1f})")
    if opponent:
        print("  they might: " + ", ".join(
            f"{name} {chance:.0%}" for name, chance in opponent.items()))
    else:
        print("  we have to switch")
    for i, (name, score) in enumerate(sorted(scores.items(), key=lambda x: -x[1])):
        print(f"  {score:+9.1f}  {name}{'   <- best' if i == 0 else ''}")


# ---------------------------------------------------------------------- Example set up for testing


def example_state() -> pe.State:
    """Our Garchomp against Charizard, with Gyarados behind it. Edit this to try things out."""
    def mon(name, types, moves, hp=300, speed=100, tera="normal"):
        return pe.Pokemon(
            id=name, types=types, base_types=types, hp=hp, maxhp=300, speed=speed, tera_type=tera,
            attack=200, defense=200, special_attack=200, special_defense=200,
            moves=[pe.Move(id=move) for move in moves])

    fainted = [pe.Pokemon.create_fainted() for _ in range(4)]
    garchomp = mon("garchomp", ("dragon", "ground"),
                   ["earthquake", "stoneedge", "swordsdance", "dragonclaw"], speed=120, tera="steel")
    pikachu = mon("pikachu", ("electric", "typeless"), ["thunderbolt", "uturn"])
    charizard = mon("charizard", ("fire", "flying"), ["airslash", "flamethrower", "roost"])
    gyarados = mon("gyarados", ("water", "flying"), ["waterfall", "icefang"])
    return pe.State(side_one=pe.Side(pokemon=[garchomp, pikachu] + fainted),
                    side_two=pe.Side(pokemon=[charizard, gyarados] + fainted))


def run_example() -> None:
    state = example_state()
    side = state.side_one
    moves = [move.id for move in side.pokemon[int(side.active_index)].moves if not move.disabled]
    actions = moves + [f"{move}-tera" for move in moves] + healthy_bench(side)
    opponent = guess_moves(state, num_revealed=2)
    scores = {action: score_action(state, action, opponent) for action in actions}
    print_search(state, scores, opponent, "example")


if __name__ == "__main__":
    run_example()

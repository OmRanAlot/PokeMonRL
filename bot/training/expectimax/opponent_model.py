"""
Predict how likely the opponent is to act for each move

"""
import json
import sys
from functools import lru_cache
from pathlib import Path

from poke_engine import calculate_damage
from poke_env.battle import Move, MoveCategory

REPO_ROOT = Path(__file__).resolve().parents[3]
if not __package__:  # running this file directly
    sys.path.insert(0, str(REPO_ROOT))

from bot.training.expectimax.effects import CHARGING_MOVES

SETS_PATH = REPO_ROOT / "data" / "random_battle_sets.json"
SWITCH_CHANCE = 0.075  # how often we expect them to switch
TERA_CHANCE = 0.1  # how often we expect an attack to come with Tera, while they still have it
LOCKING_EFFECTS = {"lockedmove"} | CHARGING_MOVES  # they have to finish the move
TRAPPING_EFFECTS = {"partiallytrapped", "trapped", "noretreat"}


@lru_cache(maxsize=1)
def load_sets() -> dict[str, list[dict]]:
    """Every set each Pokemon can have in random battles, most common first.

        load_sets()["charizard"][0]["moves"]

    get_stats.py writes the file. It is only read once, so don't modify the result.
    """
    if not SETS_PATH.exists():
        raise FileNotFoundError(
            f"{SETS_PATH} is missing. Create it with: python -m bot.training.expectimax.get_stats")
    return json.loads(SETS_PATH.read_text(encoding="utf-8"))

def guess_set(pokemon: str, revealed: list[str] | None = None) -> dict:
    sets = load_sets()
    if not sets:
        return None

    revealed = set(revealed or [])
    best = max(sets[pokemon.lower()],
               key=lambda s: (len(revealed & set(s["moves"])), s["count"]))
    filler = [m for m in best["moves"] if m not in revealed]
    return {**best, "moves": (list(revealed) + filler)[:4]}

def guess_moves(state, num_revealed: int, can_tera: bool = True,
                can_switch: bool = True) -> dict[str, float]:
    """
    Output a probability for each move, Tera move and switch the opponent could make this turn
    """
    me = state.side_one.pokemon[int(state.side_one.active_index)]
    side = state.side_two
    active = int(side.active_index)
    effects = {effect.lower() for effect in side.volatile_statuses}
    if "mustrecharge" in effects:
        return {"none": 1.0}

    weights = {m.id.lower(): move_weight(state, m.id.lower(), me.hp)
               for m in side.pokemon[active].moves if not m.disabled and m.id.lower() != "none"}
    if sum(weights.values()) == 0:
        weights = {move: 1 for move in weights}

    # Revealed Pokemon come first in the team, so ignore the guessed ones after them
    switches = [mon.id.lower() for i, mon in enumerate(side.pokemon[:num_revealed])
                if i != active and mon.hp > 0]
    if not can_switch or is_trapped(side, effects):
        switches = []
    if not weights and not switches:
        return {"none": 1.0}  # only Struggle is left, which the engine can't simulate

    # Moves share the rest, unless there is only one kind
    if not weights:
        switch_share = 1.0
    elif not switches:
        switch_share = 0.0
    else:
        switch_share = SWITCH_CHANCE

    total = sum(weights.values())
    move_probs = {move: w / total * (1 - switch_share) for move, w in weights.items()}
    if can_tera and not any(mon.terastallized for mon in side.pokemon):
        move_probs = split_tera(move_probs)
    switch_probs = {name: switch_share / len(switches) for name in switches}
    return {**move_probs, **switch_probs}


def split_tera(move_probs: dict[str, float]) -> dict[str, float]:
    """Give part of each attack's chance to the same attack with Tera."""
    result = {}
    for move, chance in move_probs.items():
        if Move(move, gen=9).category is MoveCategory.STATUS:
            result[move] = chance
        else:
            result[move] = chance * (1 - TERA_CHANCE)
            result[f"{move}-tera"] = chance * TERA_CHANCE
    return result


def is_trapped(side, effects: set[str]) -> bool:
    """Whether an effect stops them from switching. Abilities like Arena Trap aren't checked."""
    if effects & LOCKING_EFFECTS:
        return True
    mon = side.pokemon[int(side.active_index)]
    is_ghost = "ghost" in {t.lower() for t in mon.types}
    return bool(effects & TRAPPING_EFFECTS) and not is_ghost and mon.item.lower() != "shedshell"


def move_weight(state, move_id: str, my_hp: int) -> float:
    if Move(move_id, gen=9).category is MoveCategory.STATUS:
        return 0.2
    _, theirs = calculate_damage(state, "splash", move_id, False)
    return min(theirs[0] / max(my_hp, 1), 1)

if __name__ == "__main__":
    from poke_engine import Move as EngineMove, Pokemon, Side, State

    def example_mon(name, types, moves, hp=300, disabled=()):
        return Pokemon(
            id=name, types=types, hp=hp, maxhp=300,
            attack=200, defense=200, special_attack=200, special_defense=200, speed=100,
            moves=[EngineMove(id=m, disabled=m in disabled) for m in moves],
        )

    fainted = [Pokemon.create_fainted() for _ in range(4)]

    # Us
    charizard = example_mon("charizard", ("fire", "flying"), ["flamethrower"], hp=150)
    pikachu = example_mon("pikachu", ("electric", "typeless"), ["thunderbolt"])

    # Them
    garchomp = example_mon("garchomp", ("dragon", "ground"),
                           ["earthquake", "outrage", "stoneedge", "swordsdance"],
                           disabled=["stoneedge"])
    gyarados = example_mon("gyarados", ("water", "flying"), ["waterfall"])

    state = State(
        side_one=Side(active_index="0", pokemon=[charizard, pikachu] + fainted),
        side_two=Side(active_index="0", pokemon=[garchomp, gyarados] + fainted),
    )
    # print(state.to_string())
    guesses = guess_moves(state, 2)  # 2 = they've revealed Garchomp and Gyarados
    for name, chance in guesses.items():
        print(f"{name:12} {chance:.4f}")
    print("total", round(sum(guesses.values()), 2))
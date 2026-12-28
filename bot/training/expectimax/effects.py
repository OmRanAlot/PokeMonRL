"""
Convert temporary battle effects (confusion, Encore, Wish, Tailwind, ...) for poke-engine.

convert.py uses this for everything that isn't a Pokemon, hazard, screen, weather or terrain.
The engine crashes on counters outside the range it expects, so every one is clamped here.
"""
import sys
from collections.abc import Iterable, Mapping
from pathlib import Path

import poke_engine as pe
from poke_env.battle import (
    AbstractBattle, Effect, Move, MoveCategory, Pokemon, SideCondition, Status,
)
from poke_env.data import to_id_str

if not __package__:  # running this file directly
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

RAMPAGE_MOVES = {"outrage", "petaldance", "thrash", "ragingfury"}  # lock the user in for 2-3 turns
MAX_RAMPAGE_TURNS = 2   # after a third turn it is always over
SLOW_START_TURNS = 5
REST_TURNS = 3          # the engine counts down from this and wakes the Pokemon up at 1
WISH_TURNS = 2
FUTURE_SIGHT_TURNS = 3
DELAYED_ATTACKS = {"move: Future Sight", "Future Sight", "move: Doom Desire", "Doom Desire"}

# Effects the engine simulates under the same name, e.g. SALT_CURE -> "saltcure"
SAME_NAME_EFFECTS = {
    Effect.ATTRACT, Effect.CHARGE, Effect.CONFUSION, Effect.DESTINY_BOND, Effect.DISABLE,
    Effect.FLASH_FIRE, Effect.GLAIVE_RUSH, Effect.HEAL_BLOCK, Effect.LEECH_SEED,
    Effect.MAGNET_RISE, Effect.NO_RETREAT, Effect.SALT_CURE, Effect.SMACK_DOWN, Effect.TAR_SHOT,
    Effect.THROAT_CHOP, Effect.TORMENT, Effect.TRAPPED,
} | {effect for effect in Effect  # the stat a Paradox ability or Booster Energy raised
     if effect.name.startswith(("PROTOSYNTHESIS", "QUARKDRIVE")) and effect != Effect.PROTOSYNTHESIS}
TRAPPING_MOVES = {
    Effect.BIND, Effect.CLAMP, Effect.FIRE_SPIN, Effect.INFESTATION, Effect.MAGMA_STORM,
    Effect.PARTIALLY_TRAPPED, Effect.SAND_TOMB, Effect.SNAP_TRAP, Effect.THUNDER_CAGE,
    Effect.WHIRLPOOL, Effect.WRAP,
}
PERISH_COUNTS = (Effect.PERISH1, Effect.PERISH2, Effect.PERISH3)  # poke-env keeps the old ones too
CONVERTED_EFFECTS = SAME_NAME_EFFECTS | TRAPPING_MOVES | set(PERISH_COUNTS) | {
    Effect.ENCORE, Effect.TAUNT, Effect.YAWN, Effect.SLOW_START, Effect.SUBSTITUTE,
    Effect.PROTOSYNTHESIS, Effect.QUARK_DRIVE,  # these two only accompany the stat effects
}
# Two-turn moves whose charging turn the engine knows, under the move's own name
CHARGING_MOVES = {
    "bounce", "dig", "dive", "electroshot", "fly", "freezeshock", "geomancy", "iceburn",
    "meteorbeam", "phantomforce", "razorwind", "shadowforce", "skullbash", "skyattack",
    "solarbeam", "solarblade",
}
TIMED_CONDITIONS = {  # -> (engine name, how many turns it lasts)
    SideCondition.TAILWIND: ("tailwind", 4),
    SideCondition.SAFEGUARD: ("safeguard", 5),
    SideCondition.MIST: ("mist", 5),
    SideCondition.LUCKY_CHANT: ("lucky_chant", 5),
}


# ------------------------------------------------------------- reading the log
def team_key(ident: str) -> str:
    """"p2a: Eiscue" (log) -> "p2: Eiscue" (poke-env team key)."""
    return f"{ident[:2]}:{ident.partition(':')[2]}"


def moves_since_entry(battle: AbstractBattle, role: str) -> list[str]:
    """Moves this side's active Pokemon chose since it came in or last changed items."""
    moves: list[str] = []
    for message in battle._replay_data:
        if len(message) < 3 or message[2][:2] != role:
            continue
        if message[1] in ("switch", "drag", "-item"):
            moves = []
        elif message[1] == "move" and not any("[from]" in part for part in message[4:]):
            moves.append(to_id_str(message[3]))
    return moves


def resting_pokemon(battle: AbstractBattle) -> set[str]:
    """Team keys of the Pokemon whose latest status came from using Rest."""
    resting: set[str] = set()
    for message in battle._replay_data:
        if len(message) > 3 and message[1] in ("-status", "-curestatus"):
            is_rest = message[1] == "-status" and any("move: Rest" in part for part in message[4:])
            key = team_key(message[2])
            resting = resting | {key} if is_rest else resting - {key}
    return resting


def sleep_fields(mon: Pokemon, is_resting: bool, max_sleep_turns: int) -> dict[str, int]:
    """Rest always lasts two turns, so the engine counts it separately from other sleep."""
    if mon.status != Status.SLP:
        return {"rest_turns": 0, "sleep_turns": 0}
    if is_resting:
        return {"rest_turns": max(1, REST_TURNS - mon.status_counter), "sleep_turns": 0}
    return {"rest_turns": 0, "sleep_turns": min(mon.status_counter, max_sleep_turns)}


def _rampage_turns(battle: AbstractBattle, role: str, active: Pokemon) -> int:
    """How many turns the active Pokemon has been using a move like Outrage, 0 if it's free."""
    moves = moves_since_entry(battle, role)
    if not moves or moves[-1] not in RAMPAGE_MOVES or Effect.CONFUSION in active.effects:
        return 0  # a rampage ends in confusion
    turns = 0
    for move in reversed(moves):
        if move != moves[-1]:
            break
        turns += 1
    return turns if turns <= MAX_RAMPAGE_TURNS else 0


def _will_loaf(battle: AbstractBattle, role: str) -> bool:
    """Whether a Pokemon with Truant skips this turn, which it does after every move."""
    for message in reversed(battle._replay_data):
        if len(message) > 2 and message[2][:2] == role and message[1] in (
                "move", "cant", "switch", "drag"):
            return message[1] == "move"
    return False


def _disabled_move(battle: AbstractBattle, role: str) -> str | None:
    for message in reversed(battle._replay_data):
        if (len(message) > 4 and message[1] == "-start" and message[2][:2] == role
                and message[3] == "Disable"):
            return to_id_str(message[4])
    return None


# ------------------------------------------------------ what a side can still use
def forced_move(battle: AbstractBattle, role: str, active: Pokemon) -> str | None:
    """The one move this side has to use, if an effect locks it in (Choice items aside)."""
    if active.preparing and active.preparing_move:
        return active.preparing_move.id
    if _rampage_turns(battle, role, active):
        return moves_since_entry(battle, role)[-1]
    if Effect.ENCORE in active.effects and active.last_move:
        return active.last_move.id
    return None


def blocked_moves(battle: AbstractBattle, role: str, active: Pokemon,
                  move_ids: Iterable[str]) -> set[str]:
    """Which of these moves Taunt, Disable, Torment, Heal Block or Throat Chop forbid."""
    effects = active.effects
    disabled = _disabled_move(battle, role) if Effect.DISABLE in effects else None
    blocked = set()
    for move_id in move_ids:
        move = Move(move_id, gen=9)
        if (move_id == disabled
                or (Effect.TAUNT in effects and move.category is MoveCategory.STATUS)
                or (Effect.HEAL_BLOCK in effects and "heal" in move.flags)
                or (Effect.THROAT_CHOP in effects and "sound" in move.flags)
                or (Effect.TORMENT in effects and active.last_move
                    and move_id == active.last_move.id)):
            blocked.add(move_id)
    return blocked


# --------------------------------------------------------------- engine fields
def volatile_statuses(battle: AbstractBattle, role: str, active: Pokemon,
                      last_used_move: str) -> tuple[set[str], pe.VolatileStatusDurations]:
    """(engine names of the active Pokemon's effects, how long the timed ones have lasted)."""
    effects = active.effects
    names = {effect.name.replace("_", "").lower() for effect in effects
             if effect in SAME_NAME_EFFECTS}
    durations: dict[str, int] = {}
    if any(effect in TRAPPING_MOVES for effect in effects):
        names.add("partiallytrapped")
    if perish := next((effect for effect in PERISH_COUNTS if effect in effects), None):
        names.add(perish.name.lower())
    # The engine crashes if an encored Pokemon's last action wasn't a move
    if Effect.ENCORE in effects and last_used_move.startswith("move:") \
            and last_used_move.removeprefix("move:").isdigit():
        names.add("encore")
        durations["encore"] = min(effects[Effect.ENCORE], 2)
    if Effect.TAUNT in effects:
        names.add("taunt")
        durations["taunt"] = min(effects[Effect.TAUNT], 2)
    if Effect.YAWN in effects:
        names.add("yawn")
        durations["yawn"] = 1  # we only decide after the first turn, so sleep comes next
    if Effect.SLOW_START in effects:
        names.add("slowstart")
        durations["slowstart"] = max(1, SLOW_START_TURNS - effects[Effect.SLOW_START])
    if turns := _rampage_turns(battle, role, active):
        names.add("lockedmove")
        durations["lockedmove"] = turns
    if active.must_recharge:
        names.add("mustrecharge")
    if active.preparing and active.preparing_move and active.preparing_move.id in CHARGING_MOVES:
        names.add(active.preparing_move.id)
    if active.ability == "truant" and _will_loaf(battle, role):
        names.add("truant")
    return names, pe.VolatileStatusDurations(**durations)


def timed_conditions(battle: AbstractBattle,
                     conditions: Mapping[SideCondition, int]) -> dict[str, int]:
    """Turns left for Tailwind and similar. poke-env stores the turn they started."""
    return {name: max(1, length - (battle.turn - conditions[condition]))
            for condition, (name, length) in TIMED_CONDITIONS.items() if condition in conditions}


def delayed_fields(battle: AbstractBattle, role: str, keys: list[str],
                   team: list[pe.Pokemon]) -> dict:
    """The side fields for a Wish or Future Sight that hasn't landed. keys: team's team keys.

    poke-env doesn't track them, so read the log.
    """
    wish: tuple[int, str] | None = None          # (turns left, who used it)
    future_sight: tuple[int, str] | None = None
    for message in battle._replay_data:
        kind = message[1] if len(message) > 1 else ""
        if kind == "upkeep":
            wish = (wish[0] - 1, wish[1]) if wish and wish[0] > 1 else None
            future_sight = ((future_sight[0] - 1, future_sight[1])
                            if future_sight and future_sight[0] > 1 else None)
        elif len(message) > 3 and message[2][:2] == role:
            if kind == "move" and message[3] == "Wish" and wish is None:
                wish = (WISH_TURNS, team_key(message[2]))
            elif kind == "-start" and message[3] in DELAYED_ATTACKS:
                future_sight = (FUTURE_SIGHT_TURNS, team_key(message[2]))
    fields: dict = {}
    if wish and wish[1] in keys:
        fields["wish"] = (wish[0], team[keys.index(wish[1])].maxhp // 2)
    if future_sight and future_sight[1] in keys:
        fields["future_sight"] = (future_sight[0], str(keys.index(future_sight[1])))
    return fields


if __name__ == "__main__":
    from bot.inference.example_battle import example_battle

    example = example_battle()
    mon = example.active_pokemon
    mon.start_effect("confusion")
    mon.start_effect("move: Taunt")
    names, durations = volatile_statuses(example, "p1", mon, "move:0")
    print(f"{mon.species} has {sorted(names)}, taunted for {durations.taunt} turns so far")

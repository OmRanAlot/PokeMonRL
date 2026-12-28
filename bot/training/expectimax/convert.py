"""
Convert a live poke-env battle into a poke-engine State.

    state = convert_state(battle, opponent_sets)

Input:
    battle         the poke-env battle that select_action receives
    opponent_sets  species -> PokemonSet, a guess at what each opposing Pokemon is running.
                   Must cover every revealed opponent. Any extra species fill the
                   unrevealed slots, so pass 6 in total.
Output:
    poke_engine.State with us as side_one and the opponent as side_two.

Covers Pokemon, HP, stats, moves, status, boosts, hazards, screens, weather, terrain, Trick Room,
Substitute and Tera. effects.py adds confusion, Encore, Wish, Tailwind and so on.
unsupported_features(battle) lists what is still left out, which the engine simply won't see.

poke-engine silently replaces names it doesn't know with blanks, so every name is checked
here and an unknown one raises ConversionError.
"""
import copy
import logging
import sys
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path

import poke_engine as pe
from poke_env.battle import (
    AbstractBattle, Effect, Field, Pokemon, SideCondition, Status, Weather,
)
from poke_env.data import GenData, to_id_str

if not __package__:  # running this file directly
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from bot.training.expectimax.effects import (
    CONVERTED_EFFECTS, TIMED_CONDITIONS, blocked_moves, delayed_fields, forced_move,
    moves_since_entry, resting_pokemon, sleep_fields, team_key, timed_conditions,
    volatile_statuses,
)

logger = logging.getLogger(__name__)

TEAM_SIZE = 6
NUM_MOVES = 4
DEFAULT_PP = 16
FULL_HEALTH = "100/100"
MAX_SLEEP_TURNS = 3      # the engine's wake-up formula breaks above this
MAX_TOXIC_COUNT = 15
NEUTRAL_NATURE = "serious"
UNKNOWN_ITEM = GenData.UNKNOWN_ITEM   # poke-env's marker for "not revealed" (None = no item)

NORMAL_TURNS = 5             # weather, terrain and screens all last this long...
EXTENDED_TURNS = 8           # ...or this long with a weather rock, Terrain Extender, Light Clay
LIGHT_CLAY = "lightclay"
CHOICE_ITEMS = {"choiceband", "choicescarf", "choicespecs"}
# poke-engine 0.0.48 deals 1/8, 1/4, 3/8 for 1-3 layers of Spikes; the game deals 1/8, 1/6, 1/4.
# Sending one layer fewer is exact for three layers and the closest option for two.
ENGINE_SPIKES = {1: 1, 2: 1, 3: 2}
PERMANENT_WEATHER = -1       # the engine never counts this down

WEATHER_NAMES = {
    Weather.SUNNYDAY: "sun",
    Weather.RAINDANCE: "rain",
    Weather.SANDSTORM: "sand",
    Weather.HAIL: "hail",
    Weather.SNOWSCAPE: "snow",
    Weather.DESOLATELAND: "harshsun",
    Weather.PRIMORDIALSEA: "heavyrain",
    Weather.DELTASTREAM: "deltastream",
}
TERRAIN_NAMES = {
    Field.ELECTRIC_TERRAIN: "electricterrain",
    Field.GRASSY_TERRAIN: "grassyterrain",
    Field.MISTY_TERRAIN: "mistyterrain",
    Field.PSYCHIC_TERRAIN: "psychicterrain",
}
ABILITY_WEATHER = {Weather.DESOLATELAND, Weather.PRIMORDIALSEA, Weather.DELTASTREAM}

STATUS_NAMES = {
    Status.BRN: "burn",
    Status.FRZ: "freeze",
    Status.PAR: "paralyze",
    Status.PSN: "poison",
    Status.SLP: "sleep",
    Status.TOX: "toxic",
}
HAZARD_NAMES = {
    SideCondition.SPIKES: "spikes",
    SideCondition.TOXIC_SPIKES: "toxic_spikes",
    SideCondition.STEALTH_ROCK: "stealth_rock",
    SideCondition.STICKY_WEB: "sticky_web",
}
SCREEN_NAMES = {
    SideCondition.REFLECT: "reflect",
    SideCondition.LIGHT_SCREEN: "light_screen",
    SideCondition.AURORA_VEIL: "aurora_veil",
}
STACKING_HAZARDS = {SideCondition.SPIKES, SideCondition.TOXIC_SPIKES}
# Effects that matter but that poke-env doesn't class as volatile: trapping moves, Slow Start,
# Paradox boosts, ... Future Sight is excluded because effects.delayed_fields handles it.
OTHER_EFFECTS = {
    effect for effect in Effect
    if effect.is_turn_countable or effect.name.startswith(("PROTOSYNTHESIS", "QUARK"))
} | {Effect.FLASH_FIRE, Effect.TRAPPED}
OTHER_EFFECTS -= {Effect.FUTURE_SIGHT, Effect.DOOM_DESIRE}
SUBSTITUTE_PASSERS = ("Shed Tail", "Baton Pass")
FORM_MESSAGES = {"switch", "drag", "replace", "detailschange", "-formechange"}
BOOST_NAMES = {
    "atk": "attack_boost",
    "def": "defense_boost",
    "spa": "special_attack_boost",
    "spd": "special_defense_boost",
    "spe": "speed_boost",
    "accuracy": "accuracy_boost",
    "evasion": "evasion_boost",
}
STAT_NAMES = {
    "atk": "attack",
    "def": "defense",
    "spa": "special_attack",
    "spd": "special_defense",
    "spe": "speed",
}
STAT_ORDER = ("hp", "atk", "def", "spa", "spd", "spe")  # order of evs / ivs tuples


class ConversionError(ValueError):
    """The battle can't be represented faithfully in poke-engine."""


@dataclass(frozen=True)
class PokemonSet:
    """A guess at one opposing Pokemon's set. Names are Showdown ids, e.g. "swordsdance".

    evs / ivs are in the order hp, atk, def, spa, spd, spe.
    """
    level: int
    moves: tuple[str, ...]
    ability: str
    item: str | None
    tera_type: str
    evs: tuple[int, ...] = (85,) * 6
    ivs: tuple[int, ...] = (31,) * 6


# ------------------------------------------------------------------------ names
@lru_cache(maxsize=None)
def _engine_knows(kind: str, name: str) -> bool:
    """Whether poke-engine recognises a name. kind is "id", "ability", "item" or "move"."""
    fields = {"moves": [pe.Move(id=name)]} if kind == "move" else {kind: name}
    probe = pe.State(side_one=pe.Side(pokemon=[pe.Pokemon(**fields)]))
    # A trip through the engine's own format turns unknown names into its blank value.
    parsed = pe.State.from_string(probe.to_string()).side_one.pokemon[0]
    result = parsed.moves[0].id if kind == "move" else getattr(parsed, kind)
    return result.lower() == name


def _checked(kind: str, name: str) -> str:
    if not _engine_knows(kind, name):
        raise ConversionError(f"poke-engine doesn't know the {kind} {name!r}")
    return name


def _base_species(species: str) -> str:
    entry = GenData.from_gen(9).pokedex.get(species, {})
    return to_id_str(entry.get("baseSpecies", species))


def _species_name(species: str) -> str:
    """Engine id for a species; cosmetic forms fall back to their base species."""
    if _engine_knows("id", species):
        return species
    return _checked("id", _base_species(species))


def _ability_name(ability: str | None) -> str:
    return _checked("ability", to_id_str(ability)) if ability else "none"


def _item_name(item: str | None) -> str:
    if not item:
        return "none"
    name = to_id_str(item)
    if _engine_knows("item", name):
        return name
    # The engine leaves out items that do nothing in its simulation (e.g. Light Clay).
    logger.debug("poke-engine doesn't know the item %r, treating it as unknown", name)
    return "unknownitem"


def _type_pair(types) -> tuple[str, str]:
    names = [t.name.lower() for t in types][:2]
    names = ["typeless" if name == "three_question_marks" else name for name in names]
    padded = names + ["typeless"] * (2 - len(names))
    return padded[0], padded[1]


# ------------------------------------------------------------------------ stats
def compute_stats(base_stats: Mapping[str, int], level: int, evs: tuple[int, ...],
                  ivs: tuple[int, ...]) -> dict[str, int]:
    """Unboosted stats with a neutral nature (random battles never use another one)."""
    stats = {}
    for stat, ev, iv in zip(STAT_ORDER, evs, ivs, strict=True):
        core = (2 * base_stats[stat] + iv + ev // 4) * level // 100
        stats[stat] = core + (level + 10 if stat == "hp" else 5)
    return stats


def _stat_fields(stats: Mapping[str, int | None], species: str) -> dict[str, int]:
    missing = [stat for stat in STAT_NAMES if stats.get(stat) is None]
    if missing:
        raise ConversionError(f"{species} has no value for stats {missing}")
    return {engine: int(stats[stat]) for stat, engine in STAT_NAMES.items()}


# ---------------------------------------------------------------------- pokemon
def _current_forms(battle: AbstractBattle) -> dict[str, str]:
    """team key ("p2: Eiscue") -> species id of the form it is in right now.

    poke-env updates a changed Pokemon's stats and types but keeps its old species name,
    so read the form from the log. A -formechange is undone when the Pokemon switches out.
    """
    lasting: dict[str, str] = {}
    temporary: dict[str, str] = {}
    for message in battle._replay_data:
        if len(message) < 4 or message[1] not in FORM_MESSAGES:
            continue
        side, key = message[2][:2], team_key(message[2])
        form = to_id_str(message[3].split(",")[0])
        if message[1] == "-formechange":
            temporary[key] = form
            continue
        lasting[key] = form
        if message[1] != "detailschange":
            temporary = {k: v for k, v in temporary.items() if not k.startswith(side)}
    return lasting | temporary


def _shared_fields(mon: Pokemon, form: str, is_resting: bool = False) -> dict:
    """Fields read the same way for both sides."""
    types = _type_pair(mon.base_types)  # not mon.types: the engine applies Tera itself
    return {
        "id": _species_name(form),
        "level": mon.level,
        "types": types,
        "base_types": types,
        "nature": NEUTRAL_NATURE,
        "status": STATUS_NAMES.get(mon.status, "none"),
        **sleep_fields(mon, is_resting, MAX_SLEEP_TURNS),
        "weight_kg": float(mon.weight),
        "terastallized": mon.is_terastallized,
    }


def _own_tera_type(mon: Pokemon) -> str:
    """poke-env only fills tera_type in once it's used, but the request always has ours."""
    if mon.tera_type:
        return mon.tera_type.name.lower()
    return ((mon._last_request or {}).get("teraType") or "typeless").lower()


def _own_stats(mon: Pokemon) -> Mapping[str, int | None]:
    """Our real stats. Transform copies the target's, which the request doesn't show."""
    if not mon.transformed:
        return mon.stats
    return compute_stats(mon.base_stats, mon.level, (85,) * 6, (31,) * 6)


def _convert_own_pokemon(mon: Pokemon, form: str, usable_moves: set[str] | None,
                         is_resting: bool = False) -> pe.Pokemon:
    """One of our Pokemon: everything is known exactly.

    usable_moves are the ids we may click this turn (None = no restriction).
    """
    moves = sorted(mon.moves.values(), key=lambda m: m.id)[:NUM_MOVES]  # same order as TemplateBot
    return pe.Pokemon(
        **_shared_fields(mon, form, is_resting),
        **_stat_fields(_own_stats(mon), mon.species),
        hp=mon.current_hp,
        maxhp=mon.max_hp,
        ability=_ability_name(mon.ability),
        base_ability=_ability_name(mon.base_ability),
        item=_item_name(mon.item),
        tera_type=_own_tera_type(mon),
        moves=[
            pe.Move(id=_checked("move", m.id), pp=m.current_pp,
                    disabled=usable_moves is not None and m.id not in usable_moves)
            for m in moves
        ],
    )


def _opponent_item(mon: Pokemon, guess: PokemonSet) -> str | None:
    return guess.item if mon.item == UNKNOWN_ITEM else mon.item


def _choice_lock(battle: AbstractBattle, role: str, item: str | None) -> str | None:
    """The only move a Choice item lets this side use, if it is locked in.

    The engine locks a Pokemon when it moves, so it doesn't know about earlier turns. Two
    different moves prove that a guessed Choice item is wrong.
    """
    moves = set(moves_since_entry(battle, role))
    return moves.pop() if item in CHOICE_ITEMS and len(moves) == 1 else None


def _shown_conditions(battle: AbstractBattle) -> dict[str, str]:
    """team key -> the last HP and status shown for it, e.g. "50/100 par".

    HP shown during an Illusion belongs to the Zoroark, so it is undone at the reveal.
    """
    shown: dict[str, str] = {}
    before_entry: dict[str, tuple[str, str | None]] = {}  # role -> (active key, earlier condition)
    for message in battle._replay_data:
        kind = message[1] if len(message) > 3 else ""
        if kind in ("switch", "drag"):
            key = team_key(message[2])
            before_entry[message[2][:2]] = (key, shown.get(key))
            shown[key] = message[4]
        elif kind in ("-damage", "-heal", "-sethp"):
            shown[team_key(message[2])] = message[3]
        elif kind == "replace" and message[2][:2] in before_entry:
            key, condition = before_entry[message[2][:2]]
            shown[key] = condition or FULL_HEALTH
    return shown


def _with_known_hp(mon: Pokemon, condition: str | None) -> Pokemon:
    """poke-env forgets a Pokemon's HP and status when a Zoroark posing as it is revealed."""
    if mon._current_hp is not None:
        return mon
    restored = copy.copy(mon)
    restored.set_hp_status(condition or FULL_HEALTH)
    return restored


def _opponent_moves(mon: Pokemon, guess: PokemonSet, lock: str | None,
                    blocked: Callable[[list[str]], set[str]] | None) -> list[pe.Move]:
    """Revealed moves first, then guessed ones until there are four.

    lock disables the others. blocked picks out the ones an effect like Taunt forbids.
    """
    revealed = list(mon.moves.values())[:NUM_MOVES]
    revealed_ids = {m.id for m in revealed}
    guessed = [name for name in guess.moves if name not in revealed_ids]
    known = [(m.id, m.current_pp) for m in revealed]
    known += [(name, DEFAULT_PP) for name in guessed[:NUM_MOVES - len(revealed)]]
    names = [_checked("move", name) for name, _ in known]
    unusable = blocked(names) if blocked else set()
    if lock in names:
        unusable = unusable | (set(names) - {lock})
    return [pe.Move(id=name, pp=pp, disabled=name in unusable)
            for name, pp in known]


def _convert_opponent_pokemon(mon: Pokemon, form: str, guess: PokemonSet,
                              lock: str | None = None,
                              blocked: Callable[[list[str]], set[str]] | None = None,
                              is_resting: bool = False) -> pe.Pokemon:
    """A revealed opposing Pokemon: what we've seen wins, the guess fills in the rest."""
    stats = compute_stats(mon.base_stats, mon.level, guess.evs, guess.ivs)
    # Showdown only gives their HP as a percentage. Never round a living Pokemon down to 0.
    hp = 0 if mon.current_hp == 0 else max(1, round(mon.current_hp_fraction * stats["hp"]))
    if hp and not mon.active and mon.ability is None and guess.ability == "regenerator":
        hp = min(stats["hp"], hp + stats["hp"] // 3)  # poke-env only heals a known Regenerator
    tera_type = mon.tera_type.name.lower() if mon.tera_type else guess.tera_type.lower()
    return pe.Pokemon(
        **_shared_fields(mon, form, is_resting),
        **_stat_fields(stats, mon.species),
        hp=hp,
        maxhp=stats["hp"],
        ability=_ability_name(mon.ability or guess.ability),
        base_ability=_ability_name(mon.base_ability or guess.ability),
        item=_item_name(_opponent_item(mon, guess)),
        evs=tuple(guess.evs),
        tera_type=tera_type,
        moves=_opponent_moves(mon, guess, lock, blocked),
    )


def _convert_unrevealed_pokemon(species: str, guess: PokemonSet) -> pe.Pokemon:
    """A Pokemon we haven't seen yet: a healthy, fully guessed one."""
    mon = Pokemon(gen=9, species=species)
    mon._level = guess.level  # poke-env has no public setter
    mon._current_hp = mon._max_hp = 100
    return _convert_opponent_pokemon(mon, species, guess)


# ----------------------------------------------------------------------- timers
def _turns_left(ticks: int, *, extended: bool = False) -> int:
    """Turns left after a number of end-of-turn ticks.

    Without knowing the item (extended), assume the normal length until the effect outlasts it.
    """
    length = EXTENDED_TURNS if extended or ticks >= NORMAL_TURNS else NORMAL_TURNS
    return max(1, length - ticks)


def _ticks_since(battle: AbstractBattle, is_start: Callable[[list[str]], bool]) -> int:
    """How many turns have ended since the last log message that matches is_start.

    Counting is more exact than poke-env's start turn, which is off by one for effects that
    start after the turn has ended (e.g. an ability on a replacement for a fainted Pokemon).
    """
    ticks = 0
    for message in battle._replay_data:
        if is_start(message):
            ticks = 0
        elif len(message) > 1 and message[1] == "upkeep":
            ticks += 1
    return ticks


# ------------------------------------------------------------------------ sides
def _screen_fields(battle: AbstractBattle, items: Mapping[str, str | None]) -> dict[str, dict]:
    """Role ("p1" / "p2") -> turns left for each screen on that side. items: team key -> item.

    A screen's length is fixed by what its setter held at the time, so "clay" stays None (use
    the setter's current item) until the log shows that item changing hands.
    """
    screens: dict[str, dict[str, dict]] = {"p1": {}, "p2": {}}
    mover = ""
    for message in battle._replay_data:
        kind = message[1] if len(message) > 1 else ""
        active = [screen for side in screens.values() for screen in side.values()]
        if kind == "move":
            mover = team_key(message[2])
        elif kind == "-sidestart":
            name = SCREEN_NAMES.get(SideCondition.from_showdown_message(message[3]))
            if name:
                screens[message[2][:2]][name] = {"ticks": 0, "setter": mover, "clay": None}
        elif kind == "-sideend":
            name = SCREEN_NAMES.get(SideCondition.from_showdown_message(message[3]))
            screens[message[2][:2]].pop(name, None)
        elif kind == "-swapsideconditions":  # Court Change
            screens = {"p1": screens["p2"], "p2": screens["p1"]}
        elif kind in ("-enditem", "-item"):
            key, is_clay = team_key(message[2]), to_id_str(message[3]) == LIGHT_CLAY
            for screen in (s for s in active if s["clay"] is None):
                if screen["setter"] == key and (kind == "-enditem" or is_clay):
                    screen["clay"] = is_clay and kind == "-enditem"  # lost it / only just got it
                elif is_clay and kind == "-item" and screen["setter"][:2] != key[:2]:
                    screen["clay"] = True  # the other side took it with Trick
        elif kind == "upkeep":
            for screen in active:
                screen["ticks"] += 1
    return {
        role: {
            name: _turns_left(s["ticks"], extended=(
                items.get(s["setter"]) == LIGHT_CLAY if s["clay"] is None else s["clay"]))
            for name, s in side.items()
        }
        for role, side in screens.items()
    }


def _toxic_count(battle: AbstractBattle, role: str) -> int:
    """Turns of Toxic damage the active Pokemon has taken since it came in.

    poke-env counts turn starts instead, which is off by one for Toxic Orb and replacements.
    """
    count = 0
    for message in battle._replay_data:
        kind = message[1] if len(message) > 1 else ""
        if kind == "upkeep":
            count += 1
        elif len(message) > 2 and message[2][:2] == role:
            if kind in ("switch", "drag"):
                count = 0
            elif kind == "-status" and message[3] == "tox":
                # Toxic Orb poisons after that turn's damage would have been dealt.
                count = -1 if "[from] item: Toxic Orb" in message else 0
    return min(max(count, 0), MAX_TOXIC_COUNT)


def _hazard_fields(conditions: Mapping[SideCondition, int]) -> dict[str, int]:
    # poke-env stores layers for stacking hazards, but the START TURN for the others.
    layers = {
        name: conditions[hazard] if hazard in STACKING_HAZARDS else 1
        for hazard, name in HAZARD_NAMES.items() if hazard in conditions
    }
    if "spikes" in layers:
        return layers | {"spikes": ENGINE_SPIKES[layers["spikes"]]}
    return layers


@dataclass(frozen=True)
class _Substitute:
    """A Substitute that is up right now."""
    creator: str           # team key of the Pokemon that made it, whose max HP sets its HP
    hits: int = 0          # hits it has survived
    passed: bool = False   # it now belongs to a Pokemon that switched in
    passing: bool = False  # made by Shed Tail, whose user hasn't switched out yet

    def health(self, creator_max_hp: int) -> int:
        """Showdown never says how much damage a Substitute took, only that it survived.

        So this is exact until the first hit, then the average if every hit pattern that
        leaves it standing is equally likely: 1/2 left after one hit, 1/3 after two, ...
        """
        return max(1, creator_max_hp // 4 // (self.hits + 1))


def _find_substitute(battle: AbstractBattle, role: str) -> _Substitute | None:
    """The Substitute on this player's side, read from the log.

    poke-env's effects aren't enough: it drops a Substitute passed on with Shed Tail.
    """
    current = None
    for message in battle._replay_data:
        if len(message) < 3 or message[2][:2] != role:
            continue
        kind, detail = message[1], message[3] if len(message) > 3 else ""
        is_substitute = detail in ("Substitute", "move: Substitute")
        if kind in ("switch", "drag"):
            is_passed = any(passer in part for part in message[4:]
                            for passer in SUBSTITUTE_PASSERS)
            keep = current is not None and is_passed
            current = replace(current, passed=True, passing=False) if keep else None
        elif kind == "faint" or (kind == "-end" and is_substitute):
            current = None
        elif kind == "-start" and is_substitute:
            current = _Substitute(creator=team_key(message[2]),
                                  passing="[from] move: Shed Tail" in message)
        elif kind == "-activate" and is_substitute and "[damage]" in message and current:
            current = replace(current, hits=current.hits + 1)
    return current


def _effect_fields(battle: AbstractBattle, role: str, active: Pokemon, active_index: int,
                   keys: list[str], team: list[pe.Pokemon]) -> dict:
    """The side fields for every temporary effect. keys are team's poke-env keys."""
    last_used = _last_used_move(active, active_index, team[active_index].moves)
    statuses, durations = volatile_statuses(battle, role, active, last_used)
    fields = {"last_used_move": last_used, "volatile_statuses": statuses,
              "volatile_status_durations": durations, **delayed_fields(battle, role, keys, team)}
    substitute = _find_substitute(battle, role)
    if substitute is None:
        return fields
    creator_index = active_index  # not the log's name, which is wrong during an Illusion
    if substitute.passed:
        if substitute.creator not in keys:
            raise ConversionError(f"unknown Substitute user {substitute.creator!r}")
        creator_index = keys.index(substitute.creator)
    return fields | {
        "volatile_statuses": statuses | {"substitute"},
        "substitute_health": substitute.health(team[creator_index].maxhp),
        "shed_tailing": substitute.passing,  # else the engine drops it on the switch
    }


def _last_used_move(active: Pokemon, active_index: int, moves: list[pe.Move]) -> str:
    """The engine needs this for moves like Fake Out and Encore."""
    if active.first_turn:
        return f"switch:{active_index}"
    last_id = active.last_move.id if active.last_move else None
    slot = next((i for i, move in enumerate(moves) if move.id == last_id), None)
    return "move:none" if slot is None else f"move:{slot}"


def _convert_side(team: list[pe.Pokemon], active: Pokemon, active_index: int,
                  conditions: Mapping[SideCondition, int], screens: Mapping[str, int],
                  effects: Mapping, toxic_count: int, *,
                  force_switch: bool = False, trapped: bool = False) -> pe.Side:
    return pe.Side(
        pokemon=team,
        active_index=str(active_index),
        side_conditions=pe.SideConditions(
            **_hazard_fields(conditions),
            **screens,
            toxic_count=toxic_count if active.status == Status.TOX else 0,
            protect=active.protect_counter,
        ),
        force_switch=force_switch,
        force_trapped=trapped,
        **{engine: active.boosts.get(stat, 0) for stat, engine in BOOST_NAMES.items()},
        **effects,
    )


def _index_of(mon: Pokemon | None, team: list[Pokemon], owner: str) -> int:
    index = next((i for i, other in enumerate(team) if other is mon), None)
    if index is None:
        raise ConversionError(f"{owner} has no active Pokemon")
    return index


def _team_forms(team: Mapping[str, Pokemon], forms: Mapping[str, str]) -> list[str]:
    return [forms.get(key, mon.species) for key, mon in team.items()][:TEAM_SIZE]


def _own_side(battle: AbstractBattle, forms: Mapping[str, str],
              screens: Mapping[str, int]) -> pe.Side:
    team = list(battle.team.values())[:TEAM_SIZE]
    active = battle.active_pokemon
    active_index = _index_of(active, team, "our side")
    usable = None if battle.force_switch else {m.id for m in battle.available_moves}
    resting = resting_pokemon(battle)
    converted = [
        _convert_own_pokemon(mon, form, usable if mon is active else None, key in resting)
        for key, mon, form in zip(battle.team, team, _team_forms(battle.team, forms))
    ]
    role = battle.player_role
    effects = _effect_fields(battle, role, active, active_index, list(battle.team), converted)
    screens = screens | timed_conditions(battle, battle.side_conditions)
    return _convert_side(converted, active, active_index, battle.side_conditions, screens,
                         effects, _toxic_count(battle, role),
                         force_switch=battle.force_switch, trapped=battle.trapped)


def _set_key(species: str, sets: Mapping[str, PokemonSet]) -> str:
    """The key in sets for a species, allowing for mid-battle form changes (Palafin-Hero)."""
    if species in sets:
        return species
    base = _base_species(species)
    key = next((name for name in sets if _base_species(name) == base), None)
    if key is None:
        raise ConversionError(f"no guessed set for revealed opponent {species!r}")
    return key


def _opponent_side(battle: AbstractBattle, forms: Mapping[str, str],
                   sets: Mapping[str, PokemonSet], screens: Mapping[str, int]) -> pe.Side:
    team = list(battle.opponent_team.values())[:TEAM_SIZE]
    active = battle.opponent_active_pokemon
    active_index = _index_of(active, team, "the opponent")

    keys = [_set_key(mon.species, sets) for mon in team]
    hidden = [species for species in sets if species not in keys][:TEAM_SIZE - len(team)]
    if len(team) + len(hidden) < TEAM_SIZE:
        # The engine would treat the empty slots as fainted Pokemon.
        raise ConversionError(
            f"only {len(team) + len(hidden)} of {TEAM_SIZE} opposing Pokemon given")

    role = battle.opponent_role
    lock = forced_move(battle, role, active) or _choice_lock(
        battle, role, _opponent_item(active, sets[keys[active_index]]))
    resting = resting_pokemon(battle)

    def blocked(moves: list[str]) -> set[str]:
        return blocked_moves(battle, role, active, moves)

    conditions = _shown_conditions(battle)
    converted = [
        _convert_opponent_pokemon(_with_known_hp(mon, conditions.get(name)), form, sets[key],
                                  lock if mon is active else None,
                                  blocked if mon is active else None, name in resting)
        for (name, mon), form, key in zip(
            battle.opponent_team.items(), _team_forms(battle.opponent_team, forms), keys)
    ]
    converted += [_convert_unrevealed_pokemon(species, sets[species]) for species in hidden]
    effects = _effect_fields(battle, role, active, active_index,
                             list(battle.opponent_team), converted)
    screens = screens | timed_conditions(battle, battle.opponent_side_conditions)
    return _convert_side(converted, active, active_index, battle.opponent_side_conditions, screens,
                         effects, _toxic_count(battle, role))


# ---------------------------------------------------------- weather and terrain
def _weather_upkeeps(battle: AbstractBattle) -> int:
    """How many end-of-turn ticks the current weather has been through.

    poke-env overwrites the weather's turn on every tick, so count the ticks in the raw log.
    """
    ticks = 0
    for message in battle._replay_data:
        if len(message) > 1 and message[1] == "-weather":
            ticks = ticks + 1 if "[upkeep]" in message else 0
    return ticks


def _convert_weather(battle: AbstractBattle) -> tuple[str, int]:
    """(engine weather name, turns left)."""
    weather = next(iter(battle.weather), None)
    if weather is None:
        return "none", 0
    if weather not in WEATHER_NAMES:
        raise ConversionError(f"unknown weather {weather}")
    if weather in ABILITY_WEATHER:
        return WEATHER_NAMES[weather], PERMANENT_WEATHER
    return WEATHER_NAMES[weather], _turns_left(_weather_upkeeps(battle))


def _convert_terrain(battle: AbstractBattle) -> tuple[str, int]:
    """(engine terrain name, turns left)."""
    terrain = next((field for field in battle.fields if field in TERRAIN_NAMES), None)
    if terrain is None:
        return "none", 0
    ticks = _ticks_since(battle, lambda message: (
        len(message) > 2 and message[1] == "-fieldstart"
        and Field.from_showdown_message(message[2]) == terrain))
    return TERRAIN_NAMES[terrain], _turns_left(ticks)


def _trick_room_turns(battle: AbstractBattle) -> int:
    """Turns left, 0 if it isn't up."""
    if Field.TRICK_ROOM not in battle.fields:
        return 0
    return _turns_left(_ticks_since(battle, lambda message: (
        len(message) > 2 and message[1] == "-fieldstart" and "Trick Room" in message[2])))


# ----------------------------------------------------------- special situations
def _is_disguised(battle: AbstractBattle) -> bool:
    """Whether our active Pokemon is under Illusion.

    The log then uses the disguise's name, so poke-env puts boosts and effects on the wrong one.
    """
    shown = next((team_key(message[2]) for message in reversed(battle._replay_data)
                  if len(message) > 3 and message[1] in ("switch", "drag", "replace")
                  and message[2][:2] == battle.player_role), None)
    disguise = battle.team.get(shown)
    return disguise is not None and disguise is not battle.active_pokemon


def opponent_yet_to_move(battle: AbstractBattle) -> bool:
    """Whether we're switching mid-turn (e.g. a fast U-turn) with their move still to come."""
    active = battle.active_pokemon
    if not battle.force_switch or active is None or not active.current_hp:
        return False
    for message in reversed(battle._replay_data):
        kind = message[1] if len(message) > 1 else ""
        if kind == "turn":
            return True
        if kind in ("move", "cant", "switch", "upkeep") and (
                kind == "upkeep" or message[2][:2] == battle.opponent_role):
            return False
    return False


# ------------------------------------------------------------------- public API
def unsupported_features(battle: AbstractBattle) -> list[str]:
    """Things in play that convert_state leaves out, so scores ignore them. Usually empty."""
    found = [f"field:{field.name}" for field in battle.fields
             if field not in TERRAIN_NAMES and field != Field.TRICK_ROOM]
    if _is_disguised(battle):
        found.append("ours:Illusion")
    sides = (
        ("ours", battle.active_pokemon, battle.side_conditions),
        ("theirs", battle.opponent_active_pokemon, battle.opponent_side_conditions),
    )
    for owner, active, conditions in sides:
        found += [f"{owner}:{c.name}" for c in conditions
                  if c not in HAZARD_NAMES and c not in SCREEN_NAMES and c not in TIMED_CONDITIONS]
        if active is None:
            continue
        found += [f"{owner}:{e.name}" for e in active.effects
                  if e not in CONVERTED_EFFECTS and (e.is_volatile_status or e in OTHER_EFFECTS)]
    if not battle.force_switch and battle.active_pokemon is not None:
        extra = {m.id for m in battle.available_moves} - set(battle.active_pokemon.moves)
        found += [f"ours:move {name}" for name in sorted(extra)]  # e.g. Struggle
    return found


def convert_state(battle: AbstractBattle, opponent_sets: Mapping[str, PokemonSet]) -> pe.State:
    """Build the poke-engine State for the current decision. See the module docstring."""
    weather, weather_turns = _convert_weather(battle)
    terrain, terrain_turns = _convert_terrain(battle)
    trick_room_turns = _trick_room_turns(battle)
    forms = _current_forms(battle)
    items = {key: mon.item for key, mon in battle.team.items()} | {
        key: _opponent_item(mon, opponent_sets[_set_key(mon.species, opponent_sets)])
        for key, mon in battle.opponent_team.items()
    }
    screens = _screen_fields(battle, items)
    return pe.State(
        side_one=_own_side(battle, forms, screens[battle.player_role]),
        side_two=_opponent_side(battle, forms, opponent_sets, screens[battle.opponent_role]),
        weather=weather,
        weather_turns_remaining=weather_turns,
        terrain=terrain,
        terrain_turns_remaining=terrain_turns,
        trick_room=trick_room_turns > 0,
        trick_room_turns_remaining=trick_room_turns,
    )


if __name__ == "__main__":
    from bot.inference.example_battle import example_battle
    from bot.training.expectimax.search import opponent_sets

    example = example_battle()
    converted = convert_state(example, opponent_sets(example))
    for owner, side in (("ours", converted.side_one), ("theirs", converted.side_two)):
        print(f"{owner}: " + ", ".join(f"{mon.id} {mon.hp}/{mon.maxhp}" for mon in side.pokemon))
    print("left out:", unsupported_features(example) or "nothing")

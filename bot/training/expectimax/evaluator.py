"""
Give a resulting position score

A Python copy of Poke-Engine's own evaluator, which its Python package doesn't expose:
https://github.com/pmariglia/poke-engine/blob/v0.0.48/src/genx/evaluate.rs

Positive means we (side one) are ahead, negative means the opponent is.
"""
from functools import lru_cache

from poke_engine import Pokemon, Side, State
from poke_env.battle import Move, MoveCategory

# Not in the Rust evaluator: makes winning beat any other position, and losing the worst
GAME_OVER = 10_000

ALIVE = 30
HP = 100
HAS_ITEM = 10
USED_TERA = -75

BURN = -25  # per physical move
STATUS = {"freeze": -40, "sleep": -25, "paralyze": -25, "toxic": -30, "poison": -10}
VOLATILES = {"leechseed": -30, "substitute": 40, "confusion": -20}

BOOSTS = {
    "attack_boost": 30,
    "defense_boost": 15,
    "special_attack_boost": 30,
    "special_defense_boost": 15,
    "speed_boost": 30,
}
# Each extra stage is worth less than the last. Index = number of stages.
BOOST_MULTIPLIER = (0, 1, 2, 2.5, 3, 3.15, 3.3)

STEALTH_ROCK = -10
SPIKES = -7
TOXIC_SPIKES = -7
STICKY_WEB = -25

# Multiplied by the turns left
SIDE_CONDITIONS = {
    "reflect": 20,
    "light_screen": 20,
    "aurora_veil": 40,
    "safeguard": 5,
    "tailwind": 7,
    "healing_wish": 30,
}

LIKES_BURN = {"guts", "marvelscale", "quickfeet"}
LIKES_POISON = {"guts", "marvelscale", "quickfeet", "toxicboost", "magicguard"}


@lru_cache(maxsize=None)
def is_physical(move_id: str) -> bool:
    if move_id == "none":
        return False
    return Move(move_id, gen=9).category is MoveCategory.PHYSICAL


def is_grounded(mon: Pokemon) -> bool:
    item = mon.item.lower()
    if item == "ironball":
        return True
    types = (mon.tera_type,) if mon.terastallized else mon.types
    return not ("flying" in {t.lower() for t in types}
                or mon.ability.lower() in {"levitate", "eelevate"}
                or item == "airballoon")


def burn_score(mon: Pokemon) -> float:
    if mon.ability.lower() in LIKES_BURN:
        return -2 * BURN
    physical_moves = sum(is_physical(move.id.lower()) for move in mon.moves)
    if mon.special_attack > mon.attack:
        physical_moves /= 2  # burn hurts special attackers less
    return physical_moves * BURN


def status_score(mon: Pokemon) -> float:
    status = mon.status.lower()
    ability = mon.ability.lower()
    if status == "burn":
        return burn_score(mon)
    if status in {"poison", "toxic"}:
        if ability == "poisonheal":
            return 15
        if ability in LIKES_POISON:
            return 10
    return STATUS.get(status, 0)


def pokemon_score(mon: Pokemon) -> float:
    score = HP * mon.hp / mon.maxhp + status_score(mon)
    if mon.item.lower() != "none":
        score += HAS_ITEM
    # Never below 0, or keeping a weak Pokemon alive would look bad for its owner
    return max(score, 0) + ALIVE


def hazard_score(mon: Pokemon, conditions) -> float:
    """What the hazards on its own side cost this Pokemon."""
    if mon.item.lower() == "heavydutyboots":
        return 0
    grounded = is_grounded(mon)
    score = 0
    if mon.ability.lower() != "magicguard":
        score += conditions.stealth_rock * STEALTH_ROCK
        if grounded:
            score += conditions.spikes * SPIKES + conditions.toxic_spikes * TOXIC_SPIKES
    if grounded:
        score += conditions.sticky_web * STICKY_WEB
    return score


def boost_score(side: Side) -> float:
    score = 0
    for name, points in BOOSTS.items():
        stages = getattr(side, name)
        multiplier = BOOST_MULTIPLIER[abs(stages)]
        score += points * (multiplier if stages >= 0 else -multiplier)
    return score


def side_score(side: Side) -> float:
    """Everything one side has going for it."""
    team = side.pokemon
    conditions = side.side_conditions
    score = sum(getattr(conditions, name) * points for name, points in SIDE_CONDITIONS.items())

    for mon in team:
        if mon.hp > 0:
            score += pokemon_score(mon) + hazard_score(mon, conditions)

    # Boosts and volatiles only belong to the active Pokemon
    if team[int(side.active_index)].hp > 0:
        volatiles = {name.lower() for name in side.volatile_statuses}
        score += sum(points for name, points in VOLATILES.items() if name in volatiles)
        score += boost_score(side)

    if any(mon.terastallized for mon in team):
        score += USED_TERA
    return score


def winner(state: State) -> int:
    """1 if we won, -1 if we lost, 0 if the battle is still going."""
    if all(mon.hp <= 0 for mon in state.side_one.pokemon):
        return -1
    if all(mon.hp <= 0 for mon in state.side_two.pokemon):
        return 1
    return 0


def evaluate(state: State) -> float:
    return side_score(state.side_one) - side_score(state.side_two) + GAME_OVER * winner(state)


if __name__ == "__main__":
    from poke_engine import Move as EngineMove

    def example_mon(name: str, hp: int) -> Pokemon:
        return Pokemon(id=name, hp=hp, maxhp=300, moves=[EngineMove(id="tackle")])

    fainted = [Pokemon.create_fainted() for _ in range(5)]
    healthy = Side(pokemon=[example_mon("charizard", 300)] + fainted)
    hurt = Side(pokemon=[example_mon("garchomp", 150)] + fainted)
    print("even    ", evaluate(State(side_one=healthy, side_two=healthy)))
    print("ahead   ", evaluate(State(side_one=healthy, side_two=hurt)))
    print("behind  ", evaluate(State(side_one=hurt, side_two=healthy)))

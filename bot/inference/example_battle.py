"""One small hand-made battle, so any bot can be tried without a Showdown server."""
import logging

from poke_env.battle import Battle, Pokemon

OUR_TEAM = {
    "garchomp": ("swordsdance", "earthquake", "stoneedge"),
    "pikachu": ("thunderbolt",),
    "gyarados": ("waterfall",),
}
OUR_STATS = {"hp": 250, "atk": 200, "def": 200, "spa": 200, "spd": 200, "spe": 200}


def example_battle() -> Battle:
    """Our Garchomp, with Pikachu and Gyarados behind it, against Tyranitar.

    Every move, switch and Tera is legal. Each call returns a new battle.
    """
    battle = Battle("battle-example", "tester", logging.getLogger("example"), gen=9)
    battle._player_role = "p1"
    battle._team = {f"p1: {name.title()}": _our_pokemon(name, moves)
                    for name, moves in OUR_TEAM.items()}
    active, *bench = battle._team.values()
    active._active = True
    battle._available_moves = list(active.moves.values())
    battle._available_switches = bench
    battle._can_tera = True
    battle._turn = 1

    theirs = Pokemon(gen=9, species="tyranitar")
    theirs._active, theirs._level = True, 80
    theirs._current_hp, theirs._max_hp = 100, 100
    battle._opponent_team = {"p2: Tyranitar": theirs}
    return battle


def _our_pokemon(name: str, moves: tuple[str, ...]) -> Pokemon:
    mon = Pokemon(gen=9, species=name)
    mon._level, mon._current_hp, mon._max_hp = 80, 250, 250
    mon._stats = dict(OUR_STATS)
    mon._ability = mon.possible_abilities[0]
    mon._item = None
    for move in moves:
        mon._add_move(move)
    return mon


if __name__ == "__main__":
    print("legal choices:", ", ".join(str(order) for order in example_battle().valid_orders))

"""
Count every set Showdown's random battle generator gives each Pokemon.

    python bot/training/train.py expectimax                # 10,000 games
    python bot/training/train.py expectimax --games 500

Running this file directly only does a quick check and saves nothing.

No battles are played: a game's sets are decided when its two teams are generated, so this
only generates the teams. Needs Node and the built Showdown submodule, not a running server.

Writes data/random_battle_sets.json, most common set first:

    {"charizard": [{"count": 41, "level": 84, "moves": [...], "ability": "...", "item": "...",
                    "tera_type": "...", "evs": [...], "ivs": [...]}, ...],
     "ferrothorn": [...]}

Apart from "count", the fields match convert.PokemonSet.
"""
import argparse
import json
import subprocess
import sys
from collections import Counter
from collections.abc import Iterable, Iterator
from pathlib import Path

from tqdm import tqdm

if not __package__:  # running this file directly
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from bot.training.common.paths import REPO_ROOT
from bot.training.expectimax.opponent_model import SETS_PATH

SHOWDOWN_DIR = REPO_ROOT / "showdown-server" / "pokemon-showdown"
BATTLE_FORMAT = "gen9randombattle"
NUM_GAMES = 10_000
TEAMS_PER_GAME = 2
STAT_ORDER = ("hp", "atk", "def", "spa", "spd", "spe")

# Prints one team per line as JSON. Arguments: format, number of teams.
GENERATE_TEAMS_JS = """
const {Teams, toID} = require('./dist/sim');
const [format, count] = process.argv.slice(1);
for (let i = 0; i < Number(count); i++) {
    console.log(JSON.stringify(Teams.generate(format).map(mon => ({
        ...mon, species: toID(mon.species), ability: toID(mon.ability),
        item: toID(mon.item), moves: mon.moves.map(toID),
    }))));
}
"""

SetKey = tuple  # a set's values in SET_FIELDS order, hashable so it can be counted
SET_FIELDS = ("level", "moves", "ability", "item", "tera_type", "evs", "ivs")


def generate_teams(count: int) -> Iterator[list[dict]]:
    """Yield random battle teams from Showdown's own generator."""
    command = ["node", "-e", GENERATE_TEAMS_JS, BATTLE_FORMAT, str(count)]
    with subprocess.Popen(command, cwd=SHOWDOWN_DIR, stdout=subprocess.PIPE,
                          text=True, encoding="utf-8") as process:
        for line in process.stdout:
            yield json.loads(line)
    if process.returncode != 0:
        raise RuntimeError(f"Showdown's team generator failed (exit code {process.returncode})")


def set_key(mon: dict) -> SetKey:
    """The parts of a generated Pokemon that make up its set. Move order doesn't matter."""
    return (
        mon["level"], tuple(sorted(mon["moves"])), mon["ability"], mon["item"] or None,
        mon["teraType"].lower(),
        tuple(mon["evs"][stat] for stat in STAT_ORDER),
        tuple(mon["ivs"][stat] for stat in STAT_ORDER),
    )


def count_sets(teams: Iterable[list[dict]]) -> dict[str, list[dict]]:
    """Species -> its different sets with how often each came up, most common first."""
    counts: dict[str, Counter[SetKey]] = {}
    for team in teams:
        for mon in team:
            counts.setdefault(mon["species"], Counter())[set_key(mon)] += 1
    return {
        species: [{"count": n, **dict(zip(SET_FIELDS, key))} for key, n in sets.most_common()]
        for species, sets in sorted(counts.items())
    }


def save_sets(sets: dict[str, list[dict]], path: Path = SETS_PATH) -> None:
    """One set per line, so the file stays readable. Written to a temp file first."""
    species_blocks = [
        f"{json.dumps(species)}: [\n" + ",\n".join(f"  {json.dumps(s)}" for s in entries) + "\n]"
        for species, entries in sets.items()
    ]
    temporary = path.with_suffix(".tmp")
    temporary.write_text("{\n" + ",\n".join(species_blocks) + "\n}\n", encoding="utf-8")
    temporary.replace(path)


def positive_int(text: str) -> int:
    number = int(text)
    if number <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return number


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--games", type=positive_int, default=NUM_GAMES, help="games' worth of teams")


def run(args: argparse.Namespace) -> None:
    team_count = args.games * TEAMS_PER_GAME
    sets = count_sets(tqdm(generate_teams(team_count), total=team_count, unit="team"))
    save_sets(sets)
    print(f"{len(sets)} Pokemon, {sum(map(len, sets.values()))} different sets -> {SETS_PATH}")


if __name__ == "__main__":
    # Quick check: the sets of a few games. Needs Node, saves nothing.
    example = count_sets(generate_teams(5 * TEAMS_PER_GAME))
    print(f"{len(example)} Pokemon in 5 games, for example:", *list(example.items())[:1])

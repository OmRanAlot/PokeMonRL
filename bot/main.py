"""bot/main.py

Entry point for self-play evaluation.

Usage
-----
    python -m bot.main [OPTIONS]
    python -m bot.main help

Options
-------
    -n  <int>    Number of games to play (default: 100).
    -o  <dir>    Output directory (default: data/battlesEval).
                 Must be a directory path (no extension on the last component).
                 Created automatically if it does not exist.
    -f  <name>   Output file stem, no extension and no directory separators
                 (default: battle_eval).
                 Produces <dir>/<name>.csv and <dir>/<name>.json.

Examples
--------
    python -m bot.main
    python -m bot.main -n 50
    python -m bot.main -n 200 -o results -f run1
    python -m bot.main help
"""

import asyncio
import csv
import logging
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from poke_env import AccountConfiguration, LocalhostServerConfiguration
from poke_env.player import Player
from tqdm import tqdm

from .inference.InitalBCAgent import Eevee
from .inference.hueristics import RandomPlayerYo, SuperEffective, WeakestPlayer, SetUp
from .eval.battle_stats import parse_battle, write_results

logging.basicConfig(level=logging.WARNING)

BATTLE_EVAL_DIR = Path(__file__).resolve().parents[1] / "data" / "battlesEval"

# ---------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------
DEFAULT_N = 100
DEFAULT_OUT_DIR = BATTLE_EVAL_DIR
DEFAULT_FILE_STEM = "battle_eval"

# ---------------------------------------------------------------------------
# CLI helpers
# ---------------------------------------------------------------------------

HELP_TEXT = """\
pokemon-rl battle evaluator
============================

Usage:
    python -m bot.main [OPTIONS]
    python -m bot.main help

Options:
    -n  <int>    Number of games to play.
                 Must be a positive integer.
                 Default: {default_n}

    -o  <dir>    Output directory for the CSV and JSON files.
                 The last path component must NOT have a file extension
                 (e.g. 'data/battlesEval' is valid, 'data/out.csv' is not).
                 The directory is created automatically if it does not exist.
                 Default: {default_o}

    -f  <name>   File stem (no directory separators, no extension).
                 Produces <dir>/<name>.csv and <dir>/<name>.json.
                 Must not contain '/', '\\', or '.'.
                 Default: {default_f}
    -b  <string>  String of digits indicating which bots to test against.
                 1 -> random
                    2 -> super effective
                    3 -> weakest
                    4 -> set up
                    5 -> Eevee
                    For example, -b 11223344 means 2 random, 2 super effective,
                    2 weakest, 2 set up.
Commands:
    help         Print this help text and exit without starting any battles.

Examples:
    python -m bot.main
    python -m bot.main -n 50
    python -m bot.main -n 200 -o results -f run1
    python -m bot.main help
""".format(
    default_n=DEFAULT_N,
    default_o=str(DEFAULT_OUT_DIR),
    default_f=DEFAULT_FILE_STEM,
)



def _parse_args(argv: list[str]) -> tuple[int, Path, str, list[int]]:
    """Parse argv into (n_games, out_dir, file_stem).

    Raises SystemExit with a message on bad input.
    """
    args = argv[1:]  # strip program name

    if args and args[0] == "help":
        print(HELP_TEXT)
        raise SystemExit(0)

    n_games = DEFAULT_N
    out_dir = DEFAULT_OUT_DIR
    file_stem = DEFAULT_FILE_STEM
    bot_types = [5]  # default to Eevee player
    i = 0
    while i < len(args):
        flag = args[i]
        if flag == "-n":
            if i + 1 >= len(args):
                _exit_error("-n requires a value.")
            val = args[i + 1]
            try:
                n_games = int(val)
            except ValueError:
                _exit_error(f"-n must be a positive integer, got: {val!r}")
            if n_games <= 0:
                _exit_error(f"-n must be a positive integer, got: {val!r}")
            i += 2
        elif flag == "-o":
            if i + 1 >= len(args):
                _exit_error("-o requires a value.")
            raw = args[i + 1]
            path = Path(raw)
            # Reject if the last component has an extension (looks like a file)
            if path.suffix:
                _exit_error(
                    f"-o must be a directory path with no file extension, "
                    f"got: {raw!r}  (hint: remove the extension)"
                )
            # Reject if it already exists as a file
            if path.exists() and path.is_file():
                _exit_error(
                    f"-o points to an existing file, not a directory: {raw!r}"
                )
            out_dir = path
            i += 2
        elif flag == "-f":
            if i + 1 >= len(args):
                _exit_error("-f requires a value.")
            val = args[i + 1]
            if "/" in val or "\\" in val or "." in val:
                _exit_error(
                    f"-f must be a plain file stem with no directory separators "
                    f"and no extension, got: {val!r}"
                )
            file_stem = val
            i += 2
        elif flag == "-b": # for what bots to test against
            # use multiple a string of one number to indicate which bot to test against
            # 1 -> random
            # 2 -> super effective
            # 3 -> weakest
            # 4 -> set up
            # 5 -> Eevee
            # 11223344 -> 2 random, 2 super effective, 2 weakest, 2 set up
            if i + 1 >= len(args):
                _exit_error("-b requires a value.")
            val = args[i + 1]
            if not val.isdigit():
                _exit_error(f"-b must be a string of digits, got: {val!r}")
            for c in val:
                if c not in "12345":
                    _exit_error(f"-b must be a string of digits 1-5, got: {val!r}")
            i += 2
            bot_types = [int(c) for c in val]

        else:
            _exit_error(f"Unknown argument: {flag!r}  (run 'python -m bot.main help' for usage)")

    return n_games, out_dir, file_stem, bot_types


def _exit_error(msg: str) -> None:
    print(f"Error: {msg}", file=sys.stderr)
    raise SystemExit(1)


# ---------------------------------------------------------------------------
# Main battle loop
# ---------------------------------------------------------------------------

def _create_eval_player(bot_class: type[Player]) -> Player:
    # Reusing a username lets Showdown reconnect it to unfinished battles.
    return bot_class(
        account_configuration=AccountConfiguration.generate(bot_class.__name__, rand=True),
        battle_format="gen9randombattle",
        server_configuration=LocalhostServerConfiguration,
    )


async def two_player_battle(n: int = DEFAULT_N, bot1_type: int = 5, bot2_type: int = 5):
    """Run n self-play games and return both player objects."""
    player1 = _create_eval_player(Eevee)
    player2 = _create_eval_player(Eevee)
    for _ in range(n):
        await player1.battle_against(player2, n_battles=1)
    return player1, player2

async def play_pairing(n: int = DEFAULT_N, bot_class=Eevee):
    with tqdm(
        total=n,
        desc=f"Eevee vs {bot_class.__name__}",
        unit="battle",
        dynamic_ncols=True,
        colour="cyan",
    ) as progress:
        player1 = _create_eval_player(Eevee)
        player2 = _create_eval_player(bot_class)
        # print(f"Starting pairing: Eevee vs {bot_class.__name__}", flush=False)
        # Wait for each battle to finish before sending the next challenge.
        for _ in range(n):
            # print(f"Starting battle {_+1}/{n}", flush=True)
            await player1.battle_against(player2, n_battles=1)
            # print(f"Finished battle {_+1}/{n}", flush=True)
            progress.update()
    return player1, player2

def run(n: int, out_dir: Path, file_stem: str, bot_types: list) -> None:
    """Play n games and write stats files."""
    out_dir.mkdir(parents=True, exist_ok=True)
    out_csv = out_dir / f"{file_stem}.csv"

    bot_names = {
        1: RandomPlayerYo,
        2: SuperEffective,
        3: WeakestPlayer,
        4: SetUp,
        5: Eevee
    }

    print(f"Playing {n} games per pairing with bots: "
          f"{', '.join(bot_names[bot].__name__ for bot in bot_types)}", flush=True)
    rows = []
    for bot_type in bot_types:
        bot_class = bot_names[bot_type]
        start = time.time()
        print(f"\n=== Pairing: Eevee vs {bot_class.__name__} ===", flush=True)
        player1, player2 = asyncio.run(play_pairing(n=n, bot_class=bot_class))
        print(f"Finished pairing: Eevee vs {bot_class.__name__}", flush=True)
        elapsed = time.time() - start

        print(f"Finished {player1.n_finished_battles} games in {elapsed:.1f}s")
        print(f"  Player 1 ({player1.username}): "
            f"{player1.n_won_battles}W / {player1.n_lost_battles}L / {player1.n_tied_battles}T  "
            f"({player1.win_rate:.1%})")
        print(f"  Player 2 ({player2.username}): "
            f"{player2.n_won_battles}W / {player2.n_lost_battles}L / {player2.n_tied_battles}T  "
            f"({player2.win_rate:.1%})")

        # Build per-game rows
        opponent_decisions = getattr(player2, "policy_decisions", {})

        # player1.battles is keyed by battle_tag; player1 is always the perspective holder
        for battle_tag, battle in player1.battles.items():
            if not battle.finished:
                continue
            p1_decisions = player1.policy_decisions.get(battle_tag, [])
            p2_decisions = opponent_decisions.get(battle_tag, [])
            row = parse_battle(
                battle=battle,
                p1_username=player1.username,
                p2_username=player2.username,
                p1_decisions=p1_decisions,
                p2_decisions=p2_decisions,
            )
            row["player1_class"] = Eevee.__name__
            row["player2_class"] = bot_class.__name__
            rows.append(row)

    if rows:
        fieldnames = list(rows[0].keys())
        with out_csv.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        print(f"\nResults written to:\n  CSV : {out_csv}")
    else:
        print("No finished battles to record.")


def dump_battle_state(battle):
    print(f"=== Turn {battle.turn} ===")

    print("\n--- Your team ---")
    for mon in battle.team.values():
        print(f"{mon.species}: {mon.current_hp_fraction*100:.0f}% HP, "
              f"status={mon.status}, boosts={mon.boosts}, "
              f"moves={[m.id for m in mon.moves.values()]},"
              f"item={mon.item}, ability={mon.ability},"
              f"EVs: {mon.evs}")

    print("\n--- Opponent's known team ---")
    for mon in battle.opponent_team.values():
        print(f"{mon.species}: {mon.current_hp_fraction*100:.0f}% HP, "
              f"status={mon.status}, revealed_moves={[m.id for m in mon.moves.values()]}, "
              f"item={mon.item}, ability={mon.ability},"
              f"EVs: {mon.evs}, IVs: {mon.ivs},")

    print("\n--- Active Pokémon ---")
    print(f"You: {battle.active_pokemon.species}")
    print(f"Opponent: {battle.opponent_active_pokemon.species}")

    print("\n--- Available actions ---")
    print(f"Moves: {[m.id for m in battle.available_moves]}")
    print(f"Switches: {[s.species for s in battle.available_switches]}")

    print("\n--- Field state ---")
    print(f"Weather: {battle.weather}")
    print(f"Fields (terrain/trick room/etc): {battle.fields}")
    print(f"Your side conditions: {battle.side_conditions}")
    print(f"Opponent side conditions: {battle.opponent_side_conditions}")


if __name__ == "__main__":
    n, out_dir, file_stem, bot_types = _parse_args(sys.argv)
    run(n, out_dir, file_stem, bot_types)

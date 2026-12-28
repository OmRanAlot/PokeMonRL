"""Play the bots: against each other, or against you on the local Showdown server.

    python bot/main.py list
    python bot/main.py battle --bot search --vs super-effective eevee -n 20
    python bot/main.py host --bot search

`python bot/main.py help` prints every option. The bots are listed in bot/inference/registry.py.
"""
import argparse
import logging
import sys
import typing
from pathlib import Path

if not __package__:  # running this file directly
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bot.inference.registry import BOTS, bot_table, get_spec
from bot.inference.runner import run_battles, run_host
from bot.training.common.paths import BATTLE_EVAL_DIR

logging.basicConfig(level=logging.WARNING)

DEFAULT_BOT = "eevee"
DEFAULT_N = 100
DEFAULT_OUT_DIR = BATTLE_EVAL_DIR
DEFAULT_FILE_STEM = "battle_eval"
# The older way to choose opponents: -b 1123 means random twice, super-effective, weakest.
BOT_DIGITS = {"1": "random", "2": "super-effective", "3": "weakest", "4": "setup", "5": "eevee"}


# ------------------------------------------------------------ checking what was typed
def bot_name(text: str) -> str:
    try:
        return get_spec(text).name
    except ValueError as error:
        raise argparse.ArgumentTypeError(str(error)) from error


def bot_digits(text: str) -> list[str]:
    if not text or any(digit not in BOT_DIGITS for digit in text):
        raise argparse.ArgumentTypeError(f"must be a string of digits 1-5, got: {text!r}")
    return [BOT_DIGITS[digit] for digit in text]


def positive_int(text: str) -> int:
    try:
        number = int(text)
    except ValueError:
        number = 0
    if number <= 0:
        raise argparse.ArgumentTypeError(f"must be a positive integer, got: {text!r}")
    return number


def output_dir(text: str) -> Path:
    path = Path(text)
    if path.suffix:  # looks like a file
        raise argparse.ArgumentTypeError(
            f"must be a directory path with no file extension, got: {text!r}")
    if path.is_file():
        raise argparse.ArgumentTypeError(f"points to an existing file, not a directory: {text!r}")
    return path


def file_stem(text: str) -> str:
    if any(character in text for character in "/\\."):
        raise argparse.ArgumentTypeError(
            f"must be a plain name with no directory separators and no extension, got: {text!r}")
    return text


def checkpoint_file(text: str) -> Path:
    path = Path(text)
    if not path.is_file():
        raise argparse.ArgumentTypeError(f"no such file: {text!r}")
    return path


# ------------------------------------------------------------ the command line
class Parser(argparse.ArgumentParser):
    def error(self, message: str) -> typing.NoReturn:
        self.exit(1, f"Error: {message}  (run 'python bot/main.py help' for usage)\n")


def build_parser() -> tuple[Parser, dict[str, Parser]]:
    """The parser, and the parser of each command."""
    shared = argparse.ArgumentParser(add_help=False)
    shared.add_argument("--bot", type=bot_name, default=DEFAULT_BOT, metavar="NAME",
                        help=f"the bot that plays (default: {DEFAULT_BOT})")
    shared.add_argument("--show", action="store_true",
                        help="search: print the score of every action, every turn")
    shared.add_argument("--no-tera", action="store_true", help="search: never use Tera")
    shared.add_argument("--checkpoint", type=checkpoint_file, metavar="FILE",
                        help="espeon: a latest.pt or update_XXXX.pt; eevee: a policy .pt")

    parser = Parser(prog="python bot/main.py", allow_abbrev=False,
                    description="Play the bots against each other, or against you.",
                    epilog="With no command, it runs battle.")
    commands = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")
    commands.add_parser("list", help="show every bot")
    commands.add_parser("help", help="show every option of every command")

    battle = commands.add_parser("battle", parents=[shared], allow_abbrev=False,
                                 help="play bots against each other and write a CSV")
    opponents = battle.add_mutually_exclusive_group()
    opponents.add_argument("--vs", type=bot_name, nargs="+", default=[DEFAULT_BOT], metavar="NAME",
                           help=f"one or more opponents (default: {DEFAULT_BOT})")
    opponents.add_argument("-b", dest="vs", type=bot_digits, metavar="DIGITS",
                           help="older way to write --vs, one digit per opponent: "
                           + ", ".join(f"{digit} {name}" for digit, name in BOT_DIGITS.items()))
    battle.add_argument("-n", type=positive_int, default=DEFAULT_N, metavar="GAMES",
                        help=f"games against each opponent (default: {DEFAULT_N})")
    battle.add_argument("-o", type=output_dir, default=DEFAULT_OUT_DIR, metavar="DIR",
                        help="output directory, created if needed (default: data/battlesEval)")
    battle.add_argument("-f", type=file_stem, default=DEFAULT_FILE_STEM, metavar="NAME",
                        help=f"output file name without .csv (default: {DEFAULT_FILE_STEM})")
    battle.add_argument("--concurrent", type=positive_int, default=1, metavar="N",
                        help="games to play at the same time (default: 1; always 1 with --show)")

    host = commands.add_parser("host", parents=[shared], allow_abbrev=False,
                               help="let a human challenge the bot in the browser")
    host.add_argument("--games", type=positive_int, metavar="N",
                      help="stop after N games (default: keep going until Ctrl+C)")
    return parser, {"battle": battle, "host": host}


def parse_args(argv: list[str]) -> argparse.Namespace:
    """Parse the command line and share out the bot options (args.bot_options, args.vs_options)."""
    parser, commands = build_parser()
    if not argv or (argv[0].startswith("-") and argv[0] not in ("-h", "--help")):
        argv = ["battle", *argv]
    args = parser.parse_args(argv)
    if args.command == "help":
        print("\n".join(p.format_help() for p in (parser, *commands.values())))
        raise SystemExit(0)
    if args.command in commands:
        try:
            args.bot_options, args.vs_options = share_options(args)
        except ValueError as error:
            parser.error(str(error))
    if args.command == "battle" and args.show:
        args.concurrent = 1  # or the printed turns get mixed up
    return args


def share_options(args: argparse.Namespace) -> tuple[dict, dict[str, dict]]:
    """Give each option to --bot if it takes it, otherwise to the opponents that do.

    Returns the bot's options, and opponent name -> its options.
    """
    given = {}  # flag -> the value, under each name a bot may know it by
    if args.show:
        given["--show"] = {"show": True}
    if args.no_tera:
        given["--no-tera"] = {"search_tera": False}
    if args.checkpoint:
        given["--checkpoint"] = {"checkpoint": args.checkpoint, "policy_path": args.checkpoint}

    def accepted(name: str, values: dict) -> dict:
        return {option: value for option, value in values.items() if option in BOTS[name].options}

    opponents = dict.fromkeys(getattr(args, "vs", []))  # each name once
    bot_options: dict = {}
    vs_options: dict[str, dict] = {name: {} for name in opponents}
    for flag, values in given.items():
        if accepted(args.bot, values):
            bot_options.update(accepted(args.bot, values))
            continue
        if not any(accepted(name, values) for name in opponents):
            raise ValueError(f"{flag} doesn't work with {' or '.join(dict.fromkeys([args.bot, *opponents]))}")
        for name in opponents:
            vs_options[name].update(accepted(name, values))
    return bot_options, vs_options


def main(argv: list[str] | None = None) -> None:
    args = parse_args(sys.argv[1:] if argv is None else argv)
    if args.command == "list":
        print(bot_table())
    elif args.command == "host":
        run_host(args.bot, args.games, args.bot_options)
    else:
        run_battles(args.bot, args.vs, args.n, args.o / f"{args.f}.csv", args.concurrent,
                    args.bot_options, args.vs_options)


if __name__ == "__main__":
    main()

"""Train any model. This is the one file to run.

    python bot/training/train.py bc                             # Eevee: behavior cloning
    python bot/training/train.py ppo --updates 50 --games 100   # Espeon: PPO, needs a local Showdown server
    python bot/training/train.py expectimax --games 10000       # SearchBot: its table of random-battle sets
    python bot/training/train.py ppo --help                     # every setting of one model

Bot names work too (eevee, espeon, search), and so does: python -m bot.training.train bc
"""
import argparse
import sys
import typing
from importlib import import_module
from multiprocessing import freeze_support
from pathlib import Path

if not __package__:  # running this file directly
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


class Trainer(typing.NamedTuple):
    module: str  # has add_arguments(parser) and run(args)
    aliases: tuple[str, ...]
    help: str


TRAINERS = {
    "bc": Trainer("bot.training.behavior_cloning.trainer", ("eevee",),
                  "Eevee: copy human moves (behavior cloning)"),
    "ppo": Trainer("bot.training.ppo.trainer", ("espeon",),
                   "Espeon: improve Eevee's policy by playing (needs a local Showdown server on :8000)"),
    "expectimax": Trainer("bot.training.expectimax.get_stats", ("search",),
                          "SearchBot: has no network to train, so this rebuilds the table of "
                          "random-battle sets it relies on (needs Node, not a running server)"),
}


def parse_args(argv: list[str]) -> tuple[argparse.ArgumentParser, argparse.Namespace]:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    models = parser.add_subparsers(dest="model", metavar="model")
    for name, trainer in TRAINERS.items():
        model_parser = models.add_parser(name, aliases=trainer.aliases, help=trainer.help, description=trainer.help)
        # Only import the trainer that was asked for: they load torch and poke-env, which is slow.
        if argv and argv[0] in (name, *trainer.aliases):
            module = import_module(trainer.module)
            module.add_arguments(model_parser)
            model_parser.set_defaults(run=module.run)
    return parser, parser.parse_args(argv)


def main() -> None:
    parser, args = parse_args(sys.argv[1:])
    if args.model is None:
        parser.print_help()
        return
    args.run(args)


if __name__ == "__main__":
    freeze_support()
    main()

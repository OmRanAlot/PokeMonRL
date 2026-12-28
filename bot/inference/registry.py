"""Every bot you can play, by the short name used on the command line.

To add a bot: put its class in its own file in bot/inference/bots/, then add one line to BOTS.
"""
import importlib
import pickle
import sys
import typing
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from poke_env.player import Player

if not __package__:  # running this file directly
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from bot.training.common.players import make_player


@dataclass(frozen=True)
class BotSpec:
    name: str
    module: str  # file in bot/inference/bots/, only imported when the bot is used
    class_name: str
    description: str
    options: tuple[str, ...] = ()  # extra options create_bot accepts for this bot
    # Turns those options into the arguments of the class, for bots where they differ.
    prepare: Callable[[dict], dict] | None = None

    def load_class(self) -> type[Player]:
        return getattr(importlib.import_module(f"bot.inference.bots.{self.module}"), self.class_name)


# What torch.load raises for a file that torch.save didn't write.
NOT_A_CHECKPOINT = (pickle.UnpicklingError, EOFError)


def _check_policy(options: dict) -> dict:
    path = options.get("policy_path")
    if path is not None:
        import torch  # slow import, only needed here

        try:
            is_policy = "state_dict" in torch.load(path, map_location="cpu", weights_only=True)
        except NOT_A_CHECKPOINT:
            is_policy = False
        if not is_policy:
            raise ValueError(f"{path} isn't a policy file. Use best_bc_policy.pt or an "
                             "espeon_actor_XXXX.pt; latest.pt and update_XXXX.pt are for espeon")
    return options


def _load_espeon(options: dict) -> dict:
    from bot.training.common.checkpoints import load_actor_critic  # slow import: needs torch

    path = options.get("checkpoint")
    try:
        return {"actor_critic": load_actor_critic(path)}
    except (KeyError, *NOT_A_CHECKPOINT) as error:
        raise ValueError(f"{path} has no actor-critic in it. Use a latest.pt or update_XXXX.pt; "
                         "espeon_actor_XXXX.pt files are for eevee") from error


_SPECS = (
    BotSpec("eevee", "eevee", "Eevee",
            "behavior cloning: copies human players", ("policy_path",), _check_policy),
    # SnapshotBot and not the Espeon class: Espeon saves every turn for training and never stops growing.
    BotSpec("espeon", "snapshot_bot", "SnapshotBot",
            "PPO: Eevee improved by self-play (newest run by default)", ("checkpoint",), _load_espeon),
    BotSpec("search", "search_bot", "SearchBot",
            "one-turn expectimax search, no neural network", ("show", "search_tera")),
    BotSpec("random", "random_bot", "RandomPlayerYo", "any legal action"),
    BotSpec("max-power", "max_base_power_bot", "MaxBasePowerPlayerYo", "the move with the most base power"),
    BotSpec("heuristics", "simple_heuristics_bot", "SimpleHeuristicsPlayerYo",
            "poke-env's hand-written strategy"),
    BotSpec("super-effective", "super_effective_bot", "SuperEffective",
            "the strongest attack, counting type effectiveness"),
    BotSpec("weakest", "weakest_bot", "WeakestPlayer", "the weakest attack"),
    BotSpec("setup", "set_up_bot", "SetUp", "status moves on even turns, random attacks on the others"),
)
BOTS: dict[str, BotSpec] = {spec.name: spec for spec in _SPECS}


def get_spec(name: str) -> BotSpec:
    spec = BOTS.get(name.lower())
    if spec is None:
        raise ValueError(f"unknown bot {name!r}, choose from: {', '.join(BOTS)}")
    return spec


def create_bot(name: str, concurrent: int = 1, *, start_listening: bool = True,
               **options: typing.Any) -> Player:
    """Create a bot connected to the local server (start_listening=False: without a server)."""
    spec = get_spec(name)
    unknown = [option for option in options if option not in spec.options]
    if unknown:
        accepted = ", ".join(spec.options) or "none"
        raise ValueError(f"{spec.name} doesn't take the option {', '.join(unknown)} (it takes: {accepted})")
    arguments = spec.prepare(options) if spec.prepare else options
    return make_player(spec.load_class(), spec.name, concurrent,
                       start_listening=start_listening, **arguments)


def bot_table() -> str:
    width = max(map(len, BOTS))
    return "\n".join(f"{spec.name:{width}}  {spec.description}" for spec in BOTS.values())


if __name__ == "__main__":
    print(bot_table() + "\n")
    failed = 0
    for bot_name in BOTS:
        try:
            player = create_bot(bot_name, start_listening=False)
            print(f"ok      {bot_name:16} {type(player).__name__}")
        except Exception as error:  # keep going: show every broken bot, not only the first
            failed += 1
            print(f"BROKEN  {bot_name:16} {type(error).__name__}: {error}")
    sys.exit(1 if failed else 0)

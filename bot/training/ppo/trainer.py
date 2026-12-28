"""PPO training for Espeon: play GAMES games -> ppo_update -> log + checkpoint -> repeat.

    python bot/training/train.py ppo --updates 300 --games 300

Needs a local Showdown server on :8000. Every run gets its own folder in bot/models/ppo_runs.
Running this file directly only does a quick check without a server; train.py starts the training.
"""
import argparse
import asyncio
import json
import logging
import random
import sys
import time
import typing
from datetime import datetime
from pathlib import Path

import torch
from poke_env.player import Player
from tqdm import tqdm

if not __package__:  # running this file directly
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from bot.data.encoder import BCPolicy
from bot.inference.bots.espeon import Espeon
from bot.inference.bots.random_bot import RandomPlayerYo
from bot.inference.bots.set_up_bot import SetUp
from bot.inference.bots.snapshot_bot import SnapshotBot
from bot.inference.bots.super_effective_bot import SuperEffective
from bot.inference.bots.weakest_bot import WeakestPlayer
from bot.training.common.actor_critic import ActorCritic
from bot.training.common.features import Game, load_vocab
from bot.training.common.paths import BC_CHECKPOINT_PATH, PPO_RUNS_DIR
from bot.training.common.players import make_player, require_server
from bot.training.ppo.config import (
    EPOCHS, GAMES, LEARNING_RATE, MAX_CONCURRENT, MINIBATCH_SIZE, NUM_UPDATES, OPPONENT_WEIGHTS,
    SAVE_EVERY, SNAPSHOT_EVERY,
)
from bot.training.ppo.update import example_games, ppo_update


class TqdmLogHandler(logging.Handler):
    """Print log lines through tqdm so they don't break the progress bars."""

    def emit(self, record: logging.LogRecord) -> None:
        tqdm.write(self.format(record))


def setup_logger(run_dir: Path) -> logging.Logger:
    logger = logging.getLogger("ppo")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    logger.propagate = False
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", "%Y-%m-%d %H:%M:%S")
    for handler in (logging.FileHandler(run_dir / "train.log", encoding="utf-8"), TqdmLogHandler()):
        handler.setFormatter(fmt)
        logger.addHandler(handler)
    return logger


async def play_games(learner: Espeon, opponents: dict[str, Player], n_games: int,
                     update: int) -> dict[str, dict[str, int]]:
    """Play n_games, each against an opponent sampled from OPPONENT_WEIGHTS.

    Returns opponent name -> {"games", "wins", "losses", "ties"}. The learner's
    completed_turns fills up as a side effect (via _battle_finished_callback).
    """
    names = list(OPPONENT_WEIGHTS)
    picks = random.choices(names, weights=[OPPONENT_WEIGHTS[n] for n in names], k=n_games)
    record: dict[str, dict[str, int]] = {}
    done_before = 0
    with tqdm(total=n_games, desc=f"update {update} | playing", unit="game",
              leave=False, dynamic_ncols=True, colour="cyan") as bar:
        for name in names:
            k = picks.count(name)
            if k == 0:
                continue
            won, lost, tied, finished = (learner.n_won_battles, learner.n_lost_battles,
                                         learner.n_tied_battles, learner.n_finished_battles)
            bar.set_postfix(vs=name)
            task = asyncio.ensure_future(learner.battle_against(opponents[name], n_battles=k))
            while not task.done():  # poll so the bar moves while games run concurrently
                await asyncio.wait({task}, timeout=0.5)
                bar.n = done_before + learner.n_finished_battles - finished
                bar.refresh()
            task.result()  # re-raise anything that went wrong in the battles
            done_before += k
            bar.n = done_before
            bar.refresh()
            record[name] = {
                "games": k,
                "wins": learner.n_won_battles - won,
                "losses": learner.n_lost_battles - lost,
                "ties": learner.n_tied_battles - tied,
            }
    return record


def save_checkpoint(path: Path, ac: ActorCritic, optimizer: torch.optim.Optimizer,
                    update: int, total_games: int) -> None:
    """Full training state (resumable). Write to a temp file first so a crash never leaves a half-written file."""
    tmp = path.with_suffix(".tmp")
    torch.save({
        "model": ac.state_dict(),
        "optimizer": optimizer.state_dict(),
        "update": update,
        "total_games": total_games,
    }, tmp)
    tmp.replace(path)


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else float("nan")


def make_opponents(ac: ActorCritic, concurrent: int, device: torch.device,
                   **kwargs: typing.Any) -> dict[str, Player]:
    """One bot for every name in OPPONENT_WEIGHTS."""
    return {
        "Random": make_player(RandomPlayerYo, "Random", concurrent, **kwargs),
        "Weakest": make_player(WeakestPlayer, "Weakest", concurrent, **kwargs),
        "Snapshot": make_player(SnapshotBot, "Snapshot", concurrent, actor_critic=ac, device=device, **kwargs),
        "SuperEffective": make_player(SuperEffective, "SuperEff", concurrent, **kwargs),
        "SetUp": make_player(SetUp, "SetUp", concurrent, **kwargs),
    }


def make_metrics(update: int, total_games: int, games: list[Game], record: dict[str, dict[str, int]],
                 losses: tuple[list[float], ...], play_time: float, update_time: float) -> dict[str, typing.Any]:
    """The metrics.jsonl row of one update. losses is what ppo_update returned."""
    pl, vl, ent, cf, kl, gn = losses
    wins = sum(r["wins"] for r in record.values())
    played = sum(r["games"] for r in record.values())
    return {
        "update": update,
        "total_games": total_games,
        "turns": sum(len(g) for g in games),
        "win_rate": wins / played,
        "win_rate_by_opp": {n: round(r["wins"] / r["games"], 3) for n, r in record.items()},
        "record_by_opp": record,
        "policy_loss": mean(pl),
        "value_loss": mean(vl),
        "entropy": mean(ent),
        "clip_frac": mean(cf),
        "approx_kl": mean(kl),
        "approx_kl_max": max(kl),
        "grad_norm": mean(gn),
        "play_sec": round(play_time, 1),
        "update_sec": round(update_time, 1),
    }


def log_metrics(logger: logging.Logger, row: dict[str, typing.Any], play_time: float, update_time: float) -> None:
    by_opp = " ".join(f"{n}={w:.0%}" for n, w in row["win_rate_by_opp"].items())
    logger.info(
        f"update {row['update']:4d} | win {row['win_rate']:.0%} ({by_opp}) | turns {row['turns']} | "
        f"pi {row['policy_loss']:+.4f} v {row['value_loss']:.4f} ent {row['entropy']:.3f} | "
        f"kl {row['approx_kl']:.4f} (max {row['approx_kl_max']:.4f}) clip {row['clip_frac']:.3f} "
        f"gnorm {row['grad_norm']:.2f} | play {play_time:.0f}s upd {update_time:.1f}s"
    )


def save_update(run_dir: Path, ac: ActorCritic, optimizer: torch.optim.Optimizer,
                update: int, total_games: int) -> None:
    """latest.pt every update (resume point), numbered copies + a playable actor every SAVE_EVERY."""
    save_checkpoint(run_dir / "latest.pt", ac, optimizer, update, total_games)
    if update % SAVE_EVERY == 0:
        save_checkpoint(run_dir / f"update_{update:04d}.pt", ac, optimizer, update, total_games)
        # BCPolicy format: TemplateBot.load_policy(path) can load this as a normal player.
        torch.save(ac.actor.to_dict(), run_dir / f"espeon_actor_{update:04d}.pt")


async def train(args: argparse.Namespace) -> None:
    resume = Path(args.resume) if args.resume else None
    run_dir = (resume.parent if resume and not args.run_name
               else Path(args.runs_dir) / (args.run_name or datetime.now().strftime("%Y%m%d-%H%M%S")))
    run_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logger(run_dir)
    metrics_path = run_dir / "metrics.jsonl"  # one JSON object per update - easy to load with pandas later

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vocab = load_vocab()
    policy = BCPolicy.from_checkpoint(BC_CHECKPOINT_PATH, device=device,
                                      min_vocab_size=max(vocab.values()) + 1)
    ac = ActorCritic(policy).to(device)  # .to(): the critic is created on the CPU
    ac.eval()  # dropout stays off for both acting and training (so log_probs match)
    optimizer = torch.optim.Adam(ac.parameters(), lr=args.lr)

    start_update, total_games = 0, 0
    if resume:
        checkpoint = torch.load(resume, map_location=device, weights_only=True)
        ac.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        start_update, total_games = checkpoint["update"], checkpoint["total_games"]
        logger.info(f"Resumed from {resume} at update {start_update} ({total_games} games played)")

    logger.info(f"Run dir: {run_dir} | device: {device} | {args.games} games/update | "
                f"{args.updates} updates | lr {args.lr} | concurrent {args.concurrent}")

    learner = make_player(Espeon, "Espeon", args.concurrent, actor_critic=ac, device=device)
    opponents = make_opponents(ac, args.concurrent, device)
    snapshot = opponents["Snapshot"]

    updates = tqdm(range(start_update + 1, start_update + args.updates + 1), desc="PPO updates",
                   unit="update", dynamic_ncols=True, colour="magenta")
    for update in updates:
        t0 = time.time()
        record = await play_games(learner, opponents, args.games, update)
        play_time = time.time() - t0

        # Take this update's games and empty the buffer for the next round.
        games, learner.completed_turns = learner.completed_turns, []
        if learner.in_progress_turns:
            logger.warning(f"{len(learner.in_progress_turns)} games never finished - dropping their turns")
            learner.in_progress_turns.clear()
        # poke-env keeps every Battle object forever; free them (all are finished at this point).
        for player in (learner, *opponents.values()):
            player.reset_battles()
        if not games:
            logger.warning(f"update {update}: no games recorded, skipping the PPO step")
            continue

        t1 = time.time()
        losses = ppo_update(ac, optimizer, games, epochs=args.epochs, minibatch_size=args.minibatch_size)
        update_time = time.time() - t1
        total_games += len(games)

        row = make_metrics(update, total_games, games, record, losses, play_time, update_time)
        with metrics_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
        log_metrics(logger, row, play_time, update_time)
        updates.set_postfix(win=f"{row['win_rate']:.0%}", kl=f"{row['approx_kl']:.3f}",
                            ent=f"{row['entropy']:.2f}")

        save_update(run_dir, ac, optimizer, update, total_games)
        if update % SNAPSHOT_EVERY == 0:
            snapshot.refresh(ac)
            logger.info(f"update {update}: self-play snapshot refreshed")

    torch.save(ac.actor.to_dict(), run_dir / "espeon_actor_final.pt")
    logger.info(f"Done. Final actor saved to {run_dir / 'espeon_actor_final.pt'}")


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--updates", type=int, default=NUM_UPDATES, help="number of PPO updates to run")
    parser.add_argument("--games", type=int, default=GAMES, help="games collected per update")
    parser.add_argument("--concurrent", type=int, default=MAX_CONCURRENT, help="battles in flight at once")
    parser.add_argument("--lr", type=float, default=LEARNING_RATE)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--minibatch-size", type=int, default=MINIBATCH_SIZE)
    parser.add_argument("--resume", type=str, default=None, help="path to a latest.pt / update_XXXX.pt to continue from")
    parser.add_argument("--run-name", type=str, default=None, help="sub-folder name (default: timestamp)")
    parser.add_argument("--runs-dir", type=str, default=str(PPO_RUNS_DIR))


def run(args: argparse.Namespace) -> None:
    require_server()  # before making the run folder; without a server poke-env just hangs
    asyncio.run(train(args))


if __name__ == "__main__":
    # Quick check: build every bot and do one update on made-up games. Needs no server, saves nothing.
    model = ActorCritic(BCPolicy.from_checkpoint(BC_CHECKPOINT_PATH)).eval()
    bots = make_opponents(model, 1, torch.device("cpu"), start_listening=False)
    bots["Espeon"] = make_player(Espeon, "Espeon", 1, actor_critic=model, start_listening=False)
    print("made", ", ".join(bots))
    fake_games = example_games(model)
    fake_record = {"Random": {"games": 3, "wins": 2, "losses": 1, "ties": 0}}
    result = ppo_update(model, torch.optim.Adam(model.parameters(), lr=LEARNING_RATE), fake_games, epochs=1)
    print(json.dumps(make_metrics(1, 3, fake_games, fake_record, result, 0.0, 0.0), indent=2))

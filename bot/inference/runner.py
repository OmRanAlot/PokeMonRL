"""Run the bots on the local Showdown server: against each other, or against a human."""
import asyncio
import csv
import sys
import time
import typing
from pathlib import Path

from poke_env.battle import AbstractBattle
from poke_env.concurrency import handle_threaded_coroutines
from poke_env.data import to_id_str
from poke_env.player import Player
from tqdm import tqdm

if not __package__:  # running this file directly
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from bot.eval.battle_stats import parse_battle
from bot.inference.registry import create_bot
from bot.training.common.players import BATTLE_FORMAT, SERVER_URL, require_server, server_is_up

START_TIMEOUT = 5.0  # seconds a battle may take to start after accepting a challenge
POLL_SECONDS = 0.5


def _create(name: str, concurrent: int, options: dict | None) -> Player:
    try:
        return create_bot(name, concurrent, **(options or {}))
    except (ValueError, FileNotFoundError) as error:  # a bad option or checkpoint
        sys.exit(f"Error: {error}")


# ------------------------------------------------------------ bot against bot
async def battle(bot: str, opponent: str, games: int, concurrent: int = 1,
                 bot_options: dict | None = None,
                 opponent_options: dict | None = None) -> tuple[Player, Player]:
    """Play the games and return both players, which remember their battles."""
    player1 = _create(bot, concurrent, bot_options)
    player2 = _create(opponent, concurrent, opponent_options)
    with tqdm(total=games, desc=f"{bot} vs {opponent}", unit="battle",
              dynamic_ncols=True, colour="cyan") as progress:
        if concurrent == 1:
            # Wait for each battle to finish before sending the next challenge.
            for _ in range(games):
                await player1.battle_against(player2, n_battles=1)
                progress.update()
        else:
            playing = asyncio.create_task(player1.battle_against(player2, n_battles=games))
            while not playing.done():
                await asyncio.wait({playing}, timeout=0.5)
                progress.update(player1.n_finished_battles - progress.n)
            await playing  # raises here if the battles failed
    return player1, player2


def print_record(player1: Player, player2: Player) -> None:
    for number, player in enumerate((player1, player2), start=1):
        print(f"  Player {number} ({player.username}): "
              f"{player.n_won_battles}W / {player.n_lost_battles}L / {player.n_tied_battles}T  "
              f"({player.win_rate:.1%})")


def battle_rows(player1: Player, player2: Player) -> list[dict]:
    """One CSV row per finished game, seen from player 1."""
    # Only Eevee records its decisions; the columns stay empty for the other bots.
    decisions1 = getattr(player1, "policy_decisions", {})
    decisions2 = getattr(player2, "policy_decisions", {})
    return [
        {
            **parse_battle(
                battle=finished,
                p1_username=player1.username,
                p2_username=player2.username,
                p1_decisions=decisions1.get(tag, []),
                p2_decisions=decisions2.get(tag, []),
            ),
            "player1_class": type(player1).__name__,
            "player2_class": type(player2).__name__,
        }
        for tag, finished in player1.battles.items() if finished.finished
    ]


def write_csv(rows: list[dict], out_csv: Path) -> None:
    if not rows:
        print("No finished battles to record.")
        return
    with out_csv.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nResults written to:\n  CSV : {out_csv}")


def run_battles(bot: str, opponents: list[str], games: int, out_csv: Path, concurrent: int = 1,
                bot_options: dict | None = None,
                opponent_options: dict[str, dict] | None = None) -> None:
    """Play the bot against each opponent in turn and write one CSV for all the games.

    opponent_options: opponent name -> its options.
    """
    require_server()
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    print(f"Playing {games} games per pairing: {bot} vs {', '.join(opponents)}", flush=True)
    rows: list[dict] = []
    for opponent in opponents:
        print(f"\n=== Pairing: {bot} vs {opponent} ===", flush=True)
        start = time.time()
        player1, player2 = asyncio.run(battle(
            bot, opponent, games, concurrent, bot_options, (opponent_options or {}).get(opponent)))
        print(f"Finished {player1.n_finished_battles} games in {time.time() - start:.1f}s")
        print_record(player1, player2)
        for player in (player1, player2):
            _print_summary(player)
        rows.extend(battle_rows(player1, player2))
    write_csv(rows, out_csv)


def _print_summary(player: Player) -> None:
    if hasattr(player, "print_summary"):  # SearchBot has extra numbers to show
        print(f"\n{player.username}:")
        player.print_summary()


# ------------------------------------------------------------ bot against human
def how_to_challenge(username: str) -> str:
    return (f"\n{username} is online. To play against it:\n"
            f"  1. open {SERVER_URL} in a browser and choose any name\n"
            f"  2. type this in a chat box:  /challenge {username}, {BATTLE_FORMAT}\n"
            f"     (or find the user {username!r}, click Challenge and pick the format {BATTLE_FORMAT})\n"
            "It plays one battle at a time. If someone else challenges it during your battle, the\n"
            "battle timer starts. Press Ctrl+C here to stop.\n")


async def play_next_challenger(player: Player) -> None:
    """Accept one challenge and return when that battle is over.

    Used instead of poke-env's accept_challenges, which waits forever if a challenge was cancelled
    before we accepted it, or if the opponent leaves without forfeiting.
    """
    while True:
        challenger = to_id_str(await player._challenge_queue.get())
        already_played = set(player.battles)
        await player.ps_client.accept_challenge(challenger, player.next_team)
        started = await _new_battle(player, already_played)
        if started is not None:
            break
        print(f"{challenger} withdrew their challenge.", flush=True)

    timer_on = False
    while not started.finished:
        await asyncio.sleep(POLL_SECONDS)
        if not timer_on and _someone_else_waits(player, challenger):
            # Only now, so that you can take your time when nobody is waiting.
            print("Another player is waiting, so the battle timer is on.", flush=True)
            await player.ps_client.send_message("/timer on", started.battle_tag)
            timer_on = True


async def _new_battle(player: Player, already_played: set[str]) -> AbstractBattle | None:
    """The battle that starts within START_TIMEOUT, if any."""
    deadline = time.monotonic() + START_TIMEOUT
    while time.monotonic() < deadline:
        for tag, started in player.battles.items():
            if tag not in already_played:
                return started
        await asyncio.sleep(0.1)
    return None


def _someone_else_waits(player: Player, challenger: str) -> bool:
    return any(to_id_str(name) != challenger for name in player._challenge_queue._queue)


async def host(bot: str, games: int | None = None, options: dict | None = None) -> None:
    """Log the bot in and accept every challenge, until Ctrl+C or the number of games is reached."""
    player = _create(bot, 1, options)
    try:
        await player.ps_client.wait_for_login()
        print(how_to_challenge(player.username), flush=True)
        while games is None or player.n_finished_battles < games:
            # poke-env runs its players in a thread of its own, so this has to run there too.
            await handle_threaded_coroutines(play_next_challenger(player), player.ps_client.loop)
            print(f"Battle over. {player.username} so far: {player.n_won_battles}W / "
                  f"{player.n_lost_battles}L / {player.n_tied_battles}T", flush=True)
    finally:  # also after Ctrl+C
        await player.ps_client.stop_listening()
        _print_summary(player)


def run_host(bot: str, games: int | None = None, options: dict | None = None) -> None:
    require_server()
    try:
        asyncio.run(host(bot, games, options))
    except KeyboardInterrupt:
        print("Stopped.")


# ------------------------------------------------------------ debugging
def dump_battle_state(battle: typing.Any) -> None:
    """Print everything the bot can see this turn. Call it from a bot's choose_move."""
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
    # A made-up finished battle between two real bots, turned into its CSV row. No server needed.
    from types import SimpleNamespace

    p1, p2 = (create_bot(name, start_listening=False) for name in ("random", "super-effective"))
    p1.battles["battle-check"] = SimpleNamespace(
        finished=True, battle_tag="battle-check", player_role="p1", turn=3, gen=9,
        _replay_data=[["", "move", "p1a: Pikachu", "Thunderbolt", "p2a: Gyarados"],
                      ["", "-supereffective", "p2a: Gyarados"], ["", "win", p1.username]])
    row = battle_rows(p1, p2)[0]
    print(how_to_challenge(p1.username))
    print({key: row[key] for key in ("winner", "p1_super_effective", "player1_class", "player2_class")},
          f"+ {len(row) - 4} more columns")
    print(f"server at {SERVER_URL}: {'up' if server_is_up() else 'down'}")

"""Connect any bot class to the local Showdown server."""
import logging
import socket
import sys
import typing
from pathlib import Path

from poke_env import AccountConfiguration, LocalhostServerConfiguration
from poke_env.player import Player

if not __package__:  # running this file directly
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from bot.training.common.paths import REPO_ROOT

BATTLE_FORMAT = "gen9randombattle"
SERVER_HOST, SERVER_PORT = "localhost", 8000
SERVER_URL = f"http://{SERVER_HOST}:{SERVER_PORT}"
SERVER_TIMEOUT = 1.0  # seconds


def server_is_up() -> bool:
    try:
        with socket.create_connection((SERVER_HOST, SERVER_PORT), timeout=SERVER_TIMEOUT):
            return True
    except OSError:
        return False


def require_server() -> None:
    """Stop with instructions when there is no server, because poke-env would just hang."""
    if not server_is_up():
        sys.exit(f"Error: no Showdown server at {SERVER_URL}. Start it in another terminal:\n"
                 f"  cd {REPO_ROOT / 'showdown-server' / 'pokemon-showdown'}\n"
                 f"  node pokemon-showdown --no-security start {SERVER_PORT}")


def make_player(cls: type[Player], name: str, max_concurrent: int, **kwargs: typing.Any) -> Player:
    """Create a bot connected to the local Showdown server (random suffix so usernames never collide)."""
    return cls(
        account_configuration=AccountConfiguration.generate(name, rand=True),
        battle_format=BATTLE_FORMAT,
        server_configuration=LocalhostServerConfiguration,
        max_concurrent_battles=max_concurrent,
        log_level=logging.ERROR,  # poke-env is chatty at WARNING; real errors still show
        **kwargs,
    )


if __name__ == "__main__":
    from poke_env.player import RandomPlayer

    player = make_player(RandomPlayer, "Check", 1, start_listening=False)  # doesn't need a server
    print(f"made {player.username} for {BATTLE_FORMAT}")
    print(f"server at {SERVER_URL}: {'up' if server_is_up() else 'down'}")

"""The command line, the bot registry and the runner, without a Showdown server."""
import asyncio
import contextlib
import io
import socket
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import torch
from poke_env.player import Player

if not __package__:  # running this file directly
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bot import main
from bot.inference import registry, runner


class ParsingTests(unittest.TestCase):
    def fails(self, *argv: str) -> str:
        """Check that it exits with 1 and return the message."""
        with contextlib.redirect_stderr(io.StringIO()) as err, self.assertRaises(SystemExit) as caught:
            main.parse_args(list(argv))
        self.assertEqual(caught.exception.code, 1)
        return err.getvalue()

    def test_no_arguments_plays_eevee_against_eevee(self):
        args = main.parse_args([])
        self.assertEqual((args.command, args.bot, args.vs), ("battle", "eevee", ["eevee"]))
        self.assertEqual((args.n, args.o, args.f, args.concurrent),
                         (100, main.DEFAULT_OUT_DIR, "battle_eval", 1))

    def test_old_flags(self):
        args = main.parse_args(["-n", "200", "-o", "results", "-f", "run1", "-b", "11235"])
        self.assertEqual((args.n, args.o, args.f), (200, Path("results"), "run1"))
        self.assertEqual(args.vs, ["random", "random", "super-effective", "weakest", "eevee"])

    def test_battle_command(self):
        args = main.parse_args(["battle", "--bot", "Search", "--vs", "super-effective", "EEVEE", "-n", "20"])
        self.assertEqual((args.bot, args.vs, args.n), ("search", ["super-effective", "eevee"], 20))

    def test_host_command(self):
        args = main.parse_args(["host", "--bot", "search", "--show"])
        self.assertEqual((args.command, args.games, args.bot_options), ("host", None, {"show": True}))
        self.assertEqual(main.parse_args(["host", "--games", "3"]).games, 3)

    def test_bad_input(self):
        for argv in (["-n", "0"], ["-n", "-3"], ["-n", "ten"], ["-n"], ["-o", "out.csv"], ["-o", __file__],
                     ["-f", "a.csv"], ["-f", "a/b"], ["-f", "a\\b"], ["-b", "16"], ["-b", "x"], ["-b", ""],
                     ["-b", "1", "--vs", "random"], ["--wat"], ["fight"], ["host", "--games", "0"],
                     ["host", "-n", "3"], ["--checkpoint", "missing.pt"]):
            with self.subTest(argv=argv):
                self.assertTrue(self.fails(*argv).startswith("Error: "))

    def test_unknown_bot_lists_the_valid_ones(self):
        self.assertIn("super-effective", self.fails("--bot", "pikachu"))

    def test_help(self):
        with contextlib.redirect_stdout(io.StringIO()) as out, self.assertRaises(SystemExit) as caught:
            main.parse_args(["help"])
        self.assertEqual(caught.exception.code, 0)
        for word in ("list", "--vs", "--games", "--checkpoint"):
            self.assertIn(word, out.getvalue())

    def test_options_go_to_the_bot_first(self):
        args = main.parse_args(["--bot", "search", "--vs", "search", "--no-tera"])
        self.assertEqual((args.bot_options, args.vs_options), ({"search_tera": False}, {"search": {}}))

    def test_options_go_to_the_opponents_the_bot_cannot_use(self):
        args = main.parse_args(["--bot", "eevee", "--vs", "random", "search", "--show", "--concurrent", "4"])
        self.assertEqual(args.bot_options, {})
        self.assertEqual(args.vs_options, {"random": {}, "search": {"show": True}})
        self.assertEqual(args.concurrent, 1)

    def test_option_nobody_takes(self):
        self.assertIn("--show", self.fails("--bot", "random", "--vs", "weakest", "--show"))
        self.assertIn("--no-tera", self.fails("host", "--bot", "eevee", "--no-tera"))

    def test_checkpoint_uses_the_name_each_bot_knows(self):
        path = Path(__file__)
        for bot, option in (("espeon", "checkpoint"), ("eevee", "policy_path")):
            args = main.parse_args(["host", "--bot", bot, "--checkpoint", str(path)])
            self.assertEqual(args.bot_options, {option: path})

    def test_main_passes_everything_to_the_runner(self):
        with mock.patch.object(main, "run_battles") as run:
            main.main(["--bot", "random", "--vs", "weakest", "-n", "2", "-o", "out", "-f", "x"])
        run.assert_called_once_with("random", ["weakest"], 2, Path("out/x.csv"), 1, {}, {"weakest": {}})


class RegistryTests(unittest.TestCase):
    def test_every_bot_has_a_player_class(self):
        for name, spec in registry.BOTS.items():
            with self.subTest(bot=name):
                self.assertEqual(name, spec.name)
                self.assertTrue(issubclass(spec.load_class(), Player))

    def test_create_bot(self):
        bot = registry.create_bot("RANDOM", start_listening=False)
        self.assertEqual(type(bot).__name__, "RandomPlayerYo")
        self.assertTrue(bot.username.startswith("random "))

    def test_create_bot_passes_options(self):
        bot = registry.create_bot("search", start_listening=False, show=True, search_tera=False)
        self.assertEqual((bot.show, bot.search_tera), (True, False))

    def test_unknown_bot(self):
        with self.assertRaisesRegex(ValueError, "pikachu.*eevee.*setup"):
            registry.create_bot("pikachu")

    def test_unknown_option(self):
        with self.assertRaisesRegex(ValueError, "random doesn't take the option show"):
            registry.create_bot("random", show=True)

    def test_wrong_kind_of_checkpoint(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "wrong.pt"
            torch.save({"something": 1}, path)
            text = Path(folder) / "wrong.pt.txt"
            text.write_text("not a checkpoint")
            for bot, option, path in (("eevee", "policy_path", path), ("espeon", "checkpoint", path),
                                      ("eevee", "policy_path", text), ("espeon", "checkpoint", text)):
                with self.subTest(bot=bot, file=path.name), self.assertRaisesRegex(ValueError, "wrong.pt"):
                    registry.create_bot(bot, start_listening=False, **{option: path})


class FakeHost:
    """Just enough of a Player for play_next_challenger. Only real_challengers start a battle."""

    def __init__(self, queue: list[str], real_challengers: list[str]) -> None:
        self._challenge_queue = asyncio.Queue()
        for name in queue:
            self._challenge_queue.put_nowait(name)
        self.real_challengers = real_challengers
        self.battles, self.next_team, self.ps_client, self.sent = {}, None, self, []

    async def accept_challenge(self, name: str, team: None) -> None:
        if name in self.real_challengers:
            self.battles[name] = SimpleNamespace(battle_tag=name, finished=False)
            asyncio.get_running_loop().call_later(0.1, setattr, self.battles[name], "finished", True)

    async def send_message(self, message: str, room: str) -> None:
        self.sent.append((message, room))


class HostTests(unittest.TestCase):
    def play(self, queue: list[str], real_challengers: list[str]) -> FakeHost:
        async def run() -> FakeHost:
            fake = FakeHost(queue, real_challengers)
            await asyncio.wait_for(runner.play_next_challenger(fake), 5)
            return fake

        with mock.patch.multiple(runner, START_TIMEOUT=0.05, POLL_SECONDS=0.01), \
                contextlib.redirect_stdout(io.StringIO()):
            return asyncio.run(run())

    def test_skips_a_cancelled_challenge(self):
        self.assertEqual(list(self.play(["gone", "real"], ["real"]).battles), ["real"])

    def test_timer_only_starts_when_someone_else_waits(self):
        for queue, sent in ((["one"], []), (["one", "One"], []), (["one", "two"], [("/timer on", "one")])):
            with self.subTest(queue=queue):
                self.assertEqual(self.play(queue, ["one", "two"]).sent, sent)


class RunnerTests(unittest.TestCase):
    def test_exits_with_instructions_when_the_server_is_down(self):
        with tempfile.TemporaryDirectory() as folder, \
                mock.patch.object(socket, "create_connection", side_effect=ConnectionRefusedError):
            for argv in (["-o", str(Path(folder) / "new")], ["host"]):
                with self.subTest(argv=argv), self.assertRaises(SystemExit) as caught:
                    main.main(argv)
                # A message as the exit code is printed to stderr, and the process exits with 1.
                self.assertIn("node pokemon-showdown --no-security start 8000", caught.exception.code)
            self.assertFalse((Path(folder) / "new").exists())


if __name__ == "__main__":
    unittest.main()

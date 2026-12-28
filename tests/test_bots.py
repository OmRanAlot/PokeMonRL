import contextlib
import importlib
import inspect
import io
import sys
import unittest
from pathlib import Path

import torch
from poke_env.player import Player

if not __package__:  # running this file directly
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bot.data.encoder import BCPolicy
from bot.inference.bots.eevee import Eevee
from bot.inference.bots.espeon import Espeon
from bot.inference.bots.max_base_power_bot import MaxBasePowerPlayerYo
from bot.inference.bots.random_bot import RandomPlayerYo
from bot.inference.bots.search_bot import SearchBot
from bot.inference.bots.set_up_bot import SetUp
from bot.inference.bots.simple_heuristics_bot import SimpleHeuristicsPlayerYo
from bot.inference.bots.snapshot_bot import SnapshotBot
from bot.inference.bots.super_effective_bot import SuperEffective
from bot.inference.bots.weakest_bot import WeakestPlayer
from bot.inference.example_battle import example_battle
from bot.training.common.actor_critic import ActorCritic
from bot.training.common.paths import BC_CHECKPOINT_PATH, REPO_ROOT

BOTS_DIR = REPO_ROOT / "bot" / "inference" / "bots"
BOT_CLASSES = {  # file name -> the one bot it holds
    "eevee": Eevee, "espeon": Espeon, "snapshot_bot": SnapshotBot, "search_bot": SearchBot,
    "random_bot": RandomPlayerYo, "max_base_power_bot": MaxBasePowerPlayerYo,
    "simple_heuristics_bot": SimpleHeuristicsPlayerYo, "super_effective_bot": SuperEffective,
    "weakest_bot": WeakestPlayer, "set_up_bot": SetUp,
}
HEURISTIC_BOTS = (RandomPlayerYo, MaxBasePowerPlayerYo, SimpleHeuristicsPlayerYo, SuperEffective,
                  WeakestPlayer, SetUp)


def make_bot(cls: type[Player], *args) -> Player:
    return cls(*args, battle_format="gen9randombattle", start_listening=False)


def make_actor_critic() -> ActorCritic:
    return ActorCritic(BCPolicy.from_checkpoint(BC_CHECKPOINT_PATH)).eval()


class OneBotPerFileTests(unittest.TestCase):
    def test_every_file_defines_exactly_one_bot(self):
        files = {path.stem for path in BOTS_DIR.glob("*.py") if path.stem != "__init__"}
        self.assertEqual(files, set(BOT_CLASSES))
        for name in files:
            with self.subTest(file=name):
                module = importlib.import_module(f"bot.inference.bots.{name}")
                defined = [value for value in vars(module).values() if inspect.isclass(value)
                           and issubclass(value, Player) and value.__module__ == module.__name__]
                self.assertEqual(defined, [BOT_CLASSES[name]])


class LegalChoiceTests(unittest.TestCase):
    def assert_legal(self, player: Player, battle) -> None:
        legal = [order.message for order in battle.valid_orders]
        self.assertIn(player.choose_move(battle).message, legal)

    def test_heuristic_bots(self):
        for cls in HEURISTIC_BOTS:
            for turn in (1, 2):  # SetUp plays differently on even turns
                with self.subTest(bot=cls.__name__, turn=turn):
                    battle = example_battle()
                    battle._turn = turn
                    self.assert_legal(make_bot(cls), battle)

    def test_heuristic_bots_when_forced_to_switch(self):
        for cls in HEURISTIC_BOTS:
            with self.subTest(bot=cls.__name__):
                battle = example_battle()
                battle.active_pokemon._current_hp = 0
                battle._force_switch, battle._available_moves = True, []
                if cls is SetUp:  # lets the server choose
                    self.assertEqual(make_bot(cls).choose_move(battle).message, "/choose default")
                else:
                    self.assert_legal(make_bot(cls), battle)

    def test_network_and_search_bots(self):
        model = make_actor_critic()
        for player in (make_bot(Eevee), make_bot(Espeon, model), make_bot(SnapshotBot, model),
                       make_bot(SearchBot)):
            with self.subTest(bot=type(player).__name__):
                self.assert_legal(player, example_battle())


class BotRuleTests(unittest.TestCase):
    def test_super_effective_and_weakest_pick_opposite_attacks(self):
        battle = example_battle()  # Tyranitar is weak to Earthquake and not to Stone Edge
        self.assertEqual(make_bot(SuperEffective).choose_move(battle).message,
                         "/choose move earthquake")
        self.assertEqual(make_bot(WeakestPlayer).choose_move(battle).message,
                         "/choose move stoneedge")

    def test_search_bot_summary_works_before_any_game(self):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            make_bot(SearchBot).print_summary()
        self.assertIn("used Tera in 0/0 games", output.getvalue())


class SnapshotBotTests(unittest.TestCase):
    def test_weights_only_change_on_refresh(self):
        learner = make_actor_critic()
        snapshot = make_bot(SnapshotBot, learner)
        original = self.copy_weights(learner)

        self.change_every_weight(learner)
        self.assert_weights(snapshot, original)

        snapshot.refresh(learner)
        refreshed = self.copy_weights(learner)
        self.assert_weights(snapshot, refreshed)

        self.change_every_weight(learner)  # refresh must copy the values, not share the tensors
        self.assert_weights(snapshot, refreshed)

    @staticmethod
    def copy_weights(model: ActorCritic) -> dict[str, torch.Tensor]:
        return {name: value.clone() for name, value in model.state_dict().items()}

    @staticmethod
    def change_every_weight(model: ActorCritic) -> None:
        """Stand-in for a PPO update."""
        with torch.no_grad():
            for weight in model.parameters():
                weight.add_(1.0)

    def assert_weights(self, snapshot: SnapshotBot, expected: dict[str, torch.Tensor]) -> None:
        for name, value in snapshot.ac.state_dict().items():
            self.assertTrue(torch.equal(value, expected[name]), name)


if __name__ == "__main__":
    unittest.main()

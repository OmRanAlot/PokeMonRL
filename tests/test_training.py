import argparse
import contextlib
import io
import math
import sys
import unittest
from pathlib import Path

import torch

if not __package__:  # running this file directly
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bot.training import train
from bot.training.behavior_cloning import trainer as bc_trainer
from bot.training.common.actor_critic import ActorCritic
from bot.training.common.paths import BC_CHECKPOINT_PATH, BC_DATA_DIR, BC_RUNS_DIR, PPO_RUNS_DIR
from bot.training.ppo.update import compute_advantages, example_games, ppo_update


class ComputeAdvantagesTests(unittest.TestCase):
    def test_matches_an_example_worked_by_hand(self):
        game = [{"reward": 0.0, "value": 0.5}, {"reward": 1.0, "value": 0.2}]
        advantages, returns = compute_advantages(game, gamma=0.5, lam=0.5)
        # last turn:  delta = 1 + 0.5*0 - 0.2 = 0.8
        # first turn: delta = 0 + 0.5*0.2 - 0.5 = -0.4, advantage = -0.4 + 0.5*0.5*0.8 = -0.2
        for got, expected in zip(advantages + returns, [-0.2, 0.8, 0.3, 1.0], strict=True):
            self.assertAlmostEqual(got, expected)


class PPOUpdateTests(unittest.TestCase):
    def test_changes_the_weights_and_returns_finite_losses(self):
        torch.manual_seed(0)
        model = ActorCritic(bc_trainer.build_model()).eval()
        before = {name: weight.clone() for name, weight in model.state_dict().items()}
        optimizer = torch.optim.Adam(model.parameters(), lr=3e-4)

        results = ppo_update(model, optimizer, example_games(model, n_turns=4), epochs=2, minibatch_size=6)

        self.assertEqual([len(values) for values in results], [4] * 6)  # 12 turns / 6, twice
        self.assertTrue(all(math.isfinite(value) for values in results for value in values))
        after = model.state_dict()
        for part in ("actor.head", "critic"):
            self.assertTrue(any(not torch.equal(before[name], after[name])
                                for name in before if name.startswith(part)), part)


class TrainCommandTests(unittest.TestCase):
    def parse(self, *argv: str) -> argparse.Namespace:
        return train.parse_args(list(argv))[1]

    def assert_settings(self, names: tuple[str, ...], module: str, expected: dict) -> None:
        for name in names:
            with self.subTest(name):
                settings = vars(self.parse(name))
                self.assertEqual(settings.pop("model"), name)
                self.assertEqual(settings.pop("run").__module__, module)
                self.assertEqual(settings, expected)

    def test_bc_defaults(self):
        self.assert_settings(("bc", "eevee"), "bot.training.behavior_cloning.trainer", {
            "epochs": 3, "lr": 3e-4, "minibatch_size": 1024, "data_dir": str(BC_DATA_DIR),
            "run_name": None, "device": "cpu", "max_shards": None, "workers": 6})

    def test_ppo_defaults(self):
        self.assert_settings(("ppo", "espeon"), "bot.training.ppo.trainer", {
            "updates": 300, "games": 300, "concurrent": 4, "lr": 3e-4, "epochs": 4,
            "minibatch_size": 512, "resume": None, "run_name": None, "runs_dir": str(PPO_RUNS_DIR)})

    def test_expectimax_defaults(self):
        self.assert_settings(("expectimax", "search"), "bot.training.expectimax.get_stats", {"games": 10_000})

    def test_no_model_means_nothing_to_run(self):
        self.assertIsNone(self.parse().model)

    def test_rejects_unknown_models_and_zero_games(self):
        for argv in (["pikachu"], ["expectimax", "--games", "0"]):
            with self.subTest(argv), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                self.parse(*argv)


class BCCheckpointTests(unittest.TestCase):
    def test_never_saves_over_the_checkpoint_eevee_plays_with(self):
        for run_name in (None, "my-run"):
            path = bc_trainer.checkpoint_path(run_name)
            self.assertEqual(path.parent.parent, BC_RUNS_DIR)
            self.assertNotEqual(path, BC_CHECKPOINT_PATH)


if __name__ == "__main__":
    unittest.main()

import math
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from poke_env.battle import Battle, Move, Pokemon

if not __package__:  # running this file directly
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bot.eval.battle_stats import parse_battle, ALL_CONDITION_FLAGS
from bot.inference.bots.eevee import Eevee
from bot.training.common.paths import BC_CHECKPOINT_PATH


class PolicyInferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.player = Eevee(battle_format='gen9randombattle', start_listening=False)

    def setUp(self):
        self.active = Pokemon(gen=9, species='pikachu')
        self.agility = Move('agility', gen=9)
        self.thunderbolt = Move('thunderbolt', gen=9)
        self.active.moves.update({'thunderbolt': self.thunderbolt, 'agility': self.agility})
        self.charizard = Pokemon(gen=9, species='charizard')
        self.blastoise = Pokemon(gen=9, species='blastoise')
        self.battle = SimpleNamespace(
            active_pokemon=self.active, available_moves=[self.thunderbolt],
            available_switches=[self.charizard, self.blastoise],
            force_switch=False, can_tera=False,
        )
        self.state = torch.zeros(1, self.player.state_encoder.output_dimensions)

    def select_with_scores(self, scores):
        # Control scores to check action decoding independently of learned preferences.
        from unittest.mock import patch
        with patch.object(self.player.policy.head, 'forward', return_value=torch.tensor([scores])):
            return self.player.predict_move(self.state, self.battle).message

    def test_checkpoint_and_end_to_end(self):
        saved = torch.load(BC_CHECKPOINT_PATH, map_location='cpu', weights_only=True)
        for key, value in self.player.policy.state_dict().items():
            self.assertTrue(torch.equal(value, saved['state_dict'][key]), key)
        self.assertFalse(self.player.policy.training)
        battle = Battle('test', 'tester', self.player.logger, gen=9)
        battle._player_role = 'p1'
        self.active._active = True
        battle._team = {'p1: Pikachu': self.active}
        battle._available_moves = [self.thunderbolt]
        state = self.player.encodeBattleState(battle)
        self.assertEqual(state.shape, (1, 4611))
        self.assertTrue(torch.isfinite(state).all())
        self.assertEqual(self.player.choose_move(battle).message, '/choose move thunderbolt')

    def test_unavailable_move_and_tera_masked(self):
        scores = [100., 10., 99., 99., 1., 2., 99., 99., 99., 200., 200., 200., 200.]
        self.assertEqual(self.select_with_scores(scores), '/choose move thunderbolt')

    def test_forced_switch_uses_sorted_species(self):
        self.battle.force_switch = True
        scores = [100.] * 13
        scores[4], scores[5] = 10., 1.
        self.assertEqual(self.select_with_scores(scores), '/choose switch Blastoise')

    def test_tera_move(self):
        self.battle.can_tera = True
        scores = [0.] * 13
        scores[10] = 10.
        self.assertEqual(self.select_with_scores(scores), '/choose move thunderbolt terastallize')

    def test_struggle_fallback(self):
        self.battle.available_moves = [Move('struggle', gen=9)]
        self.battle.available_switches = []
        with patch.object(self.player, 'choose_random_move', return_value='fallback') as fallback:
            self.assertEqual(self.player.predict_move(self.state, self.battle), 'fallback')
            fallback.assert_called_once_with(self.battle)

    # ------------------------------------------------------------------
    # Policy-stats recording tests
    # ------------------------------------------------------------------

    def test_policy_decisions_recorded_when_battle_tag_present(self):
        """predict_move stores entropy/top1 when battle has a battle_tag."""
        battle = Battle('tag-001', 'tester', self.player.logger, gen=9)
        battle._player_role = 'p1'
        self.active._active = True
        battle._team = {'p1: Pikachu': self.active}
        battle._available_moves = [self.thunderbolt]
        battle._available_switches = [self.charizard]
        state = self.player.encodeBattleState(battle)
        self.player.policy_decisions.pop('gen9randombattle-tag-001', None)
        self.player.choose_move(battle)
        tag = battle.battle_tag
        self.assertIn(tag, self.player.policy_decisions)
        decisions = self.player.policy_decisions[tag]
        self.assertGreater(len(decisions), 0)
        last = decisions[-1]
        self.assertIn('entropy', last)
        self.assertIn('top1_prob', last)
        self.assertIn('n_legal', last)
        self.assertGreaterEqual(last['entropy'], 0.0)
        self.assertGreater(last['top1_prob'], 0.0)
        self.assertLessEqual(last['top1_prob'], 1.0)

    def test_policy_decisions_skipped_without_battle_tag(self):
        """predict_move does NOT record when battle has no battle_tag (SimpleNamespace)."""
        before = {k: list(v) for k, v in self.player.policy_decisions.items()}
        state = torch.zeros(1, self.player.state_encoder.output_dimensions)
        self.player.predict_move(state, self.battle)
        # No new keys should have appeared
        for k in self.player.policy_decisions:
            self.assertIn(k, before)

    def test_entropy_is_maximum_for_uniform_distribution(self):
        """Shannon entropy equals log(n_legal) when all legal probs are equal."""
        n_legal = 3
        uniform_logits = [10.0, 10.0, 10.0] + [float('-inf')] * 10
        battle = SimpleNamespace(
            active_pokemon=self.active,
            available_moves=[self.thunderbolt, self.agility],
            available_switches=[self.charizard],
            force_switch=False, can_tera=False,
            battle_tag='entropy-test',
            turn=1,
        )
        scores = [10., 10., float('-inf'), float('-inf'),
                  10., float('-inf'), float('-inf'), float('-inf'), float('-inf'),
                  float('-inf'), float('-inf'), float('-inf'), float('-inf')]
        self.player.policy_decisions.pop('entropy-test', None)
        state = torch.zeros(1, self.player.state_encoder.output_dimensions)
        with patch.object(self.player.policy.head, 'forward',
                          return_value=torch.tensor([scores])):
            self.player.predict_move(state, battle)
        decisions = self.player.policy_decisions.get('entropy-test', [])
        self.assertGreater(len(decisions), 0)
        recorded_entropy = decisions[-1]['entropy']
        expected_entropy = math.log(n_legal)
        self.assertAlmostEqual(recorded_entropy, expected_entropy, places=3)


# ---------------------------------------------------------------------------
# Replay parser tests
# ---------------------------------------------------------------------------

def _make_battle(replay_messages, player_role='p1', winner_name='Alice',
                  p1_name='Alice', p2_name='Bob', turn=5):
    """Build a minimal fake Battle-like object for the parser."""
    ns = SimpleNamespace(
        _replay_data=replay_messages,
        player_role=player_role,
        turn=turn,
        battle_tag='test-battle-1',
        gen=9,
    )
    return ns


class ReplayParserTests(unittest.TestCase):

    def test_winner_detection(self):
        replay = [
            ['', 'switch', 'p1a: Pikachu', 'Pikachu, L50', '100/100'],
            ['', 'switch', 'p2a: Charizard', 'Charizard, L50', '100/100'],
            ['', 'win', 'Alice'],
        ]
        battle = _make_battle(replay)
        row = parse_battle(battle, 'Alice', 'Bob', [], [])
        self.assertEqual(row['winner'], 'player1')

    def test_tie_detection(self):
        replay = [
            ['', 'switch', 'p1a: Pikachu', 'Pikachu', '100/100'],
            ['', 'switch', 'p2a: Charizard', 'Charizard', '100/100'],
            ['', 'tie'],
        ]
        battle = _make_battle(replay)
        row = parse_battle(battle, 'Alice', 'Bob', [], [])
        self.assertEqual(row['winner'], 'tie')

    def test_lead_switch_not_counted(self):
        """First switch-in for each side is the lead; must not count."""
        replay = [
            ['', 'switch', 'p1a: Pikachu', 'Pikachu', '100/100'],
            ['', 'switch', 'p2a: Charizard', 'Charizard', '100/100'],
        ]
        battle = _make_battle(replay)
        row = parse_battle(battle, 'Alice', 'Bob', [], [])
        self.assertEqual(row['p1_switches'], 0)
        self.assertEqual(row['p2_switches'], 0)

    def test_subsequent_switch_counted(self):
        """Switches after the lead are counted."""
        replay = [
            ['', 'switch', 'p1a: Pikachu', 'Pikachu', '100/100'],
            ['', 'switch', 'p2a: Charizard', 'Charizard', '100/100'],
            # Turn 2: p1 voluntarily switches
            ['', 'switch', 'p1a: Blastoise', 'Blastoise', '100/100'],
        ]
        battle = _make_battle(replay)
        row = parse_battle(battle, 'Alice', 'Bob', [], [])
        self.assertEqual(row['p1_switches'], 1)
        self.assertEqual(row['p2_switches'], 0)

    def test_drag_counted_separately(self):
        replay = [
            ['', 'switch', 'p1a: Pikachu', 'Pikachu', '100/100'],
            ['', 'switch', 'p2a: Charizard', 'Charizard', '100/100'],
            ['', 'drag', 'p1a: Blastoise', 'Blastoise', '100/100'],
        ]
        battle = _make_battle(replay)
        row = parse_battle(battle, 'Alice', 'Bob', [], [])
        self.assertEqual(row['p1_switches'], 0)
        self.assertEqual(row['p1_drags'], 1)

    def test_damaging_and_status_moves(self):
        replay = [
            ['', 'switch', 'p1a: Pikachu', 'Pikachu', '100/100'],
            ['', 'switch', 'p2a: Charizard', 'Charizard', '100/100'],
            ['', 'move', 'p1a: Pikachu', 'Thunderbolt', 'p2a: Charizard'],  # damaging
            ['', 'move', 'p1a: Pikachu', 'Stealthrock', 'p2a: Charizard'],  # status
            ['', 'move', 'p2a: Charizard', 'Flamethrower', 'p1a: Pikachu'], # damaging
        ]
        battle = _make_battle(replay)
        row = parse_battle(battle, 'Alice', 'Bob', [], [])
        self.assertEqual(row['p1_damaging_moves'], 1)
        self.assertEqual(row['p1_status_moves'], 1)
        self.assertEqual(row['p2_damaging_moves'], 1)
        self.assertEqual(row['total_moves'], 3)

    def test_super_effective_counts(self):
        replay = [
            ['', 'switch', 'p1a: Pikachu', 'Pikachu', '100/100'],
            ['', 'switch', 'p2a: Charizard', 'Charizard', '100/100'],
            ['', 'move', 'p1a: Pikachu', 'Thunderbolt', 'p2a: Charizard'],
            ['', '-supereffective', 'p2a: Charizard'],
        ]
        battle = _make_battle(replay)
        row = parse_battle(battle, 'Alice', 'Bob', [], [])
        self.assertEqual(row['p1_super_effective'], 1)

    def test_resisted_and_immune_counts(self):
        replay = [
            ['', 'switch', 'p1a: Pikachu', 'Pikachu', '100/100'],
            ['', 'switch', 'p2a: Charizard', 'Charizard', '100/100'],
            ['', 'move', 'p1a: Pikachu', 'Earthquake', 'p2a: Charizard'],
            ['', '-immune', 'p2a: Charizard'],
            ['', 'move', 'p2a: Charizard', 'Flamethrower', 'p1a: Pikachu'],
            ['', '-resisted', 'p1a: Pikachu'],
        ]
        battle = _make_battle(replay)
        row = parse_battle(battle, 'Alice', 'Bob', [], [])
        self.assertEqual(row['p1_immune'], 1)
        self.assertEqual(row['p1_non_effective'], 1)
        self.assertEqual(row['p2_not_very_effective'], 1)

    def test_ohko_move_keyword(self):
        """|-ohko| keyword registers an OHKO without requiring a subsequent faint."""
        replay = [
            ['', 'switch', 'p1a: Pikachu', 'Pikachu', '100/100'],
            ['', 'switch', 'p2a: Charizard', 'Charizard', '100/100'],
            ['', 'move', 'p1a: Pikachu', 'Fissure', 'p2a: Charizard'],
            ['', '-ohko', 'p2a: Charizard'],
            ['', 'faint', 'p2a: Charizard'],
        ]
        battle = _make_battle(replay)
        row = parse_battle(battle, 'Alice', 'Bob', [], [])
        self.assertEqual(row['p1_ohkos'], 1)
        self.assertIn('player1 Fissure OHKO', row['ohkos_detail'])

    def test_ohko_from_faint(self):
        """A damaging move followed immediately by faint of the target counts as OHKO."""
        replay = [
            ['', 'switch', 'p1a: Pikachu', 'Pikachu', '100/100'],
            ['', 'switch', 'p2a: Magikarp', 'Magikarp', '100/100'],
            ['', 'move', 'p1a: Pikachu', 'Thunderbolt', 'p2a: Magikarp'],
            ['', '-damage', 'p2a: Magikarp', '0 fnt'],
            ['', 'faint', 'p2a: Magikarp'],
        ]
        battle = _make_battle(replay)
        row = parse_battle(battle, 'Alice', 'Bob', [], [])
        self.assertEqual(row['p1_ohkos'], 1)

    def test_tera_counted(self):
        replay = [
            ['', 'switch', 'p1a: Pikachu', 'Pikachu', '100/100'],
            ['', 'switch', 'p2a: Charizard', 'Charizard', '100/100'],
            ['', '-terastallize', 'p1a: Pikachu', 'Electric'],
        ]
        battle = _make_battle(replay)
        row = parse_battle(battle, 'Alice', 'Bob', [], [])
        self.assertEqual(row['p1_tera_moves'], 1)
        self.assertEqual(row['p2_tera_moves'], 0)

    def test_condition_flags_are_0_or_1(self):
        """All condition columns must be 0 or 1 regardless of repetitions."""
        replay = [
            ['', 'switch', 'p1a: Pikachu', 'Pikachu', '100/100'],
            ['', 'switch', 'p2a: Charizard', 'Charizard', '100/100'],
            ['', '-weather', 'SunnyDay'],
            ['', '-weather', 'SunnyDay', '[upkeep]'],  # upkeep; ignored
            ['', '-sidestart', 'p2', 'move: Spikes'],
            ['', '-sidestart', 'p2', 'move: Spikes'],  # second layer; still 1
            ['', '-fieldstart', 'move: Trick Room'],
        ]
        battle = _make_battle(replay)
        row = parse_battle(battle, 'Alice', 'Bob', [], [])
        self.assertEqual(row['sunnyday'], 1)
        self.assertEqual(row['spikes'], 1)
        self.assertEqual(row['trickroom'], 1)
        # All flags are exactly 0 or 1
        for flag in ALL_CONDITION_FLAGS:
            self.assertIn(row[flag], (0, 1), msg=f"Flag {flag!r} should be 0 or 1")

    def test_unknown_condition_goes_to_other(self):
        replay = [
            ['', 'switch', 'p1a: Pikachu', 'Pikachu', '100/100'],
            ['', 'switch', 'p2a: Charizard', 'Charizard', '100/100'],
            ['', '-fieldstart', 'move: Wonderfulcondition'],
        ]
        battle = _make_battle(replay)
        row = parse_battle(battle, 'Alice', 'Bob', [], [])
        self.assertEqual(row['other_conditions'], 1)
        self.assertIn('wonderfulcondition', row['other_conditions_detail'])

    def test_weather_upkeep_ignored(self):
        replay = [
            ['', 'switch', 'p1a: Pikachu', 'Pikachu', '100/100'],
            ['', 'switch', 'p2a: Charizard', 'Charizard', '100/100'],
            ['', '-weather', 'Sandstorm', '[upkeep]'],
        ]
        battle = _make_battle(replay)
        row = parse_battle(battle, 'Alice', 'Bob', [], [])
        self.assertEqual(row['sandstorm'], 0)

    def test_policy_stats_in_row(self):
        """Policy decision lists are aggregated into per-player columns."""
        import math
        p1_decisions = [
            {'turn': 1, 'entropy': math.log(2), 'top1_prob': 0.95, 'n_legal': 2},
            {'turn': 2, 'entropy': 0.0, 'top1_prob': 1.0, 'n_legal': 1},
        ]
        replay = [
            ['', 'switch', 'p1a: Pikachu', 'Pikachu', '100/100'],
            ['', 'switch', 'p2a: Charizard', 'Charizard', '100/100'],
        ]
        battle = _make_battle(replay)
        row = parse_battle(battle, 'Alice', 'Bob', p1_decisions, [])
        self.assertEqual(row['p1_decisions'], 2)
        self.assertEqual(row['p1_top1_above_90'], 2)  # both 0.95 and 1.0 > 0.9
        self.assertEqual(row['p1_single_option_decisions'], 1)  # n_legal == 1
        expected_entropy = (math.log(2) + 0.0) / 2
        self.assertAlmostEqual(row['p1_mean_policy_entropy'], expected_entropy, places=5)


if __name__ == '__main__':
    unittest.main()


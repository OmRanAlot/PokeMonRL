import json
import sys
import tempfile
import unittest
from pathlib import Path

if not __package__:  # running this file directly
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bot.training.expectimax.get_stats import count_sets, save_sets


def make_mon(**overrides) -> dict:
    spread = {"hp": 85, "atk": 0, "def": 85, "spa": 85, "spd": 85, "spe": 85}
    return {"species": "charizard", "level": 84, "moves": ["roost", "airslash"],
            "ability": "blaze", "item": "heavydutyboots", "teraType": "Fire",
            "evs": spread, "ivs": spread} | overrides


class CountSetsTests(unittest.TestCase):
    def test_same_set_in_another_move_order_is_counted_once(self):
        sets = count_sets([[make_mon()], [make_mon(moves=["airslash", "roost"])]])
        self.assertEqual(len(sets["charizard"]), 1)
        self.assertEqual(sets["charizard"][0]["count"], 2)
        self.assertEqual(sets["charizard"][0]["evs"], (85, 0, 85, 85, 85, 85))

    def test_most_common_set_comes_first(self):
        rare, common = make_mon(item="choicespecs"), make_mon()
        sets = count_sets([[rare], [common], [common]])
        self.assertEqual([s["item"] for s in sets["charizard"]], ["heavydutyboots", "choicespecs"])

    def test_no_item_is_none(self):
        self.assertIsNone(count_sets([[make_mon(item="")]])["charizard"][0]["item"])

    def test_saved_file_is_valid_json(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "sets.json"
            save_sets(count_sets([[make_mon(), make_mon(species="ferrothorn")]]), path)
            self.assertEqual(list(json.loads(path.read_text())), ["charizard", "ferrothorn"])


if __name__ == "__main__":
    unittest.main()

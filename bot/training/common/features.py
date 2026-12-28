"""The feature/action layout every network-based bot shares, and small helpers for feature dicts."""
import json
import sys
import typing
from pathlib import Path

import torch

if not __package__:  # running this file directly
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from bot.training.common.paths import VOCAB_PATH

# Action layout - must match preprocess / BC training.
ACTION_DIM = 13
NUM_MOVES = 4
SWITCH_OFFSET = 4
NUM_SWITCHES = 5
TERA_OFFSET = 9

# Feature layout - must match PokemonEncoder / FieldEncoder numeric dims.
NUM_BENCH = 5
NUM_OPP_REVEALED = 5
PKMN_NUMERIC_DIM = 18
BOOST_STATS = ("atk", "spa", "def", "spd", "spe", "accuracy", "evasion")
BASE_STATS = ("atk", "spa", "def", "spd", "spe", "hp")
HAZARDS = ("spikes", "stealthrock", "toxicspikes", "stickyweb")

Features = dict[str, typing.Any]  # nested dict of tensors from TemplateBot.battle_features
Turn = dict[str, typing.Any]  # one stored decision
Game = list[Turn]  # one game: that player's turns in order


def load_vocab(path: Path = VOCAB_PATH) -> dict[str, int]:
    """Token -> embedding-row index mapping used by the feature encoder."""
    with Path(path).open(encoding="utf-8") as handle:
        return json.load(handle)


def collate_features(turns: list):
    """Stack per-turn feature dicts (each batch size 1) into one batch along dim 0.

    Works on nested dicts (a list of ``battle_features`` outputs) or on a list of
    tensors (e.g. a list of (1, 13) masks).
    """
    first = turns[0]
    if isinstance(first, torch.Tensor):
        return torch.cat(turns, dim=0)
    return {key: collate_features([turn[key] for turn in turns]) for key in first}


def take_rows(batch: torch.Tensor | Features,
              idx: torch.Tensor | slice) -> torch.Tensor | Features:
    """Select the same rows (dim 0) from a tensor or from every tensor in a nested feature dict."""
    if isinstance(batch, torch.Tensor):
        return batch[idx]
    return {k: take_rows(v, idx) for k, v in batch.items()}


if __name__ == "__main__":
    print(f"vocab: {len(load_vocab())} tokens")
    batch = collate_features([{"a": torch.zeros(1, 2)}, {"a": torch.ones(1, 2)}])
    print("second row of a two-turn batch:", take_rows(batch, slice(1, 2))["a"].tolist())

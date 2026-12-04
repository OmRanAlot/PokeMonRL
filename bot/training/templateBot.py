"""Shared base class for every neural-network bot (Eevee, the PPO learner, frozen snapshots).

It owns all the plumbing that has to be IDENTICAL to training:
    - the vocab (token -> embedding row) and token normalisation
    - turning a live poke-env battle into the raw feature dicts the encoders take
    - the 13 action slots (0-3 moves, 4-8 switches, 9-12 Tera moves) + the legal-action mask
    - loading a BCPolicy checkpoint

A subclass only decides WHICH slot to play by overriding ``select_action``:

    class Greedy(TemplateBot):
        def select_action(self, battle, features, mask):
            return self.policy(**features, action_mask=mask).argmax(dim=-1).item()

Features are returned RAW (dicts of index/number tensors), not encoded. That is on
purpose: PPO must store raw features and re-encode them during the update so the
embeddings get gradients. ``collate_features`` stacks stored turns into a batch.
"""

import json
import sys
from pathlib import Path

import torch
from poke_env.player import Player

REPO_ROOT = Path(__file__).resolve().parents[2]
if not __package__:
    sys.path.insert(0, str(REPO_ROOT))

from bot.data.encoder import BCPolicy

VOCAB_PATH = REPO_ROOT / "data" / "DefaultObservationSpace-v1.json"
BC_CHECKPOINT_PATH = REPO_ROOT / "bot" / "training" / "best_bc_policy.pt"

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


class TemplateBot(Player):
    def __init__(self, *args, vocab_path: Path = VOCAB_PATH,
                 device: str | torch.device = "cpu", **kwargs):
        super().__init__(*args, **kwargs)
        self.device = torch.device(device)
        self.vocab = load_vocab(vocab_path)
        self.blank = self.vocab["<blank>"]

    # ------------------------------------------------------------------ model
    def load_policy(self, path: Path = BC_CHECKPOINT_PATH) -> BCPolicy:
        """Load a BCPolicy checkpoint, checked against this bot's vocab.

        Does NOT set train()/eval() - the caller decides.
        """
        return BCPolicy.from_checkpoint(
            path, device=self.device, min_vocab_size=max(self.vocab.values()) + 1,
        )

    # ----------------------------------------------------------------- tokens
    @staticmethod
    def _token(value) -> str | None:
        if value is None:
            return None
        value = getattr(value, "name", value)
        return str(value).lower().replace("_", "").replace(" ", "").replace("-", "")

    def _index(self, value) -> int:
        return self.vocab.get(self._token(value), self.blank)

    # --------------------------------------------------------------- features
    def pokemon_features(self, mon, species_only: bool = False) -> dict:
        """PokemonEncoder kwargs for one Pokemon (or an empty slot if ``mon`` is None).

        ``species_only`` keeps just the species (used for the opponent's revealed bench).
        """
        known = None if species_only else mon
        moves = sorted(known.moves.values(), key=lambda m: m.id)[:NUM_MOVES] if known else []
        types = list(known.types)[:2] if known else []
        numeric = [0.0] * PKMN_NUMERIC_DIM
        if known is not None:
            numeric = (
                [known.current_hp_fraction]
                + [known.boosts.get(stat, 0) for stat in BOOST_STATS]
                + [known.base_stats.get(stat, 0) for stat in BASE_STATS]
                + [m.current_pp / m.max_pp if m.max_pp else 0.0 for m in moves]
                + [0.0] * (NUM_MOVES - len(moves))
            )
        features = {
            "species_idx": self._index(mon.base_species if mon else None),
            "item_idx": self._index(known.item if known else None),
            "ability_idx": self._index(known.ability if known else None),
            "status_idx": self._index(known.status if known else None),
            "tera_idx": self._index(known.tera_type if known else None),
            "type_idxs": [self._index(t) for t in types] + [self.blank] * (2 - len(types)),
            "move_idxs": [self._index(m.id) for m in moves] + [self.blank] * (NUM_MOVES - len(moves)),
            "numeric_feats": numeric,
        }
        return {
            key: torch.tensor([value], device=self.device,
                              dtype=torch.float32 if key == "numeric_feats" else torch.long)
            for key, value in features.items()
        }

    def _group_features(self, mons, slots: int, species_only: bool = False) -> dict:
        """Pad/truncate to ``slots`` Pokemon and stack to shape (1, slots, ...)."""
        mons = list(mons)[:slots]
        mons += [None] * (slots - len(mons))
        per_mon = [self.pokemon_features(mon, species_only) for mon in mons]
        return {key: torch.stack([f[key] for f in per_mon], dim=1) for key in per_mon[0]}

    def field_features(self, battle) -> dict:
        """FieldEncoder kwargs for the current battle."""
        active = battle.active_pokemon
        opponent = battle.opponent_active_pokemon
        conditions = [
            {self._token(condition) for condition in side}
            for side in (battle.side_conditions, battle.opponent_side_conditions)
        ]
        # Only terrain occupies this categorical slot; other fields have no slot.
        terrain = next((f for f in battle.fields if self._token(f).endswith("terrain")), None)
        field = {
            "format_idx": self.vocab.get(f"<{battle.format}>", self.blank),
            "weather_idx": self._index(next(iter(battle.weather), None)),
            "terrain_idx": self._index(terrain),
            "player_prev_move_idx": self._index(
                active.last_move.id if active and active.last_move else None),
            "opp_prev_move_idx": self._index(
                opponent.last_move.id if opponent and opponent.last_move else None),
            "hazards": [float(h in side) for side in conditions for h in HAZARDS],
            "scalars": [
                (6 - sum(mon.fainted for mon in battle.opponent_team.values())) / 6.0,
                float(battle.force_switch), float(battle.can_tera),
            ],
        }
        return {
            key: torch.tensor([value], device=self.device,
                              dtype=torch.float32 if key in ("hazards", "scalars") else torch.long)
            for key, value in field.items()
        }

    def battle_features(self, battle) -> dict:
        """Raw BattleStateEncoder kwargs, batch size 1.

        Feed with ``policy(**features, action_mask=mask)`` or
        ``policy.state_encoder(**features)``.
        """
        opponent = battle.opponent_active_pokemon
        bench = sorted(battle.available_switches, key=lambda mon: mon.base_species)
        preview = battle.teampreview_opponent_team or list(battle.opponent_team.values())
        opp_revealed = [mon for mon in preview
                        if opponent is None or mon.base_species != opponent.base_species]
        return {
            "field_feats": self.field_features(battle),
            "mine_active": self.pokemon_features(battle.active_pokemon),
            "mine_bench": self._group_features(bench, NUM_BENCH),
            "opp_active": self.pokemon_features(opponent),
            "opp_revealed": self._group_features(opp_revealed, NUM_OPP_REVEALED, species_only=True),
        }

    # ---------------------------------------------------------------- actions
    def build_orders(self, battle) -> list:
        """13 slots: poke-env order if legal, else None. Same slot order as training."""
        orders = [None] * ACTION_DIM
        available = {move.id: move for move in battle.available_moves}
        active = battle.active_pokemon
        moves = sorted(active.moves.values(), key=lambda m: m.id)[:NUM_MOVES] if active else []
        if not battle.force_switch:
            for slot, move in enumerate(moves):
                if move.id in available:
                    orders[slot] = self.create_order(available[move.id])
                    if battle.can_tera:
                        orders[TERA_OFFSET + slot] = self.create_order(
                            available[move.id], terastallize=True)
        switches = sorted(battle.available_switches, key=lambda mon: mon.base_species)[:NUM_SWITCHES]
        for slot, mon in enumerate(switches):
            orders[SWITCH_OFFSET + slot] = self.create_order(mon)
        return orders

    def action_mask(self, orders: list) -> torch.Tensor:
        """(1, 13) bool tensor, True where the slot is legal."""
        return torch.tensor([[order is not None for order in orders]], device=self.device)

    # --------------------------------------------------------------- decision
    def choose_move(self, battle):
        orders = self.build_orders(battle)
        # Struggle / server-default choices have no trained slot: never record these.
        if not any(order is not None for order in orders):
            return self.choose_random_move(battle)
        features = self.battle_features(battle)
        mask = self.action_mask(orders)
        slot = int(self.select_action(battle, features, mask))
        if orders[slot] is None:
            raise RuntimeError(f"select_action picked illegal slot {slot}")
        return orders[slot]

    def select_action(self, battle, features: dict, mask: torch.Tensor) -> int:
        """Override in a subclass: return the slot index (0-12) to play."""
        raise NotImplementedError

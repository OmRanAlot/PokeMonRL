import json
import logging
import sys
from pathlib import Path
from typing import Any

import torch
from poke_env.player import Player

# Support both package imports and running this file directly.
if __package__:
    from bot.data.encoder import (
        SharedEmbedding, PokemonEncoder, FieldEncoder, BattleStateEncoder, BCPolicy,
    )
else:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from data.encoder import (
        SharedEmbedding, PokemonEncoder, FieldEncoder, BattleStateEncoder, BCPolicy,
    )

PATH = Path(__file__).resolve().parents[1] / "training" / "best_bc_policy.pt"

logging.basicConfig(level=logging.WARNING)

class Eevee(Player):
    def __init__(self, *args, policy_path=PATH, battle_history_limit=1000, **kwargs):
        super().__init__(*args, **kwargs)
        if battle_history_limit <= 0:
            raise ValueError("battle_history_limit must be positive")

        # A battle object is updated in place by poke-env, so retaining the object
        # itself would not preserve previous turns. Store immutable, JSON-safe
        # snapshots instead, keyed by the Showdown battle tag.
        self.battle_history_limit = battle_history_limit
        self.battle_history = {}

        # Per-decision policy stats keyed by battle tag.  Each entry is a list of
        # dicts: {turn, entropy, top1_prob, n_legal}.  Stored here so the
        # battle stats writer can compute mean entropy and top-1 rates without
        # re-running the model.
        self.policy_decisions: dict = {}

        # get vocab
        vocab_path = Path(__file__).resolve().parents[2] / "data" / "DefaultObservationSpace-v1.json"
        with vocab_path.open(encoding="utf-8") as handle:
            self.vocab = json.load(handle)


        self.blank = self.vocab["<blank>"]

        #checkpoint to ensure the policy is good
        checkpoint = torch.load(policy_path, map_location="cpu", weights_only=True)
        if (checkpoint["action_dim"], checkpoint["pkmn_numeric_dim"],
                checkpoint["field_numeric_dim"], checkpoint["num_bench"],
                checkpoint["num_opp_revealed"]) != (13, 18, 11, 5, 5):
            raise ValueError("Checkpoint does not match the singles battle feature/action layout")
        if checkpoint["vocab_size"] <= max(self.vocab.values()):
            raise ValueError("Checkpoint embedding is smaller than the observation vocabulary")


        self.shared_embed = SharedEmbedding(checkpoint["vocab_size"], checkpoint["embed_dim"])
        self.state_encoder = BattleStateEncoder(
            FieldEncoder(self.shared_embed, numeric_dim=checkpoint["field_numeric_dim"]),
            PokemonEncoder(self.shared_embed, numeric_dim=checkpoint["pkmn_numeric_dim"]),
            num_bench=checkpoint["num_bench"],
            num_opp_revealed=checkpoint["num_opp_revealed"],
        )


        self.policy = BCPolicy(
            self.state_encoder, action_dim=checkpoint["action_dim"],
            hidden_dim=checkpoint["hidden_dim"],
        )
        self.policy.load_state_dict(checkpoint["state_dict"], strict=True)
        self.policy.eval()

    def choose_move(self, battle):
        self.track_battle_state(battle)
        #encode the state of the battle
        self.encoded_state = self.encodeBattleState(battle)
        move = self.predict_move(self.encoded_state, battle)
        print("choosing move: ", move)
        return move

    @torch.no_grad()
    def predict_move(self, encoded_state, battle):
        """Return a legal poke-env order from a single encoded battle state.

        Slots match training: moves 0-3, switches 4-8, Tera moves 9-12.
        The live battle is required to mask illegal actions and create the order.
        """
        orders = [None] * 13
        available = {move.id: move for move in battle.available_moves}
        active = battle.active_pokemon
        moves = sorted(active.moves.values(), key=lambda move: move.id)[:4] if active else []
        if not battle.force_switch:
            for slot, move in enumerate(moves):
                if move.id in available:
                    orders[slot] = self.create_order(available[move.id])
                    if battle.can_tera:
                        orders[9 + slot] = self.create_order(available[move.id], terastallize=True)
        switches = sorted(battle.available_switches, key=lambda mon: mon.base_species)[:5]
        for slot, mon in enumerate(switches):
            orders[4 + slot] = self.create_order(mon)

        # Struggle and server default choices may not have a trained action slot.
        if not any(order is not None for order in orders):
            return self.choose_random_move(battle)

        device = next(self.policy.parameters()).device
        state = encoded_state.to(device=device, dtype=torch.float32)
        if state.shape != (1, self.state_encoder.output_dimensions):
            raise ValueError("Expected one encoded battle with shape (1, output_dimensions)")
        mask = torch.tensor([[order is not None for order in orders]], device=device)
        logits = self.policy.head(state).masked_fill(~mask, float("-inf"))

        # --- policy stats ---
        n_legal = int(mask.sum().item())
        probs = torch.softmax(logits, dim=-1)
        top1_prob = float(probs.max().item())
        # Shannon entropy over legal actions (in nats); zero on trivial decisions
        legal_probs = probs[mask]
        entropy = float(-torch.sum(legal_probs * torch.log(legal_probs + 1e-12)).item())
        # Record against battle tag when the battle object supports it (not in unit tests)
        battle_tag = getattr(battle, "battle_tag", None)
        if battle_tag is not None:
            turn = getattr(battle, "turn", None)
            self.policy_decisions.setdefault(battle_tag, []).append({
                "turn": turn,
                "entropy": entropy,
                "top1_prob": top1_prob,
                "n_legal": n_legal,
            })

        return orders[logits.argmax(dim=-1).item()]

    @staticmethod
    def _token(value):
        if value is None:
            return None
        value = getattr(value, "name", value)
        return str(value).lower().replace("_", "").replace(" ", "").replace("-", "")

    def _index(self, value):
        return self.vocab.get(self._token(value), self.blank)

    @staticmethod
    def _battle_value(value: Any):
        """Convert poke-env values (including enums) into JSON-safe values."""
        if value is None or isinstance(value, (str, int, float, bool)):
            return value
        if isinstance(value, dict):
            return {str(Eevee._battle_value(key)): Eevee._battle_value(item)
                    for key, item in value.items()}
        if isinstance(value, (list, tuple, set)):
            return [Eevee._battle_value(item) for item in value]
        return getattr(value, "name", str(value))

    @staticmethod
    def _safe_attribute(obj, name, default=None):
        """Read optional poke-env properties without breaking partial battle objects."""
        try:
            return getattr(obj, name)
        except (AttributeError, IndexError, KeyError):
            return default

    def _move_battle_data(self, move):
        """Return all strategically useful public data currently known for a move."""
        if move is None:
            return None
        keys = (
            "id", "type", "category", "base_power", "accuracy", "priority",
            "current_pp", "max_pp", "status", "volatile_status", "target",
            "weather", "terrain", "side_condition", "self_switch", "force_switch",
            "drain", "heal", "recoil", "is_protect_move", "is_last_used",
        )
        return {key: self._battle_value(getattr(move, key, None)) for key in keys}

    def _pokemon_battle_data(self, pokemon):
        """Snapshot public/known Pokémon information without retaining poke-env objects."""
        if pokemon is None:
            return None
        keys = (
            "species", "base_species", "name", "active", "revealed", "fainted",
            "current_hp", "max_hp", "current_hp_fraction", "hp_status", "status",
            "status_counter", "ability", "base_ability", "item", "tera_type",
            "is_terastallized", "is_dynamaxed", "types", "base_types", "boosts",
            "stats", "base_stats", "effects", "level", "gender", "weight",
            "must_recharge", "preparing", "protect_counter", "transformed",
        )
        data = {key: self._battle_value(getattr(pokemon, key, None)) for key in keys}
        moves = getattr(pokemon, "moves", {}) or {}
        data["moves"] = [self._move_battle_data(move) for move in moves.values()]
        data["last_move"] = self._move_battle_data(getattr(pokemon, "last_move", None))
        return data

    def track_battle_state(self, battle):
        """Record a rich, JSON-serializable snapshot for the current battle request.

        Poké-env mutates ``Battle`` objects as Showdown messages arrive. This method
        therefore copies the player/opponent teams, active Pokémon, legal actions,
        field state, and result metadata rather than keeping object references. It
        returns the new snapshot so callers can immediately inspect or persist it.
        """
        battle_tag = getattr(battle, "battle_tag", None) or f"battle-{id(battle)}"
        team = getattr(battle, "team", {}) or {}
        opponent_team = getattr(battle, "opponent_team", {}) or {}
        snapshot = {
            "turn": getattr(battle, "turn", None),
            "request_id": self._battle_value((getattr(battle, "last_request", {}) or {}).get("rqid")),
            "player": {
                "bot_username": getattr(self, "username", None),
                "battle_player_username": getattr(battle, "player_username", None),
                "player_role": getattr(battle, "player_role", None),
                "opponent_role": getattr(battle, "opponent_role", None),
                "players": self._battle_value(self._safe_attribute(battle, "players", ())),
                "finished_battles": getattr(self, "n_finished_battles", 0),
                "won_battles": getattr(self, "n_won_battles", 0),
                "lost_battles": getattr(self, "n_lost_battles", 0),
                "tied_battles": getattr(self, "n_tied_battles", 0),
            },
            "format": getattr(battle, "format", None),
            "generation": getattr(battle, "gen", None),
            "in_team_preview": getattr(battle, "teampreview", False),
            "waiting": getattr(battle, "wait", False),
            "force_switch": self._battle_value(getattr(battle, "force_switch", False)),
            "trapped": self._battle_value(getattr(battle, "trapped", False)),
            "can_tera": self._battle_value(getattr(battle, "can_tera", False)),
            "used_tera": getattr(battle, "used_tera", False),
            "weather": self._battle_value(getattr(battle, "weather", {})),
            "fields": self._battle_value(getattr(battle, "fields", {})),
            "side_conditions": self._battle_value(getattr(battle, "side_conditions", {})),
            "opponent_side_conditions": self._battle_value(
                getattr(battle, "opponent_side_conditions", {})),
            "active_pokemon": self._pokemon_battle_data(getattr(battle, "active_pokemon", None)),
            "opponent_active_pokemon": self._pokemon_battle_data(
                getattr(battle, "opponent_active_pokemon", None)),
            "team": {str(identifier): self._pokemon_battle_data(pokemon)
                     for identifier, pokemon in team.items()},
            "opponent_team": {str(identifier): self._pokemon_battle_data(pokemon)
                              for identifier, pokemon in opponent_team.items()},
            "available_moves": [self._move_battle_data(move)
                                for move in (getattr(battle, "available_moves", []) or [])],
            "available_switches": [self._pokemon_battle_data(pokemon)
                                   for pokemon in (getattr(battle, "available_switches", []) or [])],
            "finished": getattr(battle, "finished", False),
            "won": getattr(battle, "won", None),
            "lost": getattr(battle, "lost", None),
            "rating": getattr(battle, "rating", None),
            "opponent_rating": getattr(battle, "opponent_rating", None),
        }
        history = self.battle_history.setdefault(battle_tag, [])
        history.append(snapshot)
        if len(history) > self.battle_history_limit:
            del history[:-self.battle_history_limit]
        return snapshot

    def _pokemon_features(self, mon, device):
        """Use the same numeric order and alphabetical move slots as training."""
        moves = sorted(mon.moves.values(), key=lambda move: move.id)[:4] if mon else []
        types = list(mon.types)[:2] if mon else []
        numeric = [0.0] * 18
        if mon is not None:
            numeric = (
                [mon.current_hp_fraction]
                + [mon.boosts.get(stat, 0) for stat in
                   ("atk", "spa", "def", "spd", "spe", "accuracy", "evasion")]
                + [mon.base_stats.get(stat, 0) for stat in
                   ("atk", "spa", "def", "spd", "spe", "hp")]
                + [move.current_pp / move.max_pp if move.max_pp else 0.0 for move in moves]
                + [0.0] * (4 - len(moves))
            )
        features = {
            "species_idx": self._index(mon.base_species if mon else None),
            "item_idx": self._index(mon.item if mon else None),
            "ability_idx": self._index(mon.ability if mon else None),
            "status_idx": self._index(mon.status if mon else None),
            "tera_idx": self._index(mon.tera_type if mon else None),
            "type_idxs": [self._index(t) for t in types] + [self.blank] * (2 - len(types)),
            "move_idxs": [self._index(move.id) for move in moves] + [self.blank] * (4 - len(moves)),
            "numeric_feats": numeric,
        }
        return {
            key: torch.tensor([value], device=device,
                              dtype=torch.float32 if key == "numeric_feats" else torch.long)
            for key, value in features.items()
        }

    @torch.no_grad()
    def encodeBattleState(self, battle, embed=None):
        """Return a (1, output_dimensions) tensor for a singles battle.

        The optional shared embedding supports the original calling convention.
        By default, uses the trained embeddings loaded from the policy checkpoint.
        """
        encoder = self.state_encoder
        if embed is not None and embed is not self.shared_embed:
            encoder = BattleStateEncoder(FieldEncoder(embed), PokemonEncoder(embed, 18)).eval()
        device = next(encoder.parameters()).device

        def group(mons, slots, species_only=False):
            mons = list(mons)[:slots]
            features = []
            for mon in mons + [None] * (slots - len(mons)):
                feats = self._pokemon_features(None if species_only else mon, device)
                if species_only and mon is not None:
                    feats["species_idx"][0] = self._index(mon.base_species)
                features.append(feats)
            return {key: torch.stack([f[key] for f in features], dim=1)
                    for key in features[0]}

        active = battle.active_pokemon
        opponent = battle.opponent_active_pokemon
        hazards = ("spikes", "stealthrock", "toxicspikes", "stickyweb")
        conditions = [
            {self._token(condition) for condition in side}
            for side in (battle.side_conditions, battle.opponent_side_conditions)
        ]
        # Only terrain occupies this categorical slot; other fields have no slot.
        terrain = next((field for field in battle.fields
                        if self._token(field).endswith("terrain")), None)
        field = {
            "format_idx": self.vocab.get(f"<{battle.format}>", self.blank),
            "weather_idx": self._index(next(iter(battle.weather), None)),
            "terrain_idx": self._index(terrain),
            "player_prev_move_idx": self._index(active.last_move.id if active and active.last_move else None),
            "opp_prev_move_idx": self._index(opponent.last_move.id if opponent and opponent.last_move else None),
            "hazards": [float(h in side) for side in conditions for h in hazards],
            "scalars": [
                (6 - sum(mon.fainted for mon in battle.opponent_team.values())) / 6.0,
                float(battle.force_switch), float(battle.can_tera),
            ],
        }
        field = {
            key: torch.tensor([value], device=device,
                              dtype=torch.float32 if key in ("hazards", "scalars") else torch.long)
            for key, value in field.items()
        }
        # Training uses available switches and species-only opponent preview slots.
        bench = sorted(battle.available_switches, key=lambda mon: mon.base_species)
        preview = battle.teampreview_opponent_team or list(battle.opponent_team.values())
        opponents = [mon for mon in preview
                     if opponent is None or mon.base_species != opponent.base_species]
        return encoder(
            field, self._pokemon_features(active, device),
            group(bench, encoder.num_bench),
            self._pokemon_features(opponent, device),
            group(opponents, encoder.num_opp_revealed, species_only=True),
        )


# Backwards-compatible name used by the existing inference tests.
MyPlayer = Eevee

if __name__ == "__main__":
    print("working")

"""battle_stats.py

Parse finished poke-env battles into per-game statistics and write a CSV and
JSON summary for a batch of n self-play games.

Public surface
--------------
parse_battle(battle, player_role, policy_decisions_p1, policy_decisions_p2)
    -> dict   (one CSV row as a flat dict)

write_results(rows, out_csv, out_json)
    Write the CSV and JSON summary for a list of row dicts.
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any

from poke_env.battle.move import Move
from poke_env.battle.move_category import MoveCategory

# ---------------------------------------------------------------------------
# Known condition names (used to build fixed 0/1 columns).  Order matches the
# column order in the output CSV so it is easy to read.
# ---------------------------------------------------------------------------

WEATHER_FLAGS = [
    "sunnyday", "raindance", "sandstorm", "snow",
    "desolateland", "primordialsea", "deltastream",
]
TERRAIN_FLAGS = [
    "electricterrain", "grassyterrain", "mistyterrain", "psychicterrain",
]
FIELD_FLAGS = ["trickroom", "magicroom", "wonderroom", "gravity"]
HAZARD_FLAGS = ["spikes", "toxicspikes", "stealthrock", "stickyweb"]
SCREEN_FLAGS = ["tailwind", "reflect", "lightscreen", "auroraveil"]
ALL_CONDITION_FLAGS = (
    WEATHER_FLAGS + TERRAIN_FLAGS + FIELD_FLAGS + HAZARD_FLAGS + SCREEN_FLAGS
)


def _normalise(name: str) -> str:
    """Lowercase, strip spaces/underscores/hyphens – mirrors poke-env token."""
    return name.lower().replace(" ", "").replace("_", "").replace("-", "")


def _move_is_damaging(move_name: str, gen: int = 9) -> bool | None:
    """Return True for Physical/Special, False for Status, None if unknown."""
    try:
        move_id = Move.retrieve_id(move_name)
        m = Move(move_id, gen=gen)
        return m.category != MoveCategory.STATUS
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Replay parser
# ---------------------------------------------------------------------------

def parse_battle(
    battle: Any,
    p1_username: str,
    p2_username: str,
    p1_decisions: list[dict],
    p2_decisions: list[dict],
) -> dict:
    """Parse one finished battle into a flat stats dict (one CSV row).

    Parameters
    ----------
    battle:
        A finished poke-env Battle object (from player1.battles).
    p1_username:
        Username of player 1.
    p2_username:
        Username of player 2.
    p1_decisions / p2_decisions:
        Lists of per-decision policy dicts for each player in this battle.
        Each entry: {turn, entropy, top1_prob, n_legal}.
    """
    replay: list[list[str]] = getattr(battle, "_replay_data", [])

    # Determine which Showdown role ("p1" / "p2") corresponds to each player.
    # battle.player_role is "p1" or "p2" from p1's perspective.
    p1_role: str = getattr(battle, "player_role", "p1") or "p1"
    p2_role: str = "p2" if p1_role == "p1" else "p1"

    # Determine winner
    winner_username: str | None = None
    tied = False
    for msg in replay:
        if len(msg) >= 2 and msg[1] == "win":
            winner_username = msg[2] if len(msg) > 2 else None
            break
        if len(msg) >= 2 and msg[1] == "tie":
            tied = True
            break

    if tied:
        winner = "tie"
    elif winner_username == p1_username:
        winner = "player1"
    elif winner_username == p2_username:
        winner = "player2"
    else:
        winner = "unknown"

    turns: int = getattr(battle, "turn", 0)

    # -----------------------------------------------------------------------
    # Per-player counters
    # -----------------------------------------------------------------------
    stats: dict[str, dict[str, int]] = {
        "player1": _empty_player_stats(),
        "player2": _empty_player_stats(),
    }
    # Condition flags (shared across both sides)
    cond_flags: dict[str, int] = {k: 0 for k in ALL_CONDITION_FLAGS}
    other_conditions: list[str] = []

    # Track lead Pokémon for each side so we don't count the opening send-in
    # as a switch.
    leads_seen: dict[str, str | None] = {p1_role: None, p2_role: None}

    # Used to detect move-then-faint OHKOs.
    last_move_user: str | None = None   # "player1" / "player2"
    last_move_name: str | None = None
    last_move_target: str | None = None
    last_move_damaging: bool | None = None

    ohko_details: list[str] = []

    gen: int = getattr(battle, "gen", 9) or 9

    for msg in replay:
        if len(msg) < 2:
            continue
        event = msg[1]

        # ------------------------------------------------------------------
        # Switch / drag
        # ------------------------------------------------------------------
        if event in ("switch", "drag"):
            side = msg[2][:2] if len(msg) > 2 else None
            mon_name = msg[2].split(": ", 1)[-1] if len(msg) > 2 else None
            if side is None:
                continue
            player = "player1" if side == p1_role else "player2"

            if event == "switch":
                if leads_seen[side] is None:
                    # First switch-in of the game for this side → lead, skip
                    leads_seen[side] = mon_name
                else:
                    stats[player]["switches"] += 1
            else:  # drag
                # drags always counted (forced out by opponent)
                stats[player]["drags"] += 1

            # A new Pokémon came in; clear pending OHKO tracking
            last_move_user = None
            last_move_name = None
            last_move_target = None
            last_move_damaging = None

        # ------------------------------------------------------------------
        # Move
        # ------------------------------------------------------------------
        elif event == "move":
            if len(msg) < 4:
                continue
            side = msg[2][:2]
            move_name = msg[3]
            target_id = msg[4] if len(msg) > 4 else None
            player = "player1" if side == p1_role else "player2"
            is_damaging = _move_is_damaging(move_name, gen)
            stats[player]["moves"] += 1
            if is_damaging is True:
                stats[player]["damaging_moves"] += 1
            elif is_damaging is False:
                stats[player]["status_moves"] += 1

            last_move_user = player
            last_move_name = move_name
            last_move_target = target_id
            last_move_damaging = is_damaging

        # ------------------------------------------------------------------
        # Effectiveness
        # ------------------------------------------------------------------
        elif event == "-supereffective":
            if last_move_user:
                stats[last_move_user]["super_effective"] += 1

        elif event == "-resisted":
            if last_move_user:
                stats[last_move_user]["not_very_effective"] += 1
                stats[last_move_user]["non_effective"] += 1

        elif event == "-immune":
            if last_move_user:
                stats[last_move_user]["immune"] += 1
                stats[last_move_user]["non_effective"] += 1

        # ------------------------------------------------------------------
        # OHKO move keyword (Fissure / Sheer Cold / Horn Drill / Guillotine)
        # ------------------------------------------------------------------
        elif event == "-ohko":
            if last_move_user and last_move_name:
                target_display = (last_move_target or "?").split(": ")[-1]
                ohko_details.append(
                    f"{last_move_user} {last_move_name} OHKO {target_display}"
                )
                stats[last_move_user]["ohkos"] += 1
                last_move_user = None  # don't double-count on faint

        # ------------------------------------------------------------------
        # Faint → OHKO detection from HP-based KO
        # ------------------------------------------------------------------
        elif event == "faint":
            if (
                last_move_user is not None
                and last_move_damaging is True
                and last_move_name is not None
            ):
                # Check that the fainted mon matches the last move target
                fainted_id = msg[2] if len(msg) > 2 else ""
                fainted_side = fainted_id[:2]
                attacked_side = (
                    p2_role if last_move_user == "player1" else p1_role
                )
                if fainted_side == attacked_side:
                    target_display = fainted_id.split(": ", 1)[-1]
                    ohko_details.append(
                        f"{last_move_user} {last_move_name} OHKO {target_display}"
                    )
                    stats[last_move_user]["ohkos"] += 1
            last_move_user = None
            last_move_name = None
            last_move_target = None
            last_move_damaging = None

        # ------------------------------------------------------------------
        # Terastallize
        # ------------------------------------------------------------------
        elif event == "-terastallize":
            side = msg[2][:2] if len(msg) > 2 else None
            if side:
                player = "player1" if side == p1_role else "player2"
                stats[player]["tera_moves"] += 1

        # ------------------------------------------------------------------
        # Weather
        # ------------------------------------------------------------------
        elif event == "-weather":
            weather_raw = msg[2] if len(msg) > 2 else ""
            # Ignore upkeep and clearing messages
            if len(msg) > 3 and msg[3] == "[upkeep]":
                continue
            if weather_raw == "none":
                continue
            key = _normalise(weather_raw)
            if key in cond_flags:
                cond_flags[key] = 1
            else:
                other_conditions.append(key)

        # ------------------------------------------------------------------
        # Field start (terrain, Trick Room, etc.)
        # ------------------------------------------------------------------
        elif event == "-fieldstart":
            field_raw = msg[2] if len(msg) > 2 else ""
            # Strip "move: " prefix that Showdown sometimes adds
            field_raw = field_raw.replace("move: ", "").replace("ability: ", "")
            key = _normalise(field_raw)
            if key in cond_flags:
                cond_flags[key] = 1
            else:
                other_conditions.append(key)

        # ------------------------------------------------------------------
        # Side conditions (hazards, screens, Tailwind)
        # ------------------------------------------------------------------
        elif event == "-sidestart":
            cond_raw = msg[3] if len(msg) > 3 else ""
            cond_raw = cond_raw.replace("move: ", "")
            key = _normalise(cond_raw)
            if key in cond_flags:
                cond_flags[key] = 1
            else:
                other_conditions.append(key)

        # ------------------------------------------------------------------
        # Clear pending KO context on any damage message
        # (e.g. residual damage from poison/sand → not an OHKO from the move)
        # ------------------------------------------------------------------
        elif event == "-damage":
            # Only clear if not directly following our last recorded move
            # (same turn, same target).  We use a sentinel: if the damage
            # target differs from our last move target, then it's residual.
            damage_target = msg[2][:2] if len(msg) > 2 else None
            attacked_side = (
                p2_role if last_move_user == "player1" else p1_role
            ) if last_move_user else None
            if damage_target != attacked_side:
                last_move_user = None
                last_move_name = None
                last_move_target = None
                last_move_damaging = None

    # -----------------------------------------------------------------------
    # Policy stats
    # -----------------------------------------------------------------------
    def _policy_stats(decisions: list[dict]) -> dict:
        if not decisions:
            return {
                "mean_policy_entropy": None,
                "decisions": 0,
                "top1_above_90": 0,
                "top1_above_90_rate": None,
                "single_option_decisions": 0,
            }
        entropies = [d["entropy"] for d in decisions]
        top1s = [d["top1_prob"] for d in decisions]
        single = sum(1 for d in decisions if d["n_legal"] == 1)
        above90 = sum(1 for p in top1s if p > 0.9)
        n = len(decisions)
        return {
            "mean_policy_entropy": sum(entropies) / n,
            "decisions": n,
            "top1_above_90": above90,
            "top1_above_90_rate": above90 / n,
            "single_option_decisions": single,
        }

    p1_pol = _policy_stats(p1_decisions)
    p2_pol = _policy_stats(p2_decisions)

    # -----------------------------------------------------------------------
    # Assemble flat row
    # -----------------------------------------------------------------------
    row: dict = {
        "battle_tag": getattr(battle, "battle_tag", ""),
        "winner": winner,
        "turns": turns,
    }
    # Per-player columns
    for pkey, prefix in [("player1", "p1"), ("player2", "p2")]:
        s = stats[pkey]
        row.update({
            f"{prefix}_switches": s["switches"],
            f"{prefix}_drags": s["drags"],
            f"{prefix}_moves": s["moves"],
            f"{prefix}_tera_moves": s["tera_moves"],
            f"{prefix}_damaging_moves": s["damaging_moves"],
            f"{prefix}_status_moves": s["status_moves"],
            f"{prefix}_super_effective": s["super_effective"],
            f"{prefix}_not_very_effective": s["not_very_effective"],
            f"{prefix}_immune": s["immune"],
            f"{prefix}_non_effective": s["non_effective"],
            f"{prefix}_ohkos": s["ohkos"],
        })
    # Totals
    row.update({
        "total_switches": stats["player1"]["switches"] + stats["player2"]["switches"],
        "total_drags": stats["player1"]["drags"] + stats["player2"]["drags"],
        "total_moves": stats["player1"]["moves"] + stats["player2"]["moves"],
        "total_tera_moves": stats["player1"]["tera_moves"] + stats["player2"]["tera_moves"],
        "total_damaging_moves": stats["player1"]["damaging_moves"] + stats["player2"]["damaging_moves"],
        "total_status_moves": stats["player1"]["status_moves"] + stats["player2"]["status_moves"],
        "total_super_effective": stats["player1"]["super_effective"] + stats["player2"]["super_effective"],
        "total_not_very_effective": stats["player1"]["not_very_effective"] + stats["player2"]["not_very_effective"],
        "total_immune": stats["player1"]["immune"] + stats["player2"]["immune"],
        "total_non_effective": stats["player1"]["non_effective"] + stats["player2"]["non_effective"],
        "total_ohkos": stats["player1"]["ohkos"] + stats["player2"]["ohkos"],
        "ohkos_detail": "; ".join(ohko_details),
    })
    # Condition flags
    row.update(cond_flags)
    other_unique = list(dict.fromkeys(other_conditions))  # deduplicate, preserve order
    row["other_conditions"] = 1 if other_unique else 0
    row["other_conditions_detail"] = "; ".join(other_unique)

    # Policy columns
    for pkey, prefix, pol in [
        ("player1", "p1", p1_pol),
        ("player2", "p2", p2_pol),
    ]:
        row.update({
            f"{prefix}_mean_policy_entropy": pol["mean_policy_entropy"],
            f"{prefix}_decisions": pol["decisions"],
            f"{prefix}_top1_above_90": pol["top1_above_90"],
            f"{prefix}_top1_above_90_rate": pol["top1_above_90_rate"],
            f"{prefix}_single_option_decisions": pol["single_option_decisions"],
        })

    return row


def _empty_player_stats() -> dict:
    return {
        "switches": 0,
        "drags": 0,
        "moves": 0,
        "tera_moves": 0,
        "damaging_moves": 0,
        "status_moves": 0,
        "super_effective": 0,
        "not_very_effective": 0,
        "immune": 0,
        "non_effective": 0,
        "ohkos": 0,
    }


# ---------------------------------------------------------------------------
# CSV + JSON writer
# ---------------------------------------------------------------------------

def write_results(
    rows: list[dict],
    out_csv: Path,
    out_json: Path,
    p1_username: str = "player1",
    p2_username: str = "player2",
) -> None:
    """Write per-game CSV and n-game summary JSON.

    Parameters
    ----------
    rows:
        List of dicts returned by parse_battle, one per finished game.
    out_csv, out_json:
        Destination file paths (created/overwritten).
    p1_username, p2_username:
        Display names embedded in the JSON summary.
    """
    out_csv = Path(out_csv)
    out_json = Path(out_json)
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    if not rows:
        return

    # --- CSV ---
    fieldnames = list(rows[0].keys())
    with out_csv.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    # --- JSON summary ---
    n_games = len(rows)
    p1_wins = sum(1 for r in rows if r["winner"] == "player1")
    p2_wins = sum(1 for r in rows if r["winner"] == "player2")
    ties = sum(1 for r in rows if r["winner"] == "tie")

    def _sum(key: str) -> int:
        return sum(int(r[key] or 0) for r in rows)

    def _mean_policy(prefix: str) -> dict:
        decisions_list = []
        top1_list = []
        for r in rows:
            d = r.get(f"{prefix}_decisions") or 0
            t = r.get(f"{prefix}_top1_above_90") or 0
            decisions_list.append(int(d))
            top1_list.append(int(t))
        total_decisions = sum(decisions_list)
        total_top1 = sum(top1_list)

        # Weighted mean entropy (avoid None rows)
        entropy_sum = 0.0
        entropy_count = 0
        for r in rows:
            e = r.get(f"{prefix}_mean_policy_entropy")
            d = int(r.get(f"{prefix}_decisions") or 0)
            if e is not None and d > 0:
                entropy_sum += e * d
                entropy_count += d

        return {
            "mean_policy_entropy": (entropy_sum / entropy_count) if entropy_count else None,
            "decisions": total_decisions,
            "top1_above_90": total_top1,
            "top1_above_90_rate": (total_top1 / total_decisions) if total_decisions else None,
        }

    p1_pol = _mean_policy("p1")
    p2_pol = _mean_policy("p2")

    # Overall: merge both players' decision pools
    overall_decisions = p1_pol["decisions"] + p2_pol["decisions"]
    overall_top1 = (p1_pol["top1_above_90"] or 0) + (p2_pol["top1_above_90"] or 0)
    overall_entropy_sum = 0.0
    overall_entropy_count = 0
    for prefix in ("p1", "p2"):
        for r in rows:
            e = r.get(f"{prefix}_mean_policy_entropy")
            d = int(r.get(f"{prefix}_decisions") or 0)
            if e is not None and d > 0:
                overall_entropy_sum += e * d
                overall_entropy_count += d
    overall_mean_entropy = (
        overall_entropy_sum / overall_entropy_count
        if overall_entropy_count else None
    )

    summary = {
        "n_games": n_games,
        "ties": ties,
        "player1": {
            "username": p1_username,
            "wins": p1_wins,
            "win_rate": p1_wins / n_games if n_games else None,
            "moves": _sum("p1_moves"),
            "tera_moves": _sum("p1_tera_moves"),
            "switches": _sum("p1_switches"),
            "damaging_moves": _sum("p1_damaging_moves"),
            "status_moves": _sum("p1_status_moves"),
            **p1_pol,
        },
        "player2": {
            "username": p2_username,
            "wins": p2_wins,
            "win_rate": p2_wins / n_games if n_games else None,
            "moves": _sum("p2_moves"),
            "tera_moves": _sum("p2_tera_moves"),
            "switches": _sum("p2_switches"),
            "damaging_moves": _sum("p2_damaging_moves"),
            "status_moves": _sum("p2_status_moves"),
            **p2_pol,
        },
        "overall": {
            "mean_policy_entropy": overall_mean_entropy,
            "decisions": overall_decisions,
            "top1_above_90": overall_top1,
            "top1_above_90_rate": (
                overall_top1 / overall_decisions if overall_decisions else None
            ),
        },
    }

    with out_json.open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)

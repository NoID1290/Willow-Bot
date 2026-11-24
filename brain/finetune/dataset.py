"""Rejection-sampled dataset builder converting brain.sqlite3 into SFT and DPO JSONL.

Only decisions with verified, measured successful outcomes (no damage, not interrupted,
not in a stuck loop, matching Willow's exact actor JSON schema) are kept for SFT.
Optional DPO preference pairs match a verified success against a verified failure in the
same `situation`.
"""

from __future__ import annotations

from collections import defaultdict
import hashlib
import json
from pathlib import Path
import sqlite3
import sys

BRAIN_DIR = Path(__file__).resolve().parents[1]
if str(BRAIN_DIR) not in sys.path:
    sys.path.insert(0, str(BRAIN_DIR))

from server import ACTIONS, SYSTEM_COMPACT, compact, validate_decision

DEFAULT_MAX_DATASET_BYTES = 32 * 1024 * 1024  # 32 MiB hard cap

# Actions whose success alone (with 0 damage) is a meaningful verified outcome even when
# net inventory count does not strictly rise (e.g. eating consumes food, placing consumes block,
# fleeing/sleeping/sheltering improves survival state).
NON_GAIN_PROGRESS_ACTIONS = frozenset({
    "craft",
    "smelt",
    "place",
    "eat",
    "sleep",
    "shelter",
    "escape",
    "attack",
    "boat",
    "portal",
    "trade",
    "chest",
    "pillar",
    "bridge",
    "tunnel",
})

# Movement actions that require a non-trivial outcome detail or inventory gain to avoid
# training on idle/no-op movement loops.
MOVEMENT_ACTIONS = frozenset({"goto", "explore", "run", "sprint", "jump", "sneak"})

STUCK_DETAIL_MARKERS = (
    "stuck",
    "loop",
    "already there",
    "no path",
    "cannot reach",
    "unreachable",
    "blocked",
    "timeout",
    "timed out",
    "cancelled",
    "canceled",
)


def _safe_json_loads(raw: str | None, default):
    if not raw or not isinstance(raw, str):
        return default
    try:
        return json.loads(raw)
    except (ValueError, TypeError):
        return default


def _reconstruct_user_prompt(
    situation_raw: str,
    inventory_raw: str,
    position_raw: str,
    goal: str,
    prompt_json: str,
) -> str:
    """Returns exact recorded actor prompt JSON when present, else reconstructs compact context."""
    if prompt_json and prompt_json.strip():
        parsed = _safe_json_loads(prompt_json, None)
        if isinstance(parsed, dict) and parsed:
            return compact(parsed)
    sit = _safe_json_loads(situation_raw, ["minecraft:overworld", [0, 0, 0], []])
    dim = sit[0] if isinstance(sit, list) and len(sit) >= 1 and isinstance(sit[0], str) else "minecraft:overworld"
    tools = sit[2] if isinstance(sit, list) and len(sit) >= 3 and isinstance(sit[2], list) else []
    inv_map = _safe_json_loads(inventory_raw, {})
    inv_list = [f"{k}={int(v)}" for k, v in sorted(inv_map.items()) if isinstance(v, (int, float)) and int(v) > 0]
    pos = _safe_json_loads(position_raw, [0, 0, 0])
    if not (isinstance(pos, list) and len(pos) == 3 and all(isinstance(v, int) for v in pos)):
        pos = [0, 0, 0]
    ctx = {
        "dimension": dim,
        "position": pos,
        "inventory": inv_list,
        "milestones": {"owned_tools": {t: int(inv_map.get(t, 1)) for t in tools}},
        "saved_goal": (goal or "Survive and gather resources.")[:160],
    }
    return compact(ctx)


def _reconstruct_decision(
    action: str,
    target: str,
    goal: str,
    hypothesis: str,
    decision_json: str,
) -> dict | None:
    """Parses and strictly validates an actor decision against Willow's exact SCHEMA."""
    raw = _safe_json_loads(decision_json, None) if decision_json else None
    if isinstance(raw, dict):
        candidate = dict(raw)
    else:
        # Legacy DB row: parse stored target (`item@x,y,z` or plain `x,y,z` or block id)
        clean_target = str(target or "")
        x, y, z = 0, 0, 0
        if "@" in clean_target:
            base, coords = clean_target.rsplit("@", 1)
            parts = coords.split(",")
            if len(parts) == 3:
                try:
                    x, y, z = int(parts[0]), int(parts[1]), int(parts[2])
                    clean_target = base
                except ValueError:
                    pass
        elif clean_target.count(",") == 2:
            parts = clean_target.split(",")
            try:
                x, y, z = int(parts[0]), int(parts[1]), int(parts[2])
                clean_target = ""
            except ValueError:
                pass
        candidate = {
            "action": str(action or ""),
            "target": clean_target,
            "x": x,
            "y": y,
            "z": z,
            "goal": str(goal or "Survive")[:160],
            "say": "",
            "memory": str(hypothesis or "")[:240],
            "waypoint": "",
        }
    # Strip any non-schema transient keys that shouldn't be trained
    allowed_keys = {"action", "target", "x", "y", "z", "goal", "say", "memory", "waypoint", "plan"}
    candidate = {k: v for k, v in candidate.items() if k in allowed_keys}
    candidate.setdefault("waypoint", "")
    candidate.setdefault("say", "")
    candidate.setdefault("memory", "")
    candidate.setdefault("goal", str(goal or "Survive")[:160])
    candidate.setdefault("target", "")
    for coord in ("x", "y", "z"):
        candidate.setdefault(coord, 0)
    try:
        validated = validate_decision(candidate)
    except (ValueError, TypeError, KeyError):
        return None
    if validated["action"] not in ACTIONS:
        return None
    return validated


def _positive_inventory_gain(delta: dict) -> bool:
    if not isinstance(delta, dict):
        return False
    return any(isinstance(v, (int, float)) and v > 0 for v in delta.values())


def _is_verified_success(
    decision: dict,
    result: dict,
    *,
    repeat_streak: int,
) -> tuple[bool, str]:
    """Applies strict rejection sampling to decide whether a decision is trainable SFT data."""
    if not isinstance(result, dict):
        return False, "missing_result"
    status = str(result.get("status", "")).strip().lower()
    if status == "interrupted":
        return False, "interrupted"
    if status != "success":
        return False, f"status_{status or 'unknown'}"

    damage = float(result.get("damage", 0) or 0)
    if damage > 0:
        return False, "took_damage"

    health_before = result.get("health_before")
    health_after = result.get("health_after")
    if (
        isinstance(health_before, (int, float))
        and isinstance(health_after, (int, float))
        and health_after < health_before
    ):
        return False, "health_dropped"

    if repeat_streak >= 3:
        return False, "stuck_loop"

    action = decision["action"]
    if action == "wait":
        return False, "idle_wait"

    detail = str(result.get("detail", "") or "").lower()
    if any(marker in detail for marker in STUCK_DETAIL_MARKERS):
        return False, "stuck_detail"

    inv_delta = result.get("inventory_change")
    gained = _positive_inventory_gain(inv_delta)

    if action in ("mine", "pickup"):
        if not gained:
            return False, "no_inventory_gain"
        return True, "ok_inventory_gain"

    if action in NON_GAIN_PROGRESS_ACTIONS:
        # Craft/smelt should normally show an inventory delta if recorded, or a clean success detail
        if action in ("craft", "smelt") and isinstance(inv_delta, dict) and inv_delta and not gained:
            return False, "craft_no_gain"
        return True, "ok_action_success"

    if action in MOVEMENT_ACTIONS:
        if gained or bool(decision.get("say")) or (detail and len(detail.strip()) >= 4):
            return True, "ok_movement_progress"
        return False, "movement_no_verified_progress"

    return False, "unclassified_action"


def _is_clean_failure(result: dict) -> bool:
    """Identifies verified negative examples suitable for the 'rejected' side of DPO pairs."""
    if not isinstance(result, dict):
        return False
    status = str(result.get("status", "")).strip().lower()
    if status == "interrupted" or not status:
        return False
    damage = float(result.get("damage", 0) or 0)
    return status != "success" or damage > 0


def build_dataset(
    db_path: Path,
    output_dir: Path,
    *,
    min_dataset_size: int = 50,
    max_examples: int = 2000,
    max_dpo_pairs: int = 1000,
    max_dataset_bytes: int = DEFAULT_MAX_DATASET_BYTES,
    build_dpo: bool = True,
) -> dict:
    """Builds deduplicated, rejection-sampled SFT JSONL (and optional DPO JSONL) from brain.sqlite3."""
    db_path = Path(db_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    sft_path = output_dir / "sft.jsonl"
    dpo_path = output_dir / "dpo.jsonl"

    if not db_path.is_file():
        return {
            "ok": False,
            "error": f"Database not found: {db_path}",
            "total_decisions": 0,
            "accepted_sft": 0,
            "dpo_pairs": 0,
            "meets_min_dataset": False,
            "min_dataset_size": int(min_dataset_size),
            "sft_path": str(sft_path),
            "dpo_path": str(dpo_path),
            "rejected_reasons": {},
        }

    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        cols = {row[1] for row in conn.execute("PRAGMA table_info(decision_context)").fetchall()}
        has_rich = "prompt_json" in cols and "decision_json" in cols
        if has_rich:
            rows = conn.execute("""
                SELECT d.id, d.created, d.action, d.target, d.goal, d.hypothesis, d.result,
                       c.situation, c.inventory, c.position, c.prompt_json, c.decision_json
                FROM decisions d
                LEFT JOIN decision_context c ON d.id = c.id
                WHERE d.result IS NOT NULL
                ORDER BY d.created ASC
            """).fetchall()
        else:
            rows = conn.execute("""
                SELECT d.id, d.created, d.action, d.target, d.goal, d.hypothesis, d.result,
                       c.situation, c.inventory, c.position, '', ''
                FROM decisions d
                LEFT JOIN decision_context c ON d.id = c.id
                WHERE d.result IS NOT NULL
                ORDER BY d.created ASC
            """).fetchall()
    finally:
        conn.close()

    rejected_reasons: dict[str, int] = defaultdict(int)
    sft_records: list[dict] = []
    seen_sft: set[str] = set()
    # Track per-situation successes and failures for optional DPO pairs
    by_situation_good: dict[str, list[tuple[str, str, dict]]] = defaultdict(list)
    by_situation_bad: dict[str, list[tuple[str, str, dict]]] = defaultdict(list)

    # Detect consecutive stuck-loop repetitions in chronological order
    prev_sig = None
    repeat_streak = 0

    for row in rows:
        (
            _dec_id,
            _created,
            action,
            target,
            goal,
            hypothesis,
            result_raw,
            situation_raw,
            inventory_raw,
            position_raw,
            prompt_json,
            decision_json,
        ) = row

        result = _safe_json_loads(result_raw, None)
        if not isinstance(result, dict):
            rejected_reasons["invalid_result_json"] += 1
            continue

        decision = _reconstruct_decision(action, target, goal, hypothesis, decision_json)
        if decision is None:
            rejected_reasons["invalid_actor_schema"] += 1
            continue

        sit_key = situation_raw or "unknown"
        sig = (sit_key, decision["action"], decision["target"])
        inv_delta = result.get("inventory_change")
        if sig == prev_sig and not _positive_inventory_gain(inv_delta):
            repeat_streak += 1
        else:
            prev_sig = sig
            repeat_streak = 1

        user_text = _reconstruct_user_prompt(
            sit_key, inventory_raw or "{}", position_raw or "[0,0,0]", decision["goal"], prompt_json or ""
        )
        assistant_text = compact(decision)

        accepted, reason = _is_verified_success(decision, result, repeat_streak=repeat_streak)
        if accepted:
            dedup_hash = hashlib.sha256(f"{sit_key}|{user_text}|{assistant_text}".encode("utf-8")).hexdigest()
            if dedup_hash in seen_sft:
                rejected_reasons["duplicate"] += 1
            else:
                seen_sft.add(dedup_hash)
                sft_records.append({
                    "messages": [
                        {"role": "system", "content": SYSTEM_COMPACT},
                        {"role": "user", "content": user_text},
                        {"role": "assistant", "content": assistant_text},
                    ]
                })
                if sit_key != "unknown":
                    by_situation_good[sit_key].append((user_text, assistant_text, decision))
        else:
            rejected_reasons[reason] += 1
            if build_dpo and sit_key != "unknown" and _is_clean_failure(result):
                by_situation_bad[sit_key].append((user_text, assistant_text, decision))

    # Keep the most recent verified examples up to max_examples and max_dataset_bytes
    if len(sft_records) > max_examples:
        sft_records = sft_records[-max_examples:]

    written_sft = 0
    sft_bytes = 0
    with sft_path.open("w", encoding="utf-8") as handle:
        for rec in sft_records:
            line = json.dumps(rec, ensure_ascii=True, separators=(",", ":")) + "\n"
            line_bytes = len(line.encode("utf-8"))
            if sft_bytes + line_bytes > max_dataset_bytes:
                break
            handle.write(line)
            sft_bytes += line_bytes
            written_sft += 1

    # Build optional DPO preference pairs (same situation, verified success vs verified failure)
    written_dpo = 0
    dpo_bytes = 0
    if build_dpo:
        seen_dpo: set[str] = set()
        dpo_records: list[dict] = []
        for sit_key, goods in by_situation_good.items():
            bads = by_situation_bad.get(sit_key)
            if not bads:
                continue
            for good_user, good_asst, good_dec in goods:
                for _bad_user, bad_asst, bad_dec in bads:
                    if good_dec["action"] == bad_dec["action"] and good_dec["target"] == bad_dec["target"]:
                        continue
                    pair_key = hashlib.sha256(f"{sit_key}|{good_asst}|{bad_asst}".encode("utf-8")).hexdigest()
                    if pair_key in seen_dpo:
                        continue
                    seen_dpo.add(pair_key)
                    dpo_records.append({
                        "prompt": [
                            {"role": "system", "content": SYSTEM_COMPACT},
                            {"role": "user", "content": good_user},
                        ],
                        "chosen": [{"role": "assistant", "content": good_asst}],
                        "rejected": [{"role": "assistant", "content": bad_asst}],
                    })
                    if len(dpo_records) >= max_dpo_pairs:
                        break
                if len(dpo_records) >= max_dpo_pairs:
                    break
            if len(dpo_records) >= max_dpo_pairs:
                break

        with dpo_path.open("w", encoding="utf-8") as handle:
            for rec in dpo_records:
                line = json.dumps(rec, ensure_ascii=True, separators=(",", ":")) + "\n"
                line_bytes = len(line.encode("utf-8"))
                if dpo_bytes + line_bytes > max_dataset_bytes:
                    break
                handle.write(line)
                dpo_bytes += line_bytes
                written_dpo += 1

    return {
        "ok": True,
        "total_decisions": len(rows),
        "accepted_sft": written_sft,
        "sft_bytes": sft_bytes,
        "dpo_pairs": written_dpo,
        "dpo_bytes": dpo_bytes,
        "meets_min_dataset": written_sft >= int(min_dataset_size),
        "min_dataset_size": int(min_dataset_size),
        "sft_path": str(sft_path),
        "dpo_path": str(dpo_path) if build_dpo else "",
        "rejected_reasons": dict(sorted(rejected_reasons.items())),
    }

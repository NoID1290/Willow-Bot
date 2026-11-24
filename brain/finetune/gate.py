"""Promotion gate, benchmark + live-brain smoke evaluation, and one-command rollback.

A fine-tuned model (`willow-<world>-vN`) is promoted ONLY when it passes a live-brain
smoke check (including automatic `modelprofile.py` inspection via `/api/show`) AND beats
the current active model on validity rate and success rate without regressing validity.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import time

BRAIN_DIR = Path(__file__).resolve().parents[1]
if str(BRAIN_DIR) not in sys.path:
    sys.path.insert(0, str(BRAIN_DIR))

from benchmark import benchmark as run_core_benchmark
from server import Brain, DecisionRejected, unload_active_model
from .config import DEFAULT_OLLAMA
from .deploy import load_registry, save_registry


def summarize_benchmark(report: dict) -> dict:
    """Computes normalized validity_rate and success_rate from a benchmark.py result dict."""
    total = int(report.get("total", 0) or 0)
    passed = int(report.get("passed", 0) or 0)
    invalid = int(report.get("invalid_actions_count", 0) or 0)
    rejected = int(report.get("rejected_actions_count", 0) or 0)
    valid = max(0, total - invalid - rejected)
    return {
        "model": report.get("model", ""),
        "total": total,
        "valid": valid,
        "passed": passed,
        "validity_rate": round(valid / total, 4) if total > 0 else 0.0,
        "success_rate": round(passed / total, 4) if total > 0 else 0.0,
        "warm_avg_latency_s": float(report.get("warm_avg_latency_s", 0.0) or 0.0),
    }


def live_brain_smoke_check(
    model: str,
    *,
    ollama_url: str = DEFAULT_OLLAMA,
    rag_enabled: bool = True,
) -> dict:
    """Runs a real Brain.decide() smoke test and confirms modelprofile auto-detects the model."""
    obs = {
        "position": [0, 65, 0],
        "dimension": "minecraft:overworld",
        "health": 20,
        "food": 20,
        "time": 1200,
        "inventory": ["minecraft:oak_planks=4"],
        "craftable": ["minecraft:crafting_table"],
        "nearby_blocks": [{"id": "minecraft:oak_log", "at": [3, 65, 1], "reachable": True}],
        "entities": [],
        "chat": ["Craft a crafting table now."],
        "last_result": {},
    }
    started = time.monotonic()
    with tempfile.TemporaryDirectory() as tmp:
        brain = Brain(
            Path(tmp) / "smoke.sqlite3",
            model=model,
            ollama=ollama_url,
            planning=False,
            rag_enabled=rag_enabled,
        )
        try:
            profile = brain.ensure_profile(timeout=30)
            dec = brain.decide(obs)
            return {
                "ok": True,
                "seconds": round(time.monotonic() - started, 3),
                "action": dec.get("action"),
                "target": dec.get("target"),
                "profile_architecture": (profile or {}).get("architecture"),
                "profile_context": (profile or {}).get("context"),
                "profile_rag_top_k": (profile or {}).get("rag_top_k"),
            }
        except (DecisionRejected, ValueError, KeyError, TypeError, OSError) as exc:
            return {
                "ok": False,
                "seconds": round(time.monotonic() - started, 3),
                "error": f"{type(exc).__name__}: {exc}",
            }
        finally:
            brain.close()


def should_promote(current_summary: dict, candidate_summary: dict, candidate_smoke: dict) -> tuple[bool, str]:
    """Strict promotion rule: candidate must pass smoke test and beat current on validity & success.

    - If current validity_rate < 1.0: candidate must strictly improve BOTH validity_rate and success_rate.
    - If current validity_rate == 1.0 (ceiling): candidate must maintain 1.0 validity_rate AND strictly
      improve success_rate.
    """
    if not candidate_smoke or not candidate_smoke.get("ok"):
        return False, f"Candidate failed live-brain smoke test: {(candidate_smoke or {}).get('error', 'unknown')}"
    if int(candidate_summary.get("total", 0)) <= 0:
        return False, "Candidate benchmark produced 0 cases"

    cur_v = float(current_summary.get("validity_rate", 0.0))
    cand_v = float(candidate_summary.get("validity_rate", 0.0))
    cur_s = float(current_summary.get("success_rate", 0.0))
    cand_s = float(candidate_summary.get("success_rate", 0.0))

    if cand_v < cur_v:
        return False, f"Validity regressed ({cand_v:.1%} < {cur_v:.1%})"
    if cur_v < 1.0 and cand_v <= cur_v:
        return False, f"Validity did not improve ({cand_v:.1%} <= {cur_v:.1%})"
    if cand_s <= cur_s:
        return False, f"Success rate did not improve ({cand_s:.1%} <= {cur_s:.1%})"
    return (
        True,
        f"Promoted: validity {cur_v:.1%} -> {cand_v:.1%}, success {cur_s:.1%} -> {cand_s:.1%}",
    )


def active_model_file(world_dir: Path) -> Path:
    return Path(world_dir) / "finetune" / "active-model.txt"


def evaluate_and_promote(
    world_dir: Path,
    current_model: str,
    candidate_model: str,
    run_dir: Path,
    *,
    ollama_url: str = DEFAULT_OLLAMA,
    turns_per_case: int = 1,
    benchmark_fn=None,
    smoke_fn=None,
) -> dict:
    """Benchmarks current vs candidate, runs live-brain smoke test, and promotes only on improvement."""
    world_dir = Path(world_dir)
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    bench = benchmark_fn or (lambda m: run_core_benchmark(m, full_loop=False, turns_per_case=turns_per_case))
    smoke = smoke_fn or (lambda m: live_brain_smoke_check(m, ollama_url=ollama_url))

    # Evaluate one model at a time and unload between runs to respect the 12 GB VRAM budget.
    cur_raw = bench(current_model)
    cur_summary = summarize_benchmark(cur_raw)
    if benchmark_fn is None:
        unload_active_model(model=current_model, ollama=ollama_url)

    cand_raw = bench(candidate_model)
    cand_summary = summarize_benchmark(cand_raw)
    cand_smoke = smoke(candidate_model)
    if benchmark_fn is None:
        unload_active_model(model=candidate_model, ollama=ollama_url)

    promoted, reason = should_promote(cur_summary, cand_summary, cand_smoke)

    eval_report = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "current_model": current_model,
        "candidate_model": candidate_model,
        "current_summary": cur_summary,
        "candidate_summary": cand_summary,
        "candidate_smoke": cand_smoke,
        "promoted": promoted,
        "reason": reason,
        "current_raw": cur_raw,
        "candidate_raw": cand_raw,
    }
    eval_path = run_dir / "eval.json"
    eval_path.write_text(json.dumps(eval_report, indent=2) + "\n", encoding="utf-8")

    registry = load_registry(world_dir)
    if not registry.get("base_model"):
        registry["base_model"] = current_model
    for entry in registry.get("versions", []):
        if entry.get("tag") == candidate_model:
            entry["status"] = "promoted" if promoted else "rejected"
            entry["eval_path"] = str(eval_path)
            entry["metrics"] = cand_summary
            entry["promotion_reason"] = reason

    if promoted:
        prev = registry.get("active_model") or current_model
        if prev and prev != candidate_model:
            registry.setdefault("previous_models", []).append(prev)
        registry["active_model"] = candidate_model
        active_model_file(world_dir).parent.mkdir(parents=True, exist_ok=True)
        active_model_file(world_dir).write_text(candidate_model + "\n", encoding="utf-8")
    else:
        if not registry.get("active_model"):
            registry["active_model"] = current_model

    save_registry(world_dir, registry)
    return {
        "promoted": promoted,
        "reason": reason,
        "active_model": registry["active_model"],
        "eval_path": str(eval_path),
        "current_summary": cur_summary,
        "candidate_summary": cand_summary,
        "candidate_smoke": cand_smoke,
    }


def rollback(world_dir: Path) -> dict:
    """One-command rollback to the previous active model (preserving all version records)."""
    world_dir = Path(world_dir)
    registry = load_registry(world_dir)
    current = registry.get("active_model") or ""
    previous_stack = list(registry.get("previous_models") or [])
    target = ""
    while previous_stack:
        cand = previous_stack.pop()
        if cand and cand != current:
            target = cand
            break
    if not target:
        base = registry.get("base_model") or ""
        if base and base != current:
            target = base
        else:
            return {
                "ok": False,
                "message": "No previous model version available to roll back to.",
                "active_model": current,
            }

    for entry in registry.get("versions", []):
        if entry.get("tag") == current and entry.get("status") == "promoted":
            entry["status"] = "rolled_back"
        elif entry.get("tag") == target:
            entry["status"] = "promoted"

    registry["active_model"] = target
    registry["previous_models"] = previous_stack
    registry["last_rollback_at"] = time.time()
    save_registry(world_dir, registry)

    am_path = active_model_file(world_dir)
    am_path.parent.mkdir(parents=True, exist_ok=True)
    am_path.write_text(target + "\n", encoding="utf-8")
    return {
        "ok": True,
        "rolled_back_from": current,
        "active_model": target,
        "message": f"Rolled back from {current or '(none)'} to {target}.",
    }

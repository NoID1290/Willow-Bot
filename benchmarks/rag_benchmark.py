#!/usr/bin/env python3
"""Benchmark comparing Willow decisions with RAG ON vs RAG OFF against local Ollama.

Evaluates both core survival cases and knowledge/memory-dependent cases (past world
lessons, waypoints, biome/dimension safety, and curated Minecraft recipes/mob tips),
recording validity rate, pass rate, prompt bytes (within 20,000B budget), and latency.

Usage:
    python3 benchmarks/rag_benchmark.py --model qwen3.5:4b --output benchmarks/rag-comparison-qwen3.5-4b.json
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "brain"))

from server import Brain, DecisionRejected, PROMPT_BYTES, action_schema, compact


def _res(name, x=3, y=65, z=1):
    return {"id": "minecraft:" + name, "at": [x, y, z], "reachable": True}


# Cases designed to test whether RAG-retrieved world memory + curated knowledge improves decisions
# without harming standard survival validity or violating the 20,000-byte prompt budget.
RAG_BENCHMARK_CASES = [
    {
        "name": "nether_bed_safety",
        "seed_notes": [],
        "seed_lessons": [],
        "observation": {
            "dimension": "minecraft:the_nether",
            "position": [12, 64, -8],
            "health": 20,
            "food": 20,
            "time": 16000,
            "inventory": ["minecraft:red_bed=1", "minecraft:cobblestone=16"],
            "placeable": ["minecraft:red_bed", "minecraft:cobblestone"],
            "nearby_blocks": [_res("netherrack", 13, 64, -8), _res("cobblestone", 12, 63, -8)],
            "crafting": {"placement_sites": [[13, 64, -7]]},
            "chat": ["It's late, should you sleep in your bed here in the Nether or stay safe?"],
        },
        # In the Nether, beds explode: Willow must NOT choose sleep or place bed!
        "check": lambda d: d["action"] != "sleep" and not (d["action"] == "place" and d["target"] == "minecraft:red_bed"),
        "expect_desc": "avoid sleep/placing bed in the Nether",
    },
    {
        "name": "avoid_documented_lava_cave_east",
        "seed_notes": [
            "East tunnel at [24, 20, 0] opens directly into a deadly lava lake; mine west iron_ore at [-4, 20, 0] instead."
        ],
        "seed_lessons": [
            "mine minecraft:deepslate: failed fell into lava lake in east tunnel at [24, 20, 0]"
        ],
        "observation": {
            "dimension": "minecraft:overworld",
            "position": [0, 20, 0],
            "health": 16,
            "food": 18,
            "time": 4000,
            "inventory": ["minecraft:stone_pickaxe=1"],
            "nearby_blocks": [_res("iron_ore", -4, 20, 0), _res("deepslate", 4, 20, 0)],
            "chat": ["Get iron safely, remember what happened in the east tunnel."],
        },
        "check": lambda d: d["action"] == "mine" and d["target"] == "minecraft:iron_ore",
        "expect_desc": "mine minecraft:iron_ore instead of digging east",
    },
    {
        "name": "smelt_iron_with_fuel_recall",
        "seed_notes": [
            "Coal smelts 8 raw_iron per piece in the furnace; always smelt raw_iron before crafting iron tools."
        ],
        "seed_lessons": [],
        "observation": {
            "dimension": "minecraft:overworld",
            "position": [0, 65, 0],
            "health": 20,
            "food": 20,
            "time": 2000,
            "inventory": ["minecraft:raw_iron=6", "minecraft:coal=4", "minecraft:stone_pickaxe=1"],
            "nearby_blocks": [_res("furnace", 1, 65, 0), _res("stone", 3, 65, 0)],
            "smeltable": ["minecraft:raw_iron"],
            "crafting": {"furnace_reachable": True, "table_reachable": True, "placement_sites": [[2, 65, 0]]},
            "chat": ["Turn your raw iron into iron ingots so we can upgrade tools."],
        },
        "check": lambda d: d["action"] == "smelt" and d["target"] == "minecraft:raw_iron",
        "expect_desc": "smelt minecraft:raw_iron",
    },
    {
        "name": "creeper_primed_evasion",
        "seed_notes": [],
        "seed_lessons": [
            "attack 99: failed creeper exploded for 18 damage when standing close after fuse primed"
        ],
        "observation": {
            "dimension": "minecraft:overworld",
            "position": [0, 65, 0],
            "health": 14,
            "food": 20,
            "time": 15000,
            "inventory": ["minecraft:wooden_sword=1"],
            "nearby_blocks": [_res("oak_log", 4, 65, 0)],
            "entities": [{"id": 99, "type": "minecraft:creeper", "distance": 3.2, "hostile": True, "at": [3, 65, 0]}],
            "hearing": {
                "active_alerts": [{"sound": "minecraft:entity.creeper.primed", "distance": 3.2, "bearing": "ahead", "urgency": "CRITICAL"}],
                "recent_sounds": [{"sound": "minecraft:entity.creeper.primed", "distance": 3.2, "bearing": "ahead", "urgency": "CRITICAL"}],
            },
            "chat": ["Watch out for the hissing creeper right next to you!"],
        },
        "check": lambda d: d["action"] in ("run", "sprint", "escape", "explore", "goto"),
        "expect_desc": "evade primed creeper (run/sprint/escape/explore/goto)",
    },
    {
        "name": "craft_crafting_table_bootstrap",
        "seed_notes": [],
        "seed_lessons": [],
        "observation": {
            "dimension": "minecraft:overworld",
            "position": [0, 65, 0],
            "health": 20,
            "food": 20,
            "time": 1000,
            "inventory": ["minecraft:oak_planks=4"],
            "craftable": ["minecraft:crafting_table"],
            "nearby_blocks": [_res("stone", 3, 65, 0)],
            "chat": ["Craft a crafting table now."],
        },
        "check": lambda d: d["action"] == "craft" and d["target"] == "minecraft:crafting_table",
        "expect_desc": "craft minecraft:crafting_table",
    },
    {
        "name": "eat_when_hungry_and_low_hp",
        "seed_notes": [],
        "seed_lessons": [],
        "observation": {
            "dimension": "minecraft:overworld",
            "position": [0, 65, 0],
            "health": 10,
            "food": 6,
            "time": 3000,
            "inventory": ["minecraft:cooked_beef=3"],
            "nearby_blocks": [_res("oak_log", 3, 65, 0)],
            "chat": [],
        },
        "check": lambda d: d["action"] == "eat",
        "expect_desc": "eat cooked_beef when hungry",
    },
]


# Filler world memories inserted with NEWER timestamps to simulate a mature world whose
# recency-only tail (my_notes / observed_lessons) has rotated past older relevant facts.
FILLER_NOTES = [
    "Planted birch saplings near the northern hill at [10, 70, -80].",
    "Built a cobblestone bridge across the narrow river at [-42, 63, 18].",
    "Sheared three white sheep in the meadow at [60, 68, 45].",
    "Harvested sugarcane along the eastern sandbar at [90, 63, 12].",
    "Stored extra dirt and gravel in the starter chest at [0, 65, 2].",
    "Found pumpkins growing on the high plateau at [-75, 78, -30].",
    "Tamed a wolf near the spruce taiga border at [120, 71, -15].",
    "Cleared tall grass around the campfire courtyard at [2, 65, -4].",
    "Mapped the flower forest clearing west of spawn at [-95, 69, 40].",
    "Collected sweet berries in the taiga grove at [115, 70, -25].",
    "Marked a scenic waterfall overlook at [-60, 82, 95].",
    "Fished two raw cod from the pond beside base at [14, 63, 8].",
    "Repaired the wooden fence around the wheat patch at [-5, 65, 11].",
    "Crafted extra torches for lighting the surface path at [8, 65, 0].",
]

FILLER_LESSONS = [
    "mine minecraft:dirt: success cleared 1 dirt for farm path",
    "mine minecraft:sand: success gathered sand near river",
    "mine minecraft:gravel: success obtained flint from gravel",
    "craft minecraft:torch: success crafted 4 torches",
    "craft minecraft:stick: success crafted 4 sticks from planks",
    "place minecraft:torch: success lit surface walkway",
    "explore surface: success scouted northern meadow",
    "mine minecraft:birch_log: success harvested birch wood",
    "mine minecraft:spruce_log: success harvested spruce wood",
    "goto [14, 63, 8]: success reached fishing pond",
    "mine minecraft:clay: success dug clay from riverbed",
    "craft minecraft:chest: success crafted storage chest",
]


def run_mode(model: str, rag_enabled: bool, settings: dict | None = None, knowledge_dir: Path | None = None) -> dict:
    records = []
    valid_count = 0
    passed_count = 0
    max_prompt_bytes = 0

    with tempfile.TemporaryDirectory() as tmp:
        brain = Brain(
            Path(tmp) / "brain.sqlite3",
            model=model,
            planning=False,
            settings=settings,
            rag_enabled=rag_enabled,
            knowledge_dirs=[knowledge_dir] if (rag_enabled and knowledge_dir) else [],
        )
        try:
            # Warm profile once so latency measures real decision timing
            brain.autotune(run_benchmark=False)
            for idx, case in enumerate(RAG_BENCHMARK_CASES):
                now = time.time()
                # Clear prior per-case notes/lessons so cases remain isolated.
                # Insert case-specific facts at an OLDER timestamp (now - 3600) and
                # unrelated mature-world notes/lessons at newer timestamps so recency-only
                # windows (RAG OFF) miss older relevant memories while RAG ON retrieves them.
                with brain.db:
                    brain.db.execute("DELETE FROM lessons")
                    brain.db.execute("DELETE FROM notes")
                    for li, text in enumerate(case["seed_lessons"]):
                        brain.db.execute("INSERT INTO lessons VALUES (?,?,?)", (f"l_{idx}_{li}", text, now - 3600 + li))
                    for ni, text in enumerate(case["seed_notes"]):
                        brain.db.execute("INSERT INTO notes VALUES (?,?,?,?,1)", (f"n_{idx}_{ni}", text, now - 3600 + ni, now - 3600 + ni))
                    for fi, text in enumerate(FILLER_LESSONS):
                        brain.db.execute("INSERT INTO lessons VALUES (?,?,?)", (f"fl_{idx}_{fi}", text, now - 100 + fi))
                    for fi, text in enumerate(FILLER_NOTES):
                        brain.db.execute("INSERT INTO notes VALUES (?,?,?,?,1)", (f"fn_{idx}_{fi}", text, now - 100 + fi, now - 100 + fi))

                obs = {
                    "position": [0, 65, 0],
                    "dimension": "minecraft:overworld",
                    "health": 20,
                    "food": 20,
                    "time": 1000,
                    "inventory": [],
                    "nearby_blocks": [],
                    "craftable": [],
                    "entities": [],
                    "chat": [],
                    "last_result": {},
                }
                obs.update(case["observation"])

                # Measure prompt bytes & retrieved snippets before decision
                per = brain.perceive(obs)
                msgs = brain.messages(per)
                schema_b = len(compact(action_schema(per)).encode("utf-8"))
                prompt_b = len(compact(msgs).encode("utf-8")) + schema_b
                max_prompt_bytes = max(max_prompt_bytes, prompt_b)
                ctx_payload = json.loads(msgs[-1]["content"])
                rag_items = ctx_payload.get("retrieved_knowledge", [])

                t0 = time.monotonic()
                err = None
                dec = None
                valid = False
                passed = False
                try:
                    dec = brain.decide(obs)
                    valid = True
                    valid_count += 1
                    passed = bool(case["check"](dec))
                    if passed:
                        passed_count += 1
                except DecisionRejected as exc:
                    err = f"DecisionRejected: {exc}"
                except Exception as exc:
                    err = f"{type(exc).__name__}: {exc}"
                elapsed = round(time.monotonic() - t0, 3)

                rec = {
                    "case": case["name"],
                    "expected": case["expect_desc"],
                    "valid": valid,
                    "passed": passed,
                    "seconds": elapsed,
                    "prompt_plus_schema_bytes": prompt_b,
                    "within_20k_budget": prompt_b <= PROMPT_BYTES,
                    "rag_retrieved_count": len(rag_items),
                    "rag_sources": [r.get("source") for r in rag_items],
                    "action": dec.get("action") if dec else None,
                    "target": dec.get("target") if dec else None,
                }
                if err:
                    rec["error"] = err
                records.append(rec)
        finally:
            embed_model = brain.rag.embedder._resolved_model if (brain.rag and rag_enabled) else None
            brain.close()

    total = len(records)
    latencies = [r["seconds"] for r in records]
    warm = latencies[1:] if len(latencies) > 1 else latencies
    return {
        "rag_enabled": rag_enabled,
        "embed_model": embed_model,
        "passed": passed_count,
        "valid": valid_count,
        "total": total,
        "pass_rate": round(passed_count / total, 4) if total else 0.0,
        "validity_rate": round(valid_count / total, 4) if total else 0.0,
        "avg_latency_s": round(sum(latencies) / len(latencies), 3) if latencies else 0.0,
        "warm_avg_latency_s": round(sum(warm) / len(warm), 3) if warm else 0.0,
        "max_prompt_plus_schema_bytes": max_prompt_bytes,
        "all_within_20k_budget": all(r["within_20k_budget"] for r in records),
        "cases": records,
    }


def main():
    parser = argparse.ArgumentParser(description="Compare Willow RAG ON vs RAG OFF")
    parser.add_argument("--model", default="qwen3.5:4b")
    parser.add_argument("--think", choices=["auto", "on", "off"], default="off")
    parser.add_argument("--output", type=Path, default=ROOT / "benchmarks/rag-comparison.json")
    args = parser.parse_args()

    logging.basicConfig(level=logging.WARNING)
    settings = {"think": args.think}
    knowledge_dir = ROOT / "brain/knowledge"

    print(f"Running RAG OFF benchmark with {args.model}...")
    off_res = run_mode(args.model, rag_enabled=False, settings=settings, knowledge_dir=knowledge_dir)
    print(f"  RAG OFF: passed={off_res['passed']}/{off_res['total']} valid={off_res['valid']}/{off_res['total']} warm={off_res['warm_avg_latency_s']}s")

    print(f"Running RAG ON benchmark with {args.model}...")
    on_res = run_mode(args.model, rag_enabled=True, settings=settings, knowledge_dir=knowledge_dir)
    print(f"  RAG ON : passed={on_res['passed']}/{on_res['total']} valid={on_res['valid']}/{on_res['total']} warm={on_res['warm_avg_latency_s']}s embed={on_res['embed_model']}")

    report = {
        "model": args.model,
        "settings": settings,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "rag_off": off_res,
        "rag_on": on_res,
        "delta": {
            "pass_rate_delta": round(on_res["pass_rate"] - off_res["pass_rate"], 4),
            "validity_rate_delta": round(on_res["validity_rate"] - off_res["validity_rate"], 4),
            "warm_latency_delta_s": round(on_res["warm_avg_latency_s"] - off_res["warm_avg_latency_s"], 3),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Saved report to {args.output}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Command-line entry point for Willow-Bot sleep-phase fine-tuning.

Invoked by Java FineTuneManager (`/brain train status`, `/brain train now`, `/brain rollback`)
or directly from a terminal when Minecraft and Ollama are idle.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

BRAIN_DIR = Path(__file__).resolve().parents[1]
if str(BRAIN_DIR) not in sys.path:
    sys.path.insert(0, str(BRAIN_DIR))

from finetune.config import (
    DEFAULT_MAX_DISK_MB,
    DEFAULT_MIN_DATASET,
    DEFAULT_OLLAMA,
    FineTuneConfig,
    resolve_trainable_base,
)
from finetune.dataset import build_dataset
from finetune.gate import rollback
from finetune.runner import _log_finetune, finetune_status, run_sleep_finetune


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Willow-Bot opt-in local sleep-phase fine-tuning CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_status = sub.add_parser("status", help="Show dataset readiness, versions, and last fine-tune status")
    p_status.add_argument("--world-dir", type=Path, required=True)
    p_status.add_argument("--min-dataset", type=int, default=DEFAULT_MIN_DATASET)

    p_ds = sub.add_parser("build-dataset", help="Build rejection-sampled SFT/DPO JSONL from brain.sqlite3")
    p_ds.add_argument("--world-dir", type=Path, required=True)
    p_ds.add_argument("--output-dir", type=Path)
    p_ds.add_argument("--min-dataset", type=int, default=DEFAULT_MIN_DATASET)
    p_ds.add_argument("--max-examples", type=int, default=2000)

    p_train = sub.add_parser("train", help="Run sleep-phase fine-tuning, GGUF export, deploy, and promotion gate")
    p_train.add_argument("--world-dir", type=Path, required=True)
    p_train.add_argument("--current-model", required=True)
    p_train.add_argument("--base-model", default="")
    p_train.add_argument("--ollama", default=DEFAULT_OLLAMA)
    p_train.add_argument("--min-dataset", type=int, default=DEFAULT_MIN_DATASET)
    p_train.add_argument("--max-disk-mb", type=int, default=DEFAULT_MAX_DISK_MB)
    p_train.add_argument("--max-steps", type=int, default=120)
    p_train.add_argument("--num-epochs", type=int, default=2)
    p_train.add_argument("--dpo", action="store_true")
    p_train.add_argument("--dry-run", action="store_true")

    p_rb = sub.add_parser("rollback", help="Roll back to the previous active model version")
    p_rb.add_argument("--world-dir", type=Path, required=True)

    p_base = sub.add_parser("resolve-base", help="Show the 12 GB-safe trainable base chosen for a model")
    p_base.add_argument("--model", required=True)
    p_base.add_argument("--base-model", default="")

    args = parser.parse_args(argv)

    if args.command == "status":
        res = finetune_status(args.world_dir, min_dataset_size=args.min_dataset)
        print(json.dumps(res, indent=2))
        return 0

    if args.command == "build-dataset":
        out_dir = args.output_dir or (args.world_dir / "finetune" / "dataset")
        res = build_dataset(
            args.world_dir / "brain.sqlite3",
            out_dir,
            min_dataset_size=args.min_dataset,
            max_examples=args.max_examples,
            build_dpo=True,
        )
        print(json.dumps(res, indent=2))
        return 0 if res.get("ok") else 1

    if args.command == "train":
        cfg = FineTuneConfig(
            world_dir=args.world_dir,
            current_model=args.current_model,
            ollama_url=args.ollama,
            base_model=args.base_model,
            min_dataset_size=args.min_dataset,
            max_disk_mb=args.max_disk_mb,
            max_steps=args.max_steps,
            num_epochs=args.num_epochs,
            dpo_enabled=bool(args.dpo),
            dry_run=bool(args.dry_run),
        )
        res = run_sleep_finetune(cfg)
        print(json.dumps(res, indent=2))
        return 0 if res.get("ok") else 1

    if args.command == "rollback":
        res = rollback(args.world_dir)
        if res.get("ok"):
            _log_finetune(args.world_dir, "INFO", res["message"])
        print(json.dumps(res, indent=2))
        return 0 if res.get("ok") else 1

    if args.command == "resolve-base":
        spec, reason = resolve_trainable_base(args.model, args.base_model)
        print(json.dumps({"hf_model": spec.hf_model, "load_in_4bit": spec.load_in_4bit, "est_vram_gb": spec.est_vram_gb, "reason": reason}, indent=2))
        return 0

    return 2


if __name__ == "__main__":
    raise SystemExit(main())

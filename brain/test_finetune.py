"""Unit tests for Willow-Bot's opt-in Unsloth sleep-phase fine-tuning pipeline."""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

BRAIN_DIR = Path(__file__).resolve().parent
if str(BRAIN_DIR) not in sys.path:
    sys.path.insert(0, str(BRAIN_DIR))

from experience import Experience
from finetune.config import (
    FineTuneConfig,
    build_unsloth_config,
    detect_unsloth_binary,
    resolve_trainable_base,
    world_model_tag,
)
from finetune.dataset import build_dataset
from finetune.deploy import (
    build_modelfile,
    deploy_gguf_to_ollama,
    load_registry,
    parse_ollama_parameters,
)
from finetune.gate import evaluate_and_promote, rollback, should_promote
from finetune.runner import check_sleep_phase_ready, finetune_status, run_sleep_finetune
import modelprofile
import monitor
from server import Brain, compact, validate_decision


def _seed_world_db(db_path: Path) -> None:
    conn = sqlite3.connect(db_path)
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS decisions
          (id TEXT PRIMARY KEY, created REAL, action TEXT, target TEXT,
           goal TEXT, hypothesis TEXT, result TEXT);
        CREATE TABLE IF NOT EXISTS lessons
          (id TEXT PRIMARY KEY, text TEXT NOT NULL, used REAL NOT NULL);
    """)
    exp = Experience(conn)
    now = time.time() - 500
    obs_wood = {
        "dimension": "minecraft:overworld",
        "position": [8, 65, 8],
        "inventory": ["minecraft:oak_planks=4"],
    }
    obs_mine = {
        "dimension": "minecraft:overworld",
        "position": [16, 65, 8],
        "inventory": ["minecraft:wooden_pickaxe=1"],
    }

    def add_row(dec_id, created, decision, obs, result_dict, include_rich=True):
        dec_json = compact(decision) if include_rich else ""
        prompt_json = compact({"position": obs["position"], "inventory": obs["inventory"]}) if include_rich else ""
        conn.execute(
            "INSERT INTO decisions VALUES (?,?,?,?,?,?,?)",
            (dec_id, created, decision["action"], decision["target"], decision["goal"],
             decision["memory"], compact(result_dict)),
        )
        exp.remember(dec_id, obs, prompt_json=prompt_json, decision_json=dec_json)

    # 1. Verified successful craft (KEEP)
    add_row(
        "d_craft_ok",
        now + 1,
        {"action": "craft", "target": "minecraft:crafting_table", "x": 0, "y": 0, "z": 0,
         "goal": "Craft table", "say": "", "memory": "Crafted table", "waypoint": ""},
        obs_wood,
        {"status": "success", "damage": 0, "detail": "crafted crafting_table",
         "inventory_change": {"minecraft:crafting_table": 1, "minecraft:oak_planks": -4}},
    )
    # 2. Exact duplicate of #1 (REJECT as duplicate)
    add_row(
        "d_craft_dup",
        now + 2,
        {"action": "craft", "target": "minecraft:crafting_table", "x": 0, "y": 0, "z": 0,
         "goal": "Craft table", "say": "", "memory": "Crafted table", "waypoint": ""},
        obs_wood,
        {"status": "success", "damage": 0, "detail": "crafted crafting_table",
         "inventory_change": {"minecraft:crafting_table": 1, "minecraft:oak_planks": -4}},
    )
    # 3. Verified failure in same situation as #1 (REJECT from SFT, USE for DPO pair!)
    add_row(
        "d_craft_fail",
        now + 3,
        {"action": "place", "target": "minecraft:crafting_table", "x": 8, "y": 65, "z": 9,
         "goal": "Place table", "say": "", "memory": "", "waypoint": ""},
        obs_wood,
        {"status": "failed", "damage": 0, "detail": "not in inventory", "inventory_change": {}},
    )
    # 4. Verified mine with inventory gain, legacy row without rich prompt/decision JSON (KEEP)
    add_row(
        "d_mine_legacy_ok",
        now + 4,
        {"action": "mine", "target": "minecraft:stone", "x": 17, "y": 65, "z": 8,
         "goal": "Mine cobble", "say": "", "memory": "Got cobblestone", "waypoint": ""},
        obs_mine,
        {"status": "success", "damage": 0, "detail": "mined stone",
         "inventory_change": {"minecraft:cobblestone": 1}},
        include_rich=False,
    )
    # 5. Mine succeeded but took damage (REJECT)
    add_row(
        "d_mine_damage",
        now + 5,
        {"action": "mine", "target": "minecraft:iron_ore", "x": 18, "y": 65, "z": 8,
         "goal": "Mine iron", "say": "", "memory": "", "waypoint": ""},
        obs_mine,
        {"status": "success", "damage": 4.0, "detail": "hit by zombie",
         "inventory_change": {"minecraft:raw_iron": 1}},
    )
    # 6. Interrupted action (REJECT from SFT and DPO)
    add_row(
        "d_interrupted",
        now + 6,
        {"action": "mine", "target": "minecraft:oak_log", "x": 9, "y": 65, "z": 8,
         "goal": "Chop wood", "say": "", "memory": "", "waypoint": ""},
        obs_wood,
        {"status": "interrupted", "damage": 0, "detail": "player chat", "inventory_change": {}},
    )
    # 7. Mine with zero inventory gain (REJECT)
    add_row(
        "d_mine_nogain",
        now + 7,
        {"action": "mine", "target": "minecraft:stone", "x": 19, "y": 65, "z": 8,
         "goal": "Mine stone", "say": "", "memory": "", "waypoint": ""},
        obs_mine,
        {"status": "success", "damage": 0, "detail": "mined nothing", "inventory_change": {}},
    )
    # 8. Stuck loop: 3 identical goto repetitions without gain (3rd must be REJECTED as stuck_loop)
    for idx in range(3):
        add_row(
            f"d_loop_{idx}",
            now + 10 + idx,
            {"action": "goto", "target": "", "x": 20 + idx, "y": 65, "z": 8,
             "goal": "Walk east", "say": "", "memory": "", "waypoint": ""},
            obs_mine,
            {"status": "success", "damage": 0, "detail": "moved 2 blocks", "inventory_change": {}},
        )
    # 9. Idle wait (REJECT)
    add_row(
        "d_wait",
        now + 20,
        {"action": "wait", "target": "", "x": 0, "y": 0, "z": 0,
         "goal": "Wait", "say": "", "memory": "", "waypoint": ""},
        obs_mine,
        {"status": "success", "damage": 0, "detail": "waited", "inventory_change": {}},
    )
    # 10. Verified eat when hungry (KEEP)
    add_row(
        "d_eat_ok",
        now + 21,
        {"action": "eat", "target": "", "x": 0, "y": 0, "z": 0,
         "goal": "Restore hunger", "say": "", "memory": "Ate bread", "waypoint": ""},
        obs_mine,
        {"status": "success", "damage": 0, "detail": "ate bread", "inventory_change": {"minecraft:bread": -1}},
    )
    conn.commit()
    conn.close()


class FineTuneTests(unittest.TestCase):
    def test_trainable_base_resolution_and_12gb_constraints(self):
        # Gemma 4 12B QAT cannot train in 12 GB -> cleanly maps to trainable E4B with explanation
        spec_12b, reason_12b = resolve_trainable_base("gemma4:12b-it-qat")
        self.assertEqual(spec_12b.hf_model, "unsloth/gemma-4-E4B-it")
        self.assertTrue(spec_12b.load_in_4bit)
        self.assertFalse(spec_12b.finetune_vision_layers)
        self.assertIn("12 GB", reason_12b)

        # Qwen 3.5 uses bf16 LoRA (load_in_4bit=False) per Unsloth GatedDeltaNet guidance
        spec_q4, _ = resolve_trainable_base("qwen3.5:4b")
        self.assertEqual(spec_q4.hf_model, "unsloth/Qwen3.5-4B")
        self.assertFalse(spec_q4.load_in_4bit)
        spec_q9, reason_q9 = resolve_trainable_base("qwen3.5:9b-q4_K_M")
        self.assertEqual(spec_q9.hf_model, "unsloth/Qwen3.5-4B")
        self.assertIn("bf16", reason_q9)

        # LFM3 uses all-linear for w1/w2/w3 MLP projections
        spec_lfm, _ = resolve_trainable_base("lfm3:latest")
        self.assertEqual(spec_lfm.hf_model, "LiquidAI/LFM3-Omni-2B")
        self.assertEqual(spec_lfm.target_modules, "all-linear")

        # Validate generated Unsloth CLI config against real `unsloth train --dry-run` if installed
        unsloth_bin = detect_unsloth_binary()
        if unsloth_bin:
            with tempfile.TemporaryDirectory() as tmp:
                ds_file = Path(tmp) / "sft.jsonl"
                ds_file.write_text('{"messages":[]}\n', encoding="utf-8")
                cfg = build_unsloth_config(spec_12b, ds_file, Path(tmp) / "out", num_epochs=1, max_steps=10)
                cfg_file = Path(tmp) / "unsloth-config.json"
                cfg_file.write_text(json.dumps(cfg), encoding="utf-8")
                proc = subprocess.run(
                    [unsloth_bin, "train", "--config", str(cfg_file), "--dry-run"],
                    capture_output=True,
                    text=True,
                    timeout=30,
                )
                self.assertEqual(proc.returncode, 0, msg=f"unsloth --dry-run failed: {proc.stderr}\n{proc.stdout}")

    def test_dataset_builder_rejection_sampling_dedup_caps_and_dpo(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "brain.sqlite3"
            _seed_world_db(db_path)
            res = build_dataset(db_path, Path(tmp) / "ds", min_dataset_size=3, max_examples=50, build_dpo=True)
            self.assertTrue(res["ok"])
            self.assertTrue(res["meets_min_dataset"])
            # Expect: d_craft_ok, d_mine_legacy_ok, d_loop_0, d_loop_1, d_eat_ok (5 kept)
            # Rejected: d_craft_dup (duplicate), d_craft_fail (status_failed), d_mine_damage (took_damage),
            #           d_interrupted (interrupted), d_mine_nogain (no_inventory_gain),
            #           d_loop_2 (stuck_loop), d_wait (idle_wait)
            self.assertEqual(res["accepted_sft"], 5)
            self.assertEqual(res["rejected_reasons"].get("duplicate"), 1)
            self.assertEqual(res["rejected_reasons"].get("took_damage"), 1)
            self.assertEqual(res["rejected_reasons"].get("interrupted"), 1)
            self.assertEqual(res["rejected_reasons"].get("stuck_loop"), 1)
            self.assertEqual(res["rejected_reasons"].get("idle_wait"), 1)
            self.assertEqual(res["rejected_reasons"].get("no_inventory_gain"), 1)

            # Every SFT assistant response must strictly pass Willow's actor validate_decision schema
            sft_lines = Path(res["sft_path"]).read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(sft_lines), 5)
            for line in sft_lines:
                row = json.loads(line)
                msgs = row["messages"]
                self.assertEqual([m["role"] for m in msgs], ["system", "user", "assistant"])
                assistant_obj = json.loads(msgs[2]["content"])
                validated = validate_decision(assistant_obj)
                self.assertIn("action", validated)

            # DPO pairs: 1 in obs_wood (d_craft_ok vs d_craft_fail) + 4 in obs_mine (vs d_mine_damage);
            # interrupted actions must never appear in DPO pairs.
            self.assertEqual(res["dpo_pairs"], 5)
            dpo_rows = [json.loads(ln) for ln in Path(res["dpo_path"]).read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(dpo_rows), 5)
            dpo_pairs_summary = [
                (json.loads(r["chosen"][0]["content"])["action"], json.loads(r["rejected"][0]["content"])["action"])
                for r in dpo_rows
            ]
            self.assertIn(("craft", "place"), dpo_pairs_summary)
            # Interrupted oak_log mine must not appear as rejected in obs_wood
            self.assertFalse(any(
                json.loads(r["rejected"][0]["content"]).get("target") == "minecraft:oak_log"
                for r in dpo_rows
            ))

            # Size cap check
            capped = build_dataset(db_path, Path(tmp) / "ds_cap", min_dataset_size=1, max_examples=2, build_dpo=False)
            self.assertEqual(capped["accepted_sft"], 2)

    def test_sleep_phase_safety_guards(self):
        with tempfile.TemporaryDirectory() as tmp:
            world_dir = Path(tmp) / "MyWorld" / "localai"
            world_dir.mkdir(parents=True)

            # 1. Refuses non-loopback Ollama URL
            ok, reasons = check_sleep_phase_ready(world_dir, ollama_url="http://192.168.1.50:11434")
            self.assertFalse(ok)
            self.assertTrue(any("loopback" in r.lower() for r in reasons))

            # 2. Refuses if Ollama still has loaded models
            ok, reasons = check_sleep_phase_ready(
                world_dir,
                ollama_ps_fn=lambda: ["gemma4:12b-it-qat"],
                vram_probe_fn=lambda: 11000,
            )
            self.assertFalse(ok)
            self.assertTrue(any("loaded in VRAM" in r for r in reasons))

            # 3. Refuses if free VRAM is too low
            ok, reasons = check_sleep_phase_ready(
                world_dir,
                ollama_ps_fn=lambda: [],
                vram_probe_fn=lambda: 3200,
                min_free_vram_mib=8500,
            )
            self.assertFalse(ok)
            self.assertTrue(any("Insufficient free VRAM" in r for r in reasons))

            # 4. Refuses if gameplay brain HTTP server is actively listening
            class _HealthHandler(BaseHTTPRequestHandler):
                def do_GET(self):
                    self.send_response(200)
                    self.end_headers()
                    self.wfile.write(b'{"ok":true}')
                def log_message(self, *args):
                    pass

            srv = HTTPServer(("127.0.0.1", 0), _HealthHandler)
            t = threading.Thread(target=srv.serve_forever, daemon=True)
            t.start()
            try:
                (world_dir / "port-live.txt").write_text(str(srv.server_address[1]), encoding="utf-8")
                ok, reasons = check_sleep_phase_ready(
                    world_dir,
                    ollama_ps_fn=lambda: [],
                    vram_probe_fn=lambda: 11000,
                )
                self.assertFalse(ok)
                self.assertTrue(any("Gameplay active" in r for r in reasons))
            finally:
                srv.shutdown()
                srv.server_close()
                (world_dir / "port-live.txt").unlink()

            # 5. Passes cleanly when gameplay idle, Ollama empty, VRAM sufficient, disk within cap
            ok, reasons = check_sleep_phase_ready(
                world_dir,
                ollama_ps_fn=lambda: [],
                vram_probe_fn=lambda: 11200,
            )
            self.assertTrue(ok, msg=f"Unexpected blockers: {reasons}")

    def test_modelfile_deploy_never_overwrites_base_and_preserves_params(self):
        params = parse_ollama_parameters(
            "temperature 1\ntop_k 64\ntop_p 0.95\npresence_penalty 1.5\nstop \"<end_of_turn>\"\n"
        )
        self.assertEqual(params["temperature"], 1)
        self.assertEqual(params["top_k"], 64)
        self.assertAlmostEqual(params["top_p"], 0.95)
        self.assertEqual(params["stop"], ["<end_of_turn>"])

        with tempfile.TemporaryDirectory() as tmp:
            world_dir = Path(tmp) / "Survival World 26" / "localai"
            run_dir = world_dir / "finetune" / "runs" / "run-1"
            gguf = run_dir / "gguf" / "model-q4_k_m.gguf"
            gguf.parent.mkdir(parents=True)
            gguf.write_bytes(b"GGUF-FAKE-PAYLOAD-FOR-TEST")

            mf = build_modelfile(gguf, parameters=params)
            self.assertIn(f"FROM {gguf.resolve()}", mf)
            self.assertIn("PARAMETER temperature 1", mf)
            self.assertIn("PARAMETER top_k 64", mf)
            self.assertIn('PARAMETER stop "<end_of_turn>"', mf)

            # Test local Ollama HTTP deploy path (/api/show -> HEAD/POST /api/blobs -> POST /api/create)
            requests_seen = []

            class _MockOllama(BaseHTTPRequestHandler):
                def do_HEAD(self):
                    requests_seen.append(("HEAD", self.path))
                    self.send_response(404)
                    self.end_headers()

                def do_POST(self):
                    length = int(self.headers.get("Content-Length", "0"))
                    body = self.rfile.read(length)
                    requests_seen.append(("POST", self.path))
                    if self.path == "/api/show":
                        payload = {"parameters": "temperature 1\ntop_k 64\ntop_p 0.95"}
                        self.send_response(200)
                        self.end_headers()
                        self.wfile.write(json.dumps(payload).encode())
                    elif self.path.startswith("/api/blobs/"):
                        self.send_response(201)
                        self.end_headers()
                    elif self.path == "/api/create":
                        data = json.loads(body.decode())
                        self.server.last_create = data
                        self.send_response(200)
                        self.end_headers()
                        self.wfile.write(b'{"status":"success"}')
                    else:
                        self.send_response(404)
                        self.end_headers()

                def log_message(self, *args):
                    pass

            srv = HTTPServer(("127.0.0.1", 0), _MockOllama)
            srv.last_create = None
            t = threading.Thread(target=srv.serve_forever, daemon=True)
            t.start()
            try:
                url = f"http://127.0.0.1:{srv.server_address[1]}"
                with patch("finetune.deploy.shutil.which", return_value=None):
                    entry = deploy_gguf_to_ollama(
                        world_dir,
                        gguf,
                        base_ollama_model="gemma4:12b-it-qat",
                        run_dir=run_dir,
                        ollama_url=url,
                    )
                self.assertEqual(entry["tag"], "willow-survival-world-26-v1")
                self.assertNotEqual(entry["tag"], "gemma4:12b-it-qat")
                self.assertEqual(srv.last_create["model"], "willow-survival-world-26-v1")
                self.assertEqual(srv.last_create["parameters"]["top_k"], 64)
                self.assertTrue(Path(entry["modelfile_path"]).is_file())
            finally:
                srv.shutdown()
                srv.server_close()

    def test_promotion_gate_and_one_command_rollback(self):
        # Strictly requires beating current on validity & success + passing smoke test
        ok, _ = should_promote(
            {"total": 6, "validity_rate": 0.8333, "success_rate": 0.5},
            {"total": 6, "validity_rate": 1.0, "success_rate": 0.6667},
            {"ok": True},
        )
        self.assertTrue(ok)

        # When validity is already 100% ceiling, requires maintaining 100% AND strictly higher success
        ok_ceil, _ = should_promote(
            {"total": 6, "validity_rate": 1.0, "success_rate": 0.5},
            {"total": 6, "validity_rate": 1.0, "success_rate": 0.6667},
            {"ok": True},
        )
        self.assertTrue(ok_ceil)

        # Reject tie on success
        bad_tie, _ = should_promote(
            {"total": 6, "validity_rate": 1.0, "success_rate": 0.6667},
            {"total": 6, "validity_rate": 1.0, "success_rate": 0.6667},
            {"ok": True},
        )
        self.assertFalse(bad_tie)

        # Reject validity regression even if success rose
        bad_reg, _ = should_promote(
            {"total": 6, "validity_rate": 1.0, "success_rate": 0.5},
            {"total": 6, "validity_rate": 0.8333, "success_rate": 0.6667},
            {"ok": True},
        )
        self.assertFalse(bad_reg)

        # Reject failed live smoke test
        bad_smoke, _ = should_promote(
            {"total": 6, "validity_rate": 0.8, "success_rate": 0.5},
            {"total": 6, "validity_rate": 1.0, "success_rate": 0.9},
            {"ok": False, "error": "DecisionRejected"},
        )
        self.assertFalse(bad_smoke)

        # Full gate -> promote -> reject -> rollback flow
        with tempfile.TemporaryDirectory() as tmp:
            world_dir = Path(tmp) / "MyWorld" / "localai"
            world_dir.mkdir(parents=True)
            v1 = world_model_tag(world_dir, 1)
            v2 = world_model_tag(world_dir, 2)
            # Seed registry entries as deploy would
            from finetune.deploy import save_registry
            save_registry(world_dir, {
                "schema_version": 1,
                "active_model": "gemma4:e2b",
                "base_model": "gemma4:e2b",
                "previous_models": [],
                "versions": [
                    {"version": 1, "tag": v1, "status": "staged"},
                    {"version": 2, "tag": v2, "status": "staged"},
                ],
            })

            def bench_v1(model):
                if model == "gemma4:e2b":
                    return {"model": model, "total": 6, "passed": 3, "invalid_actions_count": 0, "rejected_actions_count": 1}
                return {"model": model, "total": 6, "passed": 5, "invalid_actions_count": 0, "rejected_actions_count": 0}

            res1 = evaluate_and_promote(
                world_dir, "gemma4:e2b", v1, world_dir / "finetune/runs/r1",
                benchmark_fn=bench_v1, smoke_fn=lambda m: {"ok": True},
            )
            self.assertTrue(res1["promoted"])
            self.assertEqual(res1["active_model"], v1)
            self.assertTrue(Path(res1["eval_path"]).is_file())

            # v2 regresses -> rejected, v1 stays active
            def bench_v2(model):
                if model == v1:
                    return {"model": model, "total": 6, "passed": 5, "invalid_actions_count": 0, "rejected_actions_count": 0}
                return {"model": model, "total": 6, "passed": 4, "invalid_actions_count": 0, "rejected_actions_count": 0}

            res2 = evaluate_and_promote(
                world_dir, v1, v2, world_dir / "finetune/runs/r2",
                benchmark_fn=bench_v2, smoke_fn=lambda m: {"ok": True},
            )
            self.assertFalse(res2["promoted"])
            self.assertEqual(res2["active_model"], v1)

            # One-command rollback restores gemma4:e2b while keeping both version records
            rb = rollback(world_dir)
            self.assertTrue(rb["ok"])
            self.assertEqual(rb["active_model"], "gemma4:e2b")
            reg = load_registry(world_dir)
            self.assertEqual(len(reg["versions"]), 2)
            self.assertEqual(reg["active_model"], "gemma4:e2b")

    def test_modelprofile_auto_handles_finetuned_willow_model(self):
        mock_show = {
            "details": {"family": "gemma4", "parameter_size": "4.5B", "quantization_level": "Q4_K_M"},
            "model_info": {
                "general.architecture": "gemma4",
                "gemma4.context_length": 131072,
                "gemma4.block_count": 32,
                "gemma4.embedding_length": 2560,
                "gemma4.attention.head_count": 8,
                "gemma4.attention.head_count_kv": 4,
            },
            "capabilities": ["completion", "thinking"],
            "parameters": "temperature 1\ntop_k 64\ntop_p 0.95",
        }

        class _ShowHandler(BaseHTTPRequestHandler):
            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                _ = self.rfile.read(length)
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps(mock_show).encode("utf-8"))

            def log_message(self, *args):
                pass

        srv = HTTPServer(("127.0.0.1", 0), _ShowHandler)
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            url = f"http://127.0.0.1:{srv.server_address[1]}"
            show = modelprofile.fetch_show("willow-survival-v1", ollama=url)
            profile = modelprofile.build("willow-survival-v1", show)
        finally:
            srv.shutdown()
            srv.server_close()

        self.assertEqual(profile["model"], "willow-survival-v1")
        self.assertEqual(profile["architecture"], "gemma4")
        self.assertEqual(profile["context"], 32768)
        self.assertTrue(profile["rag_enabled"])
        self.assertGreater(profile["rag_top_k"], 0)
        self.assertEqual(profile["model_defaults"]["top_k"], 64)

    def test_end_to_end_sleep_runner_monitor_and_feature_combinations(self):
        with tempfile.TemporaryDirectory() as tmp:
            world_dir = Path(tmp) / "TestWorld" / "localai"
            world_dir.mkdir(parents=True)
            _seed_world_db(world_dir / "brain.sqlite3")

            def fake_train(cfg_path: Path, out_dir: Path):
                out_dir.mkdir(parents=True, exist_ok=True)
                (out_dir / "adapter_config.json").write_text('{"r": 8}\n', encoding="utf-8")
                return 0, "step 10/10 loss=0.412"

            def fake_export(ckpt_dir: Path, gguf_dir: Path, quant: str):
                gguf_dir.mkdir(parents=True, exist_ok=True)
                (gguf_dir / f"model-{quant}.gguf").write_bytes(b"GGUF-DATA")
                return 0, "exported"

            def fake_deploy(wd, gguf, base_m, rd):
                tag = world_model_tag(wd, 1)
                return {"version": 1, "tag": tag, "gguf_path": str(gguf)}

            def fake_gate(wd, cur_m, cand_m, rd):
                return {"promoted": True, "active_model": cand_m, "reason": "Promoted in unit test"}

            cfg = FineTuneConfig(
                world_dir=world_dir,
                current_model="gemma4:e2b",
                min_dataset_size=3,
                max_disk_mb=4096,
            )
            result = run_sleep_finetune(
                cfg,
                vram_probe_fn=lambda: 11200,
                ollama_ps_fn=lambda: [],
                train_exec_fn=fake_train,
                export_exec_fn=fake_export,
                deploy_fn=fake_deploy,
                gate_fn=fake_gate,
            )
            self.assertTrue(result["ok"])
            self.assertTrue(result["promoted"])
            self.assertEqual(result["active_model"], "willow-testworld-v1")

            # Verify finetune_status summary
            st = finetune_status(world_dir, min_dataset_size=3)
            self.assertEqual(st["dataset"]["accepted_sft"], 5)
            self.assertEqual(st["last_run"]["state"], "promoted")

            # Verify Konsole monitor parses [FINETUNE] log lines & active status.json HUD
            log_file = world_dir / "brain.log"
            self.assertTrue(log_file.is_file())
            console = monitor.Console(log_file, color=False)
            formatted = console.format("2026-11-24 14:00:00 INFO [FINETUNE] phase=train step=12/60 loss=0.5123 elapsed=14.2s")
            self.assertIsNotNone(formatted)
            self.assertIn("TRAIN", formatted)
            self.assertIn("loss=0.5123", formatted)

            # Simulate running status in status.json -> HUD shows TRAIN row
            (world_dir / "finetune" / "status.json").write_text(
                json.dumps({"state": "running", "phase": "train", "trainable_base": "unsloth/gemma-4-E2B-it",
                            "step": 12, "total_steps": 60, "loss": 0.5123, "elapsed_s": 14.2}),
                encoding="utf-8",
            )
            hud_lines = console.status(columns=110)
            self.assertTrue(any("SLEEP FINE-TUNE" in ln and "step 12/60" in ln for ln in hud_lines))

            # Verify selectable config modes: RAG-only, Fine-tune-only, and Both
            # 1) Fine-tune only (willow model, rag_enabled=False)
            b_ft_only = Brain(world_dir / "mode1.sqlite3", model="willow-testworld-v1", planning=False, rag_enabled=False)
            # 2) RAG only (base model, rag_enabled=True)
            b_rag_only = Brain(world_dir / "mode2.sqlite3", model="gemma4:e2b", planning=False, rag_enabled=True)
            # 3) Both (willow model, rag_enabled=True)
            b_both = Brain(world_dir / "mode3.sqlite3", model="willow-testworld-v1", planning=False, rag_enabled=True)
            try:
                self.assertFalse(b_ft_only.rag_enabled)
                self.assertEqual(b_ft_only.model, "willow-testworld-v1")
                self.assertTrue(b_rag_only.rag_enabled)
                self.assertEqual(b_rag_only.model, "gemma4:e2b")
                self.assertTrue(b_both.rag_enabled)
                self.assertEqual(b_both.model, "willow-testworld-v1")
            finally:
                b_ft_only.close()
                b_rag_only.close()
                b_both.close()


if __name__ == "__main__":
    unittest.main()

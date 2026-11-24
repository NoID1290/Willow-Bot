"""Sleep-phase fine-tuning runner with strict 12 GB VRAM and gameplay isolation guards.

Training is ONLY permitted during a sleep phase when:
  1. Willow's gameplay brain server is NOT running (no active port-*.txt lock).
  2. Local Ollama has ZERO models loaded in VRAM (unloaded via keep_alive=0 and verified
     via `/api/ps`).
  3. Free GPU VRAM meets the configured threshold (checked via `nvidia-smi` when available).
  4. Fine-tuning disk usage stays within `max_disk_mb`.
  5. Verified dataset count meets `min_dataset_size`.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
import urllib.request

BRAIN_DIR = Path(__file__).resolve().parents[1]
if str(BRAIN_DIR) not in sys.path:
    sys.path.insert(0, str(BRAIN_DIR))

from rag import is_loopback_url
from server import unload_active_model
from .config import (
    DEFAULT_MAX_DISK_MB,
    DEFAULT_MIN_DATASET,
    DEFAULT_OLLAMA,
    FineTuneConfig,
    build_unsloth_config,
    detect_unsloth_binary,
    resolve_trainable_base,
)
from .dataset import build_dataset
from .deploy import deploy_gguf_to_ollama, load_registry
from .gate import evaluate_and_promote

STEP_RE = re.compile(r"['\"]?loss['\"]?\s*[:=]\s*([0-9.]+)")
PROG_RE = re.compile(r"\b(\d+)\s*/\s*(\d+)\b")


def status_path(world_dir: Path) -> Path:
    return Path(world_dir) / "finetune" / "status.json"


def _brain_log_path(world_dir: Path) -> Path:
    return Path(world_dir) / "brain.log"


def _log_finetune(world_dir: Path, level: str, message: str) -> None:
    stamp = time.strftime("%Y-%m-%d %H:%M:%S")
    line = f"{stamp} {level} [FINETUNE] {message}\n"
    log_file = _brain_log_path(world_dir)
    try:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        with log_file.open("a", encoding="utf-8") as handle:
            handle.write(line)
    except OSError:
        pass


def _write_status(world_dir: Path, payload: dict) -> None:
    path = status_path(world_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(payload, updated_at=time.time())
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def dir_size_bytes(root: Path) -> int:
    total = 0
    if not root.exists():
        return 0
    for item in root.rglob("*"):
        if item.is_file() and not item.is_symlink():
            try:
                total += item.stat().st_size
            except OSError:
                pass
    return total


def _is_brain_active(world_dir: Path) -> tuple[bool, str]:
    """Checks whether a live Willow brain server is actively serving gameplay in this world."""
    world_dir = Path(world_dir)
    for port_file in world_dir.glob("port-*.txt"):
        try:
            port_text = port_file.read_text(encoding="utf-8").strip()
            port = int(port_text)
        except (OSError, ValueError):
            continue
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1.0) as resp:
                if resp.status == 200:
                    return True, f"Active gameplay brain server responding on 127.0.0.1:{port}"
        except OSError:
            continue
    return False, ""


def _ollama_loaded_models(ollama_url: str) -> list[str]:
    if not is_loopback_url(ollama_url):
        raise ValueError(f"Refusing non-loopback Ollama URL: {ollama_url}")
    try:
        with urllib.request.urlopen(ollama_url.rstrip("/") + "/api/ps", timeout=3.0) as resp:
            data = json.loads(resp.read(1_048_576).decode("utf-8"))
        return [m.get("model") or m.get("name") for m in data.get("models", []) if m]
    except (OSError, ValueError):
        return []


def _query_free_vram_mib() -> int | None:
    """Returns free GPU VRAM in MiB via nvidia-smi, or None if nvidia-smi is unavailable."""
    smi = shutil.which("nvidia-smi")
    if not smi:
        return None
    try:
        proc = subprocess.run(
            [smi, "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if proc.returncode != 0:
            return None
        vals = [int(line.strip()) for line in proc.stdout.splitlines() if line.strip().isdigit()]
        return max(vals) if vals else None
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def check_sleep_phase_ready(
    world_dir: Path,
    *,
    ollama_url: str = DEFAULT_OLLAMA,
    max_disk_mb: int = DEFAULT_MAX_DISK_MB,
    min_free_vram_mib: int = 8500,
    unload_ollama: bool = True,
    vram_probe_fn=None,
    ollama_ps_fn=None,
) -> tuple[bool, list[str]]:
    """Verifies sleep-phase isolation before any GPU training job can start."""
    reasons: list[str] = []
    if not is_loopback_url(ollama_url):
        reasons.append(f"Non-loopback Ollama URL rejected: {ollama_url}")
        return False, reasons

    active, active_detail = _is_brain_active(world_dir)
    if active:
        reasons.append(f"Gameplay active ({active_detail}); fine-tuning only runs during sleep phase (/STOP or quit).")

    ps_fn = ollama_ps_fn or (lambda: _ollama_loaded_models(ollama_url))
    loaded = ps_fn()
    if loaded and unload_ollama and ollama_ps_fn is None:
        unload_active_model(model=None, ollama=ollama_url)
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline:
            loaded = ps_fn()
            if not loaded:
                break
            time.sleep(0.5)
    if loaded:
        reasons.append(f"Ollama still has models loaded in VRAM: {', '.join(loaded)}")

    free_vram = vram_probe_fn() if vram_probe_fn is not None else _query_free_vram_mib()
    if free_vram is not None and free_vram < int(min_free_vram_mib):
        reasons.append(
            f"Insufficient free VRAM ({free_vram} MiB free < {min_free_vram_mib} MiB required for 12 GB sleep-phase training)"
        )

    ft_dir = Path(world_dir) / "finetune"
    used_mb = dir_size_bytes(ft_dir) / (1024 * 1024)
    if used_mb >= float(max_disk_mb):
        reasons.append(f"Fine-tune disk budget reached ({used_mb:.0f} MiB >= {max_disk_mb} MiB limit)")

    return len(reasons) == 0, reasons


def _find_lora_checkpoint(train_out_dir: Path) -> Path | None:
    if (train_out_dir / "adapter_config.json").is_file():
        return train_out_dir
    ckpts = sorted(
        (p for p in train_out_dir.glob("checkpoint-*") if p.is_dir()),
        key=lambda p: int(p.name.split("-")[-1]) if p.name.split("-")[-1].isdigit() else -1,
        reverse=True,
    )
    for ckpt in ckpts:
        if (ckpt / "adapter_config.json").is_file():
            return ckpt
    return ckpts[0] if ckpts else None


def _find_exported_gguf(gguf_dir: Path) -> Path | None:
    files = sorted(gguf_dir.rglob("*.gguf"), key=lambda p: p.stat().st_size, reverse=True)
    return files[0] if files else None


def _prune_old_runs(world_dir: Path, max_disk_mb: int) -> None:
    """Removes old rejected/unpromoted checkpoint directories if approaching disk limit."""
    ft_dir = Path(world_dir) / "finetune"
    runs_dir = ft_dir / "runs"
    if not runs_dir.is_dir():
        return
    registry = load_registry(world_dir)
    protected_paths = set()
    active_tag = registry.get("active_model", "")
    for v in registry.get("versions", []):
        if v.get("tag") == active_tag or v.get("status") == "promoted":
            if v.get("gguf_path"):
                protected_paths.add(str(Path(v["gguf_path"]).resolve().parent.parent))
    run_dirs = sorted(
        (p for p in runs_dir.iterdir() if p.is_dir()),
        key=lambda p: p.stat().st_mtime,
    )
    for old_run in run_dirs:
        if dir_size_bytes(ft_dir) / (1024 * 1024) < max_disk_mb * 0.85:
            break
        if str(old_run.resolve()) in protected_paths:
            continue
        shutil.rmtree(old_run, ignore_errors=True)


def _stream_subprocess(
    cmd: list[str],
    world_dir: Path,
    status_state: dict,
    phase: str,
    log_file: Path,
    timeout: int = 7200,
) -> tuple[int, str]:
    """Runs a subprocess, streaming stdout/stderr to log_file, status.json, and brain.log."""
    tail: list[str] = []
    started = time.monotonic()
    with log_file.open("a", encoding="utf-8") as raw_log:
        raw_log.write(f"$ {' '.join(cmd)}\n")
        raw_log.flush()
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            env={**os.environ, "PYTHONUNBUFFERED": "1"},
        )
        assert proc.stdout is not None
        last_update = 0.0
        for raw_line in proc.stdout:
            line = raw_line.rstrip()
            raw_log.write(raw_line)
            if line:
                tail.append(line)
                if len(tail) > 40:
                    tail.pop(0)
            loss_m = STEP_RE.search(line)
            prog_m = PROG_RE.search(line)
            changed = False
            if loss_m:
                status_state["loss"] = float(loss_m.group(1))
                changed = True
            if prog_m:
                cur_step, tot_step = int(prog_m.group(1)), int(prog_m.group(2))
                if tot_step > 0 and cur_step <= tot_step:
                    status_state["step"] = cur_step
                    status_state["total_steps"] = tot_step
                    changed = True
            now = time.monotonic()
            if changed and (now - last_update) >= 1.5:
                status_state["phase"] = phase
                status_state["elapsed_s"] = round(now - started, 1)
                _write_status(world_dir, status_state)
                loss_txt = f" loss={status_state['loss']:.4f}" if "loss" in status_state else ""
                step_txt = (
                    f" step={status_state['step']}/{status_state['total_steps']}"
                    if "step" in status_state and "total_steps" in status_state
                    else ""
                )
                _log_finetune(world_dir, "INFO", f"phase={phase}{step_txt}{loss_txt} elapsed={status_state['elapsed_s']}s")
                last_update = now
            if now - started > timeout:
                proc.kill()
                proc.wait(timeout=10)
                return -1, f"{phase} timed out after {timeout}s"
        rc = proc.wait()
    return rc, "\n".join(tail[-10:])


def finetune_status(world_dir: Path, *, min_dataset_size: int = DEFAULT_MIN_DATASET) -> dict:
    """Returns a concise JSON status snapshot for `/brain train status` and `monitor.py`."""
    world_dir = Path(world_dir)
    ft_dir = world_dir / "finetune"
    registry = load_registry(world_dir)
    last_status = {}
    sp = status_path(world_dir)
    if sp.is_file():
        try:
            last_status = json.loads(sp.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            last_status = {}

    db_path = world_dir / "brain.sqlite3"
    dataset_preview = {
        "total_decisions": 0,
        "accepted_sft": 0,
        "dpo_pairs": 0,
        "meets_min_dataset": False,
        "min_dataset_size": int(min_dataset_size),
    }
    if db_path.is_file():
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            built = build_dataset(
                db_path,
                Path(tmp),
                min_dataset_size=min_dataset_size,
                build_dpo=True,
            )
            dataset_preview = {
                "total_decisions": built.get("total_decisions", 0),
                "accepted_sft": built.get("accepted_sft", 0),
                "dpo_pairs": built.get("dpo_pairs", 0),
                "meets_min_dataset": built.get("meets_min_dataset", False),
                "min_dataset_size": int(min_dataset_size),
            }

    return {
        "world_dir": str(world_dir),
        "unsloth_bin": detect_unsloth_binary() or "",
        "active_model": registry.get("active_model", ""),
        "base_model": registry.get("base_model", ""),
        "versions_count": len(registry.get("versions", [])),
        "versions": [
            {
                "version": v.get("version"),
                "tag": v.get("tag"),
                "status": v.get("status"),
                "metrics": v.get("metrics"),
            }
            for v in registry.get("versions", [])[-5:]
        ],
        "disk_mb": round(dir_size_bytes(ft_dir) / (1024 * 1024), 1),
        "dataset": dataset_preview,
        "last_run": last_status,
    }


def run_sleep_finetune(
    cfg: FineTuneConfig,
    *,
    vram_probe_fn=None,
    ollama_ps_fn=None,
    train_exec_fn=None,
    export_exec_fn=None,
    deploy_fn=None,
    gate_fn=None,
) -> dict:
    """Executes the full sleep-phase fine-tuning pipeline: guard -> dataset -> train -> export -> deploy -> gate."""
    world_dir = Path(cfg.world_dir)
    ft_dir = world_dir / "finetune"
    run_id = time.strftime("run-%Y%m%d-%H%M%S")
    run_dir = ft_dir / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    log_file = run_dir / "train.log"

    spec, base_reason = resolve_trainable_base(cfg.current_model, cfg.base_model)
    state: dict = {
        "run_id": run_id,
        "state": "starting",
        "phase": "guard",
        "current_model": cfg.current_model,
        "trainable_base": spec.hf_model,
        "base_reason": base_reason,
        "started_at": time.time(),
        "dry_run": bool(cfg.dry_run),
    }
    _write_status(world_dir, state)
    _log_finetune(world_dir, "INFO", f"Starting sleep-phase run {run_id}: active={cfg.current_model} base={spec.hf_model}")

    # 1. Sleep-phase safety guard (gameplay idle + Ollama unloaded + VRAM + disk budget)
    _prune_old_runs(world_dir, cfg.max_disk_mb)
    ready, blockers = check_sleep_phase_ready(
        world_dir,
        ollama_url=cfg.ollama_url,
        max_disk_mb=cfg.max_disk_mb,
        min_free_vram_mib=cfg.min_free_vram_mib,
        unload_ollama=not cfg.dry_run,
        vram_probe_fn=vram_probe_fn,
        ollama_ps_fn=ollama_ps_fn,
    )
    if not ready:
        msg = "; ".join(blockers)
        state.update({"state": "blocked", "phase": "guard", "error": msg})
        _write_status(world_dir, state)
        _log_finetune(world_dir, "WARNING", f"Refused to start training: {msg}")
        return {"ok": False, "state": "blocked", "error": msg, "run_dir": str(run_dir)}

    # 2. Build rejection-sampled dataset from brain.sqlite3
    state.update({"state": "running", "phase": "dataset"})
    _write_status(world_dir, state)
    dataset_dir = run_dir / "dataset"
    ds = build_dataset(
        world_dir / "brain.sqlite3",
        dataset_dir,
        min_dataset_size=cfg.min_dataset_size,
        max_examples=cfg.max_examples,
        max_dpo_pairs=cfg.max_dpo_pairs,
        build_dpo=True,
    )
    state["dataset"] = {
        "total_decisions": ds.get("total_decisions", 0),
        "accepted_sft": ds.get("accepted_sft", 0),
        "dpo_pairs": ds.get("dpo_pairs", 0),
    }
    if not ds.get("ok") or not ds.get("meets_min_dataset"):
        msg = ds.get("error") or (
            f"Not enough verified successful decisions ({ds.get('accepted_sft', 0)} < {cfg.min_dataset_size} required)"
        )
        state.update({"state": "skipped", "phase": "dataset", "error": msg})
        _write_status(world_dir, state)
        _log_finetune(world_dir, "INFO", f"Skipped training: {msg}")
        return {"ok": False, "state": "skipped", "error": msg, "dataset": ds, "run_dir": str(run_dir)}

    _log_finetune(
        world_dir,
        "INFO",
        f"Dataset ready: {ds['accepted_sft']} verified SFT examples, {ds['dpo_pairs']} DPO pairs (from {ds['total_decisions']} decisions)",
    )

    # 3. Build Unsloth CLI config
    train_out_dir = run_dir / "checkpoint"
    unsloth_cfg = build_unsloth_config(
        spec,
        Path(ds["sft_path"]),
        train_out_dir,
        num_epochs=cfg.num_epochs,
        max_steps=cfg.max_steps,
        max_seq_length=cfg.max_seq_length,
    )
    cfg_path = run_dir / "unsloth-config.json"
    cfg_path.write_text(json.dumps(unsloth_cfg, indent=2) + "\n", encoding="utf-8")

    unsloth_bin = detect_unsloth_binary(cfg.unsloth_bin)
    if train_exec_fn is None and not unsloth_bin:
        msg = "Unsloth CLI not found (install Unsloth Studio or set LOCALAI_UNSLOTH_BIN)"
        state.update({"state": "failed", "phase": "train", "error": msg})
        _write_status(world_dir, state)
        _log_finetune(world_dir, "ERROR", msg)
        return {"ok": False, "state": "failed", "error": msg, "run_dir": str(run_dir)}

    if cfg.dry_run:
        dry_cmd = [unsloth_bin, "train", "--config", str(cfg_path), "--dry-run"] if unsloth_bin else []
        dry_ok = True
        dry_out = ""
        if dry_cmd:
            proc = subprocess.run(dry_cmd, capture_output=True, text=True, timeout=60)
            dry_ok = proc.returncode == 0
            dry_out = (proc.stdout + "\n" + proc.stderr).strip()[:600]
        state.update({"state": "dry_run_ok" if dry_ok else "failed", "phase": "dry_run", "dry_run_output": dry_out})
        _write_status(world_dir, state)
        _log_finetune(world_dir, "INFO", f"Dry-run {'passed' if dry_ok else 'failed'} for {spec.hf_model}")
        return {
            "ok": dry_ok,
            "state": state["state"],
            "config_path": str(cfg_path),
            "dataset": ds,
            "trainable_base": spec.hf_model,
            "base_reason": base_reason,
            "dry_run_output": dry_out,
            "run_dir": str(run_dir),
        }

    # 4. Run Unsloth LoRA/QLoRA SFT training
    state.update({"state": "running", "phase": "train"})
    _write_status(world_dir, state)
    _log_finetune(
        world_dir,
        "INFO",
        f"Training {spec.hf_model} (4bit={spec.load_in_4bit}, r={spec.lora_r}, seq={unsloth_cfg['training']['max_seq_length']}, max_steps={unsloth_cfg['training']['max_steps']})",
    )
    if train_exec_fn is not None:
        rc, tail = train_exec_fn(cfg_path, train_out_dir)
    else:
        rc, tail = _stream_subprocess(
            [unsloth_bin, "train", "--config", str(cfg_path)],
            world_dir,
            state,
            "train",
            log_file,
        )
    if rc != 0:
        msg = f"Unsloth training failed (rc={rc}): {tail[-300:]}"
        state.update({"state": "failed", "phase": "train", "error": msg})
        _write_status(world_dir, state)
        _log_finetune(world_dir, "ERROR", msg)
        return {"ok": False, "state": "failed", "error": msg, "run_dir": str(run_dir)}

    ckpt_dir = _find_lora_checkpoint(train_out_dir)
    if ckpt_dir is None:
        msg = f"No LoRA checkpoint found in {train_out_dir}"
        state.update({"state": "failed", "phase": "train", "error": msg})
        _write_status(world_dir, state)
        _log_finetune(world_dir, "ERROR", msg)
        return {"ok": False, "state": "failed", "error": msg, "run_dir": str(run_dir)}

    # 5. Export merged GGUF
    state.update({"state": "running", "phase": "export_gguf"})
    _write_status(world_dir, state)
    gguf_dir = run_dir / "gguf"
    gguf_dir.mkdir(parents=True, exist_ok=True)
    quant = cfg.quantization or spec.quantization
    _log_finetune(world_dir, "INFO", f"Exporting checkpoint {ckpt_dir.name} to GGUF ({quant})")
    if export_exec_fn is not None:
        rc, tail = export_exec_fn(ckpt_dir, gguf_dir, quant)
    else:
        rc, tail = _stream_subprocess(
            [
                unsloth_bin,
                "export",
                str(ckpt_dir),
                str(gguf_dir),
                "--format",
                "gguf",
                "--quantization",
                quant,
                "--max-seq-length",
                str(unsloth_cfg["training"]["max_seq_length"]),
            ],
            world_dir,
            state,
            "export_gguf",
            log_file,
        )
    if rc != 0:
        msg = f"GGUF export failed (rc={rc}): {tail[-300:]}"
        state.update({"state": "failed", "phase": "export_gguf", "error": msg})
        _write_status(world_dir, state)
        _log_finetune(world_dir, "ERROR", msg)
        return {"ok": False, "state": "failed", "error": msg, "run_dir": str(run_dir)}

    gguf_file = _find_exported_gguf(gguf_dir)
    if gguf_file is None:
        msg = f"No .gguf file produced in {gguf_dir}"
        state.update({"state": "failed", "phase": "export_gguf", "error": msg})
        _write_status(world_dir, state)
        _log_finetune(world_dir, "ERROR", msg)
        return {"ok": False, "state": "failed", "error": msg, "run_dir": str(run_dir)}

    # 6. Deploy versioned willow-<world>-vN model to Ollama (never overwrite base models)
    state.update({"state": "running", "phase": "deploy_ollama"})
    _write_status(world_dir, state)
    try:
        if deploy_fn is not None:
            deployed = deploy_fn(world_dir, gguf_file, cfg.current_model, run_dir)
        else:
            deployed = deploy_gguf_to_ollama(
                world_dir,
                gguf_file,
                base_ollama_model=cfg.current_model,
                run_dir=run_dir,
                ollama_url=cfg.ollama_url,
            )
    except Exception as exc:
        msg = f"Ollama deploy failed: {exc}"
        state.update({"state": "failed", "phase": "deploy_ollama", "error": msg})
        _write_status(world_dir, state)
        _log_finetune(world_dir, "ERROR", msg)
        return {"ok": False, "state": "failed", "error": msg, "run_dir": str(run_dir)}

    candidate_tag = deployed["tag"]
    state["candidate_model"] = candidate_tag
    _log_finetune(world_dir, "INFO", f"Deployed candidate model {candidate_tag} to Ollama; running promotion gate")

    # 7. Promotion gate (benchmark + live-brain smoke test)
    state.update({"state": "running", "phase": "promotion_gate"})
    _write_status(world_dir, state)
    try:
        if gate_fn is not None:
            gate_res = gate_fn(world_dir, cfg.current_model, candidate_tag, run_dir)
        else:
            gate_res = evaluate_and_promote(
                world_dir,
                cfg.current_model,
                candidate_tag,
                run_dir,
                ollama_url=cfg.ollama_url,
            )
    except Exception as exc:
        msg = f"Promotion gate error: {exc}"
        state.update({"state": "failed", "phase": "promotion_gate", "error": msg})
        _write_status(world_dir, state)
        _log_finetune(world_dir, "ERROR", msg)
        return {"ok": False, "state": "failed", "error": msg, "run_dir": str(run_dir)}

    promoted = bool(gate_res.get("promoted"))
    state.update({
        "state": "promoted" if promoted else "rejected",
        "phase": "complete",
        "promoted": promoted,
        "active_model": gate_res.get("active_model", cfg.current_model),
        "reason": gate_res.get("reason", ""),
        "finished_at": time.time(),
    })
    _write_status(world_dir, state)
    _log_finetune(
        world_dir,
        "INFO",
        f"Finished run {run_id}: candidate={candidate_tag} promoted={promoted} ({gate_res.get('reason', '')})",
    )
    return {
        "ok": True,
        "state": state["state"],
        "promoted": promoted,
        "candidate_model": candidate_tag,
        "active_model": state["active_model"],
        "reason": gate_res.get("reason", ""),
        "dataset": ds,
        "gate": gate_res,
        "run_dir": str(run_dir),
    }

"""Opt-in, sleep-phase local fine-tuning pipeline for Willow-Bot using Unsloth.

All orchestration modules in this package use the Python standard library only so they run
under the same system Python as brain/server.py, invoking Unsloth as an isolated subprocess
only during sleep phases when Minecraft and Ollama VRAM are unloaded.
"""

from .config import (
    DEFAULT_MAX_DISK_MB,
    DEFAULT_MIN_DATASET,
    FineTuneConfig,
    TrainableBaseSpec,
    build_unsloth_config,
    detect_unsloth_binary,
    resolve_trainable_base,
    sanitize_world_slug,
    world_model_tag,
)
from .dataset import build_dataset
from .deploy import build_modelfile, deploy_gguf_to_ollama, extract_ollama_parameters, load_registry, save_registry
from .gate import evaluate_and_promote, rollback, should_promote
from .runner import check_sleep_phase_ready, finetune_status, run_sleep_finetune

__all__ = [
    "DEFAULT_MAX_DISK_MB",
    "DEFAULT_MIN_DATASET",
    "FineTuneConfig",
    "TrainableBaseSpec",
    "build_dataset",
    "build_modelfile",
    "build_unsloth_config",
    "check_sleep_phase_ready",
    "deploy_gguf_to_ollama",
    "detect_unsloth_binary",
    "evaluate_and_promote",
    "extract_ollama_parameters",
    "finetune_status",
    "load_registry",
    "resolve_trainable_base",
    "rollback",
    "run_sleep_finetune",
    "sanitize_world_slug",
    "save_registry",
    "should_promote",
    "world_model_tag",
]

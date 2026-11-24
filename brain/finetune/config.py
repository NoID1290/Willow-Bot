"""Hardware-aware 12 GB VRAM fine-tuning configuration and Unsloth model mapping.

Verified against Unsloth Studio CLI (`unsloth 2026.11.11`, `~/.local/bin/unsloth`) on an
NVIDIA RTX 4070 Ti (12 GB VRAM / ~11.6 GiB usable).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import os
from pathlib import Path
import re
import shutil

DEFAULT_OLLAMA = "http://127.0.0.1:11434"
DEFAULT_MIN_DATASET = 50
DEFAULT_MAX_DISK_MB = 8192
DEFAULT_MAX_EXAMPLES = 2000
DEFAULT_MAX_DPO_PAIRS = 1000
DEFAULT_MAX_SEQ_LENGTH = 2048
DEFAULT_QUANTIZATION = "q4_k_m"
DEFAULT_MIN_FREE_VRAM_MIB = 8500
VALID_SCHEDULES = ("manual", "on_stop", "on_quit")


@dataclass(frozen=True)
class TrainableBaseSpec:
    """Verified Unsloth trainable base specification sized for 12 GB VRAM."""

    hf_model: str
    family: str
    load_in_4bit: bool
    lora_r: int
    lora_alpha: int
    batch_size: int
    gradient_accumulation_steps: int
    max_seq_length: int
    learning_rate: float
    target_modules: str
    vision_all_linear: bool
    finetune_vision_layers: bool
    est_vram_gb: float
    quantization: str
    notes: str


# Official Unsloth trainable bases verified from studio/backend/assets/configs/model_defaults/
# and sized conservatively for a 12 GB VRAM GPU (~11.6 GiB usable).
TRAINABLE_BASES: dict[str, TrainableBaseSpec] = {
    "gemma4-e2b": TrainableBaseSpec(
        hf_model="unsloth/gemma-4-E2B-it",
        family="gemma4",
        load_in_4bit=True,
        lora_r=8,
        lora_alpha=8,
        batch_size=1,
        gradient_accumulation_steps=4,
        max_seq_length=2048,
        learning_rate=2e-4,
        target_modules="all-linear",
        vision_all_linear=True,
        finetune_vision_layers=False,
        est_vram_gb=8.0,
        quantization="q4_k_m",
        notes="Gemma 4 E2B QLoRA (4-bit, text-only LoRA with frozen vision tower); fits 12 GB with headroom.",
    ),
    "gemma4-e4b": TrainableBaseSpec(
        hf_model="unsloth/gemma-4-E4B-it",
        family="gemma4",
        load_in_4bit=True,
        lora_r=8,
        lora_alpha=8,
        batch_size=1,
        gradient_accumulation_steps=4,
        max_seq_length=2048,
        learning_rate=2e-4,
        target_modules="all-linear",
        vision_all_linear=True,
        finetune_vision_layers=False,
        est_vram_gb=10.5,
        quantization="q4_k_m",
        notes="Gemma 4 E4B QLoRA (4-bit, text-only LoRA); largest Gemma 4 variant that fits 12 GB VRAM.",
    ),
    "qwen3.5-4b": TrainableBaseSpec(
        hf_model="unsloth/Qwen3.5-4B",
        family="qwen35",
        # Unsloth docs warn against 4-bit QLoRA on Qwen 3.5 due to GatedDeltaNet quantization drift.
        # 4B in bf16 LoRA fits ~10 GB VRAM with gradient_checkpointing='unsloth' and frozen vision layers.
        load_in_4bit=False,
        lora_r=16,
        lora_alpha=16,
        batch_size=1,
        gradient_accumulation_steps=4,
        max_seq_length=2048,
        learning_rate=2e-4,
        target_modules="all-linear",
        vision_all_linear=True,
        finetune_vision_layers=False,
        est_vram_gb=10.0,
        quantization="q4_k_m",
        notes="Qwen 3.5 4B bf16 LoRA (load_in_4bit=False per Unsloth GatedDeltaNet guidance); ~10 GB VRAM.",
    ),
    "lfm3-2b": TrainableBaseSpec(
        hf_model="LiquidAI/LFM3-Omni-2B",
        family="lfm3",
        load_in_4bit=True,
        lora_r=16,
        lora_alpha=16,
        batch_size=1,
        gradient_accumulation_steps=4,
        max_seq_length=2048,
        learning_rate=2e-4,
        target_modules="all-linear",
        vision_all_linear=True,
        finetune_vision_layers=False,
        est_vram_gb=7.5,
        quantization="q4_k_m",
        notes="LFM3 Omni 2B QLoRA with all-linear (required for w1/w2/w3 MLP projections).",
    ),
    "lfm2-1.2b": TrainableBaseSpec(
        hf_model="unsloth/LFM2-1.2B",
        family="lfm2",
        load_in_4bit=True,
        lora_r=16,
        lora_alpha=16,
        batch_size=1,
        gradient_accumulation_steps=4,
        max_seq_length=2048,
        learning_rate=2e-4,
        target_modules="all-linear",
        vision_all_linear=False,
        finetune_vision_layers=False,
        est_vram_gb=5.5,
        quantization="q4_k_m",
        notes="LFM2 1.2B QLoRA; lightweight text model well within 12 GB VRAM.",
    ),
}


def resolve_trainable_base(active_ollama_model: str, explicit_base: str = "") -> tuple[TrainableBaseSpec, str]:
    """Maps the active Ollama model (or explicit user override) to a 12 GB-safe Unsloth base.

    Returns (TrainableBaseSpec, reason_note).
    """
    explicit = (explicit_base or "").strip()
    if explicit:
        lower_ex = explicit.lower()
        for key, spec in TRAINABLE_BASES.items():
            if lower_ex == key or lower_ex == spec.hf_model.lower():
                return spec, f"Explicit trainable base selected: {spec.hf_model}"
        # Custom HuggingFace repo or local checkpoint path provided by user
        is_qwen35 = "qwen3.5" in lower_ex or "qwen3_5" in lower_ex
        custom = TrainableBaseSpec(
            hf_model=explicit,
            family="qwen35" if is_qwen35 else "custom",
            load_in_4bit=not is_qwen35,
            lora_r=16,
            lora_alpha=16,
            batch_size=1,
            gradient_accumulation_steps=4,
            max_seq_length=2048,
            learning_rate=2e-4,
            target_modules="all-linear",
            vision_all_linear=True,
            finetune_vision_layers=False,
            est_vram_gb=10.0,
            quantization=DEFAULT_QUANTIZATION,
            notes="User-specified base model with conservative 12 GB LoRA settings.",
        )
        return custom, f"User-specified trainable base: {explicit}"

    lower = (active_ollama_model or "").strip().lower()
    if "gemma4" in lower or "gemma-4" in lower:
        if "e2b" in lower:
            spec = TRAINABLE_BASES["gemma4-e2b"]
            return spec, f"Matched Gemma 4 E2B -> {spec.hf_model}"
        if "e4b" in lower:
            spec = TRAINABLE_BASES["gemma4-e4b"]
            return spec, f"Matched Gemma 4 E4B -> {spec.hf_model}"
        # gemma4:12b-it-qat / gemma4:12b / gemma4:26b / 31b cannot train on 12 GB VRAM
        spec = TRAINABLE_BASES["gemma4-e4b"]
        return (
            spec,
            f"Active model '{active_ollama_model}' exceeds 12 GB QLoRA training budget (and QAT GGUF builds "
            f"are inference-only); using 12 GB-trainable Gemma 4 base '{spec.hf_model}'.",
        )
    if "qwen3.5" in lower or "qwen3_5" in lower or "qwen35" in lower:
        spec = TRAINABLE_BASES["qwen3.5-4b"]
        if any(tok in lower for tok in ("9b", "14b", "27b", "32b", "35b")):
            return (
                spec,
                f"Active model '{active_ollama_model}' exceeds 12 GB LoRA budget (Qwen 3.5 requires bf16 LoRA, "
                f"~22 GB for 9B); using 12 GB-trainable '{spec.hf_model}' (bf16 LoRA, ~10 GB VRAM).",
            )
        return spec, f"Matched Qwen 3.5 -> {spec.hf_model} (bf16 LoRA per Unsloth Qwen 3.5 guidance)"
    if "lfm3" in lower:
        spec = TRAINABLE_BASES["lfm3-2b"]
        return spec, f"Matched LFM3 -> {spec.hf_model}"
    if "lfm2" in lower or "lfm" in lower:
        spec = TRAINABLE_BASES["lfm2-1.2b"]
        return spec, f"Matched LFM -> {spec.hf_model}"

    spec = TRAINABLE_BASES["gemma4-e2b"]
    return (
        spec,
        f"No direct 12 GB trainable mapping for '{active_ollama_model}'; defaulting to lightweight "
        f"12 GB-safe base '{spec.hf_model}'. Set fineTuneBaseModel in config.json to override.",
    )


@dataclass
class FineTuneConfig:
    world_dir: Path
    current_model: str
    ollama_url: str = DEFAULT_OLLAMA
    base_model: str = ""
    min_dataset_size: int = DEFAULT_MIN_DATASET
    max_disk_mb: int = DEFAULT_MAX_DISK_MB
    max_examples: int = DEFAULT_MAX_EXAMPLES
    max_dpo_pairs: int = DEFAULT_MAX_DPO_PAIRS
    max_seq_length: int = DEFAULT_MAX_SEQ_LENGTH
    num_epochs: int = 2
    max_steps: int = 120
    quantization: str = DEFAULT_QUANTIZATION
    dpo_enabled: bool = False
    min_free_vram_mib: int = DEFAULT_MIN_FREE_VRAM_MIB
    unsloth_bin: str = ""
    dry_run: bool = False

    def to_dict(self) -> dict:
        d = asdict(self)
        d["world_dir"] = str(self.world_dir)
        return d


def detect_unsloth_binary(explicit: str = "") -> str | None:
    """Locate the Unsloth CLI executable without invoking it."""
    candidates = []
    if explicit:
        candidates.append(explicit)
    env_bin = os.environ.get("LOCALAI_UNSLOTH_BIN", "").strip()
    if env_bin:
        candidates.append(env_bin)
    found = shutil.which("unsloth")
    if found:
        candidates.append(found)
    candidates.extend([
        str(Path.home() / ".local" / "bin" / "unsloth"),
        str(Path.home() / ".unsloth" / "studio" / "unsloth_studio" / "bin" / "unsloth"),
    ])
    for cand in candidates:
        p = Path(cand).expanduser()
        if p.is_file() and os.access(p, os.X_OK):
            return str(p)
    return None


def build_unsloth_config(
    spec: TrainableBaseSpec,
    dataset_path: Path,
    output_dir: Path,
    *,
    num_epochs: int = 2,
    max_steps: int = 120,
    max_seq_length: int | None = None,
) -> dict:
    """Builds a JSON config strictly conforming to `unsloth_cli.config.Config` (`extra = 'forbid'`)."""
    seq_len = min(int(max_seq_length or spec.max_seq_length), 2048)
    epochs = max(0, int(num_epochs))
    steps = max(0, int(max_steps))
    if epochs == 0 and steps == 0:
        steps = 60
    return {
        "model": spec.hf_model,
        "data": {
            "local_dataset": [str(dataset_path)],
            "format_type": "conversational",
        },
        "training": {
            "training_type": "lora",
            "max_seq_length": seq_len,
            "load_in_4bit": bool(spec.load_in_4bit),
            "trust_remote_code": False,
            "output_dir": str(output_dir),
            "num_epochs": epochs,
            "learning_rate": float(spec.learning_rate),
            "batch_size": int(spec.batch_size),
            "gradient_accumulation_steps": int(spec.gradient_accumulation_steps),
            "warmup_steps": 5,
            "max_steps": steps,
            "save_steps": 0,
            "weight_decay": 0.01,
            "random_seed": 3407,
            "packing": False,
            "train_on_completions": True,
            "gradient_checkpointing": "unsloth",
        },
        "lora": {
            "lora_r": int(spec.lora_r),
            "lora_alpha": int(spec.lora_alpha),
            "lora_dropout": 0.0,
            "target_modules": spec.target_modules,
            "vision_all_linear": bool(spec.vision_all_linear),
            "use_rslora": False,
            "use_loftq": False,
            "use_dora": False,
            "finetune_vision_layers": bool(spec.finetune_vision_layers),
            "finetune_language_layers": True,
            "finetune_attention_modules": True,
            "finetune_mlp_modules": True,
        },
        "logging": {
            "enable_wandb": False,
            "enable_tensorboard": False,
        },
    }


def sanitize_world_slug(world_dir: Path) -> str:
    """Derives a safe lowercase Ollama tag slug from a world's localai/ directory."""
    path = Path(world_dir).resolve()
    name = path.parent.name if path.name == "localai" else path.name
    slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")
    if not slug:
        slug = "world"
    return slug[:32]


def world_model_tag(world_dir: Path, version: int) -> str:
    if int(version) < 1:
        raise ValueError("version must be >= 1")
    return f"willow-{sanitize_world_slug(world_dir)}-v{int(version)}"

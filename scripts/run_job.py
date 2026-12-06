#!/usr/bin/env python3
"""Deterministic MOSS-Image LoKr training runner for Colab + ostris/ai-toolkit."""

from __future__ import annotations

import argparse
import os
import signal
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_TEMPLATE = REPO_ROOT / "templates" / "moss_image_lokr.yaml"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}

if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from sync_to_drive import DriveSyncWatcher  # noqa: E402


@dataclass(frozen=True)
class GpuInfo:
    name: str
    vram_mib: int
    compute_cap: tuple[int, int]


PROFILES: dict[str, dict[str, Any]] = {
    "g4_96g": {
        "name": "g4_96g",
        "quantize": False,
        "qtype": "convrot8",
        "quantize_te": False,
        "qtype_te": "convrot8",
        "low_vram": False,
        "cache_text_embeddings": False,
        "caption_dropout_rate": 0.05,
        "batch_size": 4,
        "gradient_checkpointing": False,
        "optimizer": "adamw",
        "resolution": [768, 1024],
        "save_every": 250,
        "sample_every": 250,
        "sample_width": 1024,
        "sample_height": 1024,
        "max_sample_prompts": 2,
    },
    "a100_80g": {
        "name": "a100_80g",
        "quantize": False,
        "qtype": "convrot8",
        "quantize_te": False,
        "qtype_te": "convrot8",
        "low_vram": False,
        "cache_text_embeddings": False,
        "caption_dropout_rate": 0.05,
        "batch_size": 1,
        "gradient_checkpointing": True,
        "optimizer": "adamw8bit",
        "resolution": [768, 1024],
        "save_every": 200,
        "sample_every": 200,
        "sample_width": 1024,
        "sample_height": 1024,
        "max_sample_prompts": 4,
    },
    "a100_40g": {
        "name": "a100_40g",
        "quantize": False,
        "qtype": "convrot8",
        "quantize_te": True,
        "qtype_te": "convrot8",
        "low_vram": False,
        "cache_text_embeddings": False,
        "caption_dropout_rate": 0.05,
        "batch_size": 1,
        "gradient_checkpointing": True,
        "optimizer": "adamw8bit",
        "resolution": [768, 1024],
        "save_every": 200,
        "sample_every": 200,
        "sample_width": 1024,
        "sample_height": 1024,
        "max_sample_prompts": 4,
    },
    "l4_24g": {
        "name": "l4_24g",
        "quantize": True,
        "qtype": "convrot8",
        "quantize_te": True,
        "qtype_te": "convrot8",
        "low_vram": True,
        "cache_text_embeddings": True,
        "caption_dropout_rate": 0.0,
        "batch_size": 1,
        "gradient_checkpointing": True,
        "optimizer": "adamw8bit",
        "resolution": [512, 768],
        "save_every": 200,
        "sample_every": 200,
        "sample_width": 768,
        "sample_height": 768,
        "max_sample_prompts": 2,
    },
}


def load_env_file(env_path: Path) -> dict[str, str]:
    """Parse KEY=VALUE pairs from a dotenv file."""
    loaded: dict[str, str] = {}
    if not env_path.is_file():
        return loaded
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
            val = val[1:-1]
        if key:
            loaded[key] = val
    return loaded


def detect_gpu() -> GpuInfo:
    """Query local NVIDIA GPU via nvidia-smi."""
    cmd = [
        "nvidia-smi",
        "--query-gpu=name,memory.total,compute_cap",
        "--format=csv,noheader,nounits",
    ]
    out = subprocess.check_output(cmd, text=True).strip()
    if not out:
        raise RuntimeError("nvidia-smi returned no GPU information.")
    first = out.splitlines()[0]
    parts = [p.strip() for p in first.split(",")]
    if len(parts) < 3:
        raise RuntimeError(f"Unexpected nvidia-smi output: {first!r}")
    name = parts[0]
    vram_mib = int(float(parts[1]))
    cap_parts = parts[2].split(".")
    compute_cap = (int(cap_parts[0]), int(cap_parts[1]) if len(cap_parts) > 1 else 0)
    return GpuInfo(name=name, vram_mib=vram_mib, compute_cap=compute_cap)


def select_hardware_profile(gpu: GpuInfo) -> dict[str, Any]:
    """Select verified VRAM/quantization profile; reject pre-Ampere or <20GB GPUs."""
    if gpu.compute_cap < (8, 0):
        raise RuntimeError(
            f"Unsupported GPU {gpu.name} (SM {gpu.compute_cap[0]}.{gpu.compute_cap[1]}). "
            "MOSS-Image requires native bf16 (Ampere SM >= 8.0: L4, A100, RTX PRO 6000 Blackwell)."
        )
    if gpu.vram_mib < 20000:
        raise RuntimeError(
            f"Insufficient VRAM on {gpu.name} ({gpu.vram_mib} MiB). Minimum 20000 MiB (L4 24GB)."
        )
    if gpu.vram_mib >= 90000:
        return dict(PROFILES["g4_96g"])
    if gpu.vram_mib >= 70000:
        return dict(PROFILES["a100_80g"])
    if gpu.vram_mib >= 38000:
        return dict(PROFILES["a100_40g"])
    return dict(PROFILES["l4_24g"])


def count_dataset_images(dataset_dir: Path) -> int:
    if not dataset_dir.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {dataset_dir}")
    count = sum(
        1
        for p in dataset_dir.iterdir()
        if p.is_file()
        and not p.name.startswith(".")
        and p.suffix.lower() in IMAGE_EXTENSIONS
    )
    if count == 0:
        raise ValueError(f"No images found in {dataset_dir}")
    return count


def compute_steps(
    num_images: int,
    save_every: int = 200,
    min_steps: int = 1000,
    max_steps: int = 2000,
) -> int:
    """Scale step budget to dataset size, clamped and rounded to save_every."""
    raw = max(min_steps, min(max_steps, num_images * 40))
    rounded = int(round(raw / save_every) * save_every)
    return max(min_steps, min(max_steps, rounded))


def validate_moss_invariants(cfg: dict[str, Any]) -> None:
    """Assert critical MOSS-Image architectural and ai-toolkit invariants."""
    proc = cfg["config"]["process"][0]
    model = proc["model"]
    net = proc["network"]
    train = proc["train"]
    ds = proc["datasets"][0]

    assert model["arch"] == "moss_image:base", f"Expected moss_image:base, got {model['arch']}"
    assert (
        model["name_or_path"] == "OpenMOSS-Team/MOSS-Image-Base"
    ), f"Expected OpenMOSS-Team/MOSS-Image-Base, got {model['name_or_path']}"
    assert train["train_text_encoder"] is False, "train_text_encoder must be False"
    skip_layers = model.get("model_kwargs", {}).get("uncond_skip_layers", [])
    assert 22 in skip_layers, f"Layer 22 must be in uncond_skip_layers, got {skip_layers}"
    ignored = net.get("network_kwargs", {}).get("ignore_if_contains", [])
    assert "layers.22." in ignored, f"layers.22. must be in ignore_if_contains, got {ignored}"
    assert net["type"] == "lokr", f"Expected lokr network, got {net['type']}"
    assert net.get("lokr_full_rank") is True, "lokr_full_rank must be True"
    assert (
        train["cache_text_embeddings"] == ds["cache_text_embeddings"]
    ), "train.cache_text_embeddings must match datasets[0].cache_text_embeddings"
    if train["cache_text_embeddings"]:
        assert (
            ds["caption_dropout_rate"] == 0.0
        ), "caption_dropout_rate must be 0.0 when cache_text_embeddings is True"


def render_config(
    *,
    run_name: str,
    trigger_word: str,
    dataset_dir: Path,
    output_dir: Path,
    profile: dict[str, Any],
    steps: int,
    save_every: int | None = None,
    sample_every: int | None = None,
    max_sample_prompts: int | None = None,
    batch_size: int | None = None,
    gradient_checkpointing: bool | None = None,
    optimizer: str | None = None,
    lr: float = 0.0001,
    mask_dir: Path | None = None,
    mask_min_value: float = 0.1,
    template_path: Path = DEFAULT_TEMPLATE,
) -> dict[str, Any]:
    """Render and validate a MOSS-Image LoKr config dict."""
    cfg = yaml.safe_load(template_path.read_text(encoding="utf-8"))
    cfg["config"]["name"] = run_name
    proc = cfg["config"]["process"][0]
    proc["training_folder"] = str(output_dir)
    proc["trigger_word"] = trigger_word

    eff_save_every = int(save_every if save_every is not None else profile.get("save_every", 200))
    eff_sample_every = int(
        sample_every if sample_every is not None else profile.get("sample_every", eff_save_every)
    )
    eff_max_prompts = int(
        max_sample_prompts
        if max_sample_prompts is not None
        else profile.get("max_sample_prompts", 4)
    )
    eff_batch_size = int(batch_size if batch_size is not None else profile.get("batch_size", 1))
    eff_grad_ckpt = bool(
        gradient_checkpointing
        if gradient_checkpointing is not None
        else profile.get("gradient_checkpointing", True)
    )
    eff_optimizer = str(
        optimizer if optimizer is not None else profile.get("optimizer", "adamw8bit")
    )

    proc["save"]["save_every"] = eff_save_every
    proc["save"]["max_step_saves_to_keep"] = max(8, (steps // eff_save_every) + 2)

    ds = proc["datasets"][0]
    ds["folder_path"] = str(dataset_dir)
    ds["resolution"] = list(profile["resolution"])
    ds["cache_text_embeddings"] = bool(profile["cache_text_embeddings"])
    ds["caption_dropout_rate"] = float(profile["caption_dropout_rate"])
    if mask_dir is not None:
        ds["mask_path"] = str(mask_dir)
        ds["mask_min_value"] = float(mask_min_value)
    else:
        ds.pop("mask_path", None)
        ds.pop("mask_min_value", None)

    train = proc["train"]
    train["batch_size"] = eff_batch_size
    train["steps"] = int(steps)
    train["gradient_checkpointing"] = eff_grad_ckpt
    train["optimizer"] = eff_optimizer
    train["lr"] = float(lr)
    train["cache_text_embeddings"] = bool(profile["cache_text_embeddings"])

    model = proc["model"]
    model["quantize"] = bool(profile["quantize"])
    model["qtype"] = profile["qtype"]
    model["quantize_te"] = bool(profile["quantize_te"])
    model["qtype_te"] = profile["qtype_te"]
    model["low_vram"] = bool(profile["low_vram"])

    sample = proc["sample"]
    sample["sample_every"] = eff_sample_every
    sample["width"] = int(profile["sample_width"])
    sample["height"] = int(profile["sample_height"])
    sample["prompts"] = sample["prompts"][:eff_max_prompts]

    validate_moss_invariants(cfg)
    return cfg


def build_subprocess_env(env_file: Path | None) -> dict[str, str]:
    env = dict(os.environ)
    candidates = [env_file] if env_file else [Path("/content/work/.env"), REPO_ROOT / ".env"]
    for cand in candidates:
        if cand and cand.is_file():
            for k, v in load_env_file(cand).items():
                env.setdefault(k, v)
    env.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")
    return env


def main() -> int:
    parser = argparse.ArgumentParser(description="Run MOSS-Image LoKr training job")
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--trigger", default="ohwx")
    parser.add_argument("--dataset-dir", type=Path, default=Path("/content/work/dataset"))
    parser.add_argument("--mask-dir", type=Path, default=None)
    parser.add_argument("--use-masks", action="store_true")
    parser.add_argument("--mask-min-value", type=float, default=0.1)
    parser.add_argument("--output-dir", type=Path, default=Path("/content/work/output"))
    parser.add_argument("--drive-out-dir", type=Path, default=None)
    parser.add_argument("--ai-toolkit-dir", type=Path, default=Path("/content/ai-toolkit"))
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--save-every", type=int, default=None)
    parser.add_argument("--sample-every", type=int, default=None)
    parser.add_argument("--max-sample-prompts", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--no-gradient-checkpointing", action="store_true")
    parser.add_argument("--optimizer", choices=["adamw", "adamw8bit"], default=None)
    parser.add_argument("--lr", type=float, default=0.0001)
    parser.add_argument(
        "--profile",
        choices=["auto", "g4_96g", "a100_80g", "a100_40g", "l4_24g"],
        default="auto",
    )
    parser.add_argument("--env-file", type=Path, default=None)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if args.profile == "auto":
        gpu = detect_gpu()
        profile = select_hardware_profile(gpu)
        print(
            f"[gpu] {gpu.name} ({gpu.vram_mib} MiB, SM {gpu.compute_cap[0]}.{gpu.compute_cap[1]}) "
            f"-> profile={profile['name']}"
        )
    else:
        profile = dict(PROFILES[args.profile])
        print(f"[gpu] manual profile={profile['name']}")

    num_images = count_dataset_images(args.dataset_dir)
    save_every = args.save_every if args.save_every is not None else int(profile.get("save_every", 200))
    steps = args.steps if args.steps is not None else compute_steps(num_images, save_every)
    grad_ckpt = False if args.no_gradient_checkpointing else None

    mask_dir = args.mask_dir
    if mask_dir is None and args.use_masks:
        default_masks = Path("/content/work/masks")
        if default_masks.is_dir() and any(default_masks.iterdir()):
            mask_dir = default_masks

    cfg = render_config(
        run_name=args.run_name,
        trigger_word=args.trigger,
        dataset_dir=args.dataset_dir,
        output_dir=args.output_dir,
        profile=profile,
        steps=steps,
        save_every=save_every,
        sample_every=args.sample_every,
        max_sample_prompts=args.max_sample_prompts,
        batch_size=args.batch_size,
        gradient_checkpointing=grad_ckpt,
        optimizer=args.optimizer,
        lr=args.lr,
        mask_dir=mask_dir,
        mask_min_value=args.mask_min_value,
    )

    run_dir = args.output_dir / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    config_path = run_dir / "config.yaml"
    config_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    log_path = run_dir / "train.log"

    print(
        f"[job] run={args.run_name} images={num_images} steps={steps} "
        f"masks={'on' if mask_dir else 'off'} config={config_path}"
    )

    if args.dry_run:
        return 0

    run_py = args.ai_toolkit_dir / "run.py"
    if not run_py.is_file():
        raise FileNotFoundError(f"ai-toolkit run.py not found at {run_py}")

    watcher: DriveSyncWatcher | None = None
    if args.drive_out_dir is not None:
        drive_run_dir = args.drive_out_dir / args.run_name
        watcher = DriveSyncWatcher(run_dir, drive_run_dir, interval_sec=30.0)
        watcher.start()
        print(f"[sync] watching {run_dir} -> {drive_run_dir}")

    env = build_subprocess_env(args.env_file)
    cmd = [sys.executable, str(run_py), str(config_path), "-l", str(log_path)]
    proc = subprocess.Popen(cmd, cwd=str(args.ai_toolkit_dir), env=env)

    def _forward_signal(signum: int, _frame: Any) -> None:
        if proc.poll() is None:
            proc.send_signal(signum)

    prev_sigterm = signal.signal(signal.SIGTERM, _forward_signal)
    try:
        return proc.wait()
    except KeyboardInterrupt:
        if proc.poll() is None:
            proc.terminate()
            proc.wait(timeout=30)
        return 130
    finally:
        signal.signal(signal.SIGTERM, prev_sigterm)
        if watcher is not None:
            watcher.stop_and_final_sync()


if __name__ == "__main__":
    raise SystemExit(main())

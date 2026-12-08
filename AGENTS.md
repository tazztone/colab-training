# Colab MOSS-Image LoKr Training Rules

## Environment & Storage
- Stage all active datasets, masks, latent caches, logs, and checkpoints on local NVMe (`/content/work/`). Never write active training outputs directly to `/content/drive/` FUSE.
- Do NOT store base MOSS-Image or Qwen3.5 weights on Google Drive; pull them directly from Hugging Face onto Colab NVMe (`HF_XET_HIGH_PERFORMANCE=1`). Keep Drive for raw dataset zips, prepped caption/mask caches, and finished LoKr checkpoints.
- Secrets (`HF_TOKEN`, `OPENROUTER_API_KEY`) live in `/content/work/.env` (created by `colab_launch.ipynb` Cell 1 or uploaded securely via `scripts/colab_cli.py up`, `chmod 600`). Never copy `.env` into `/content/trainer` or Google Drive.

## Deterministic CLI First
- Do NOT hand-edit YAML configs or spawn ad-hoc background sync loops. Always use:
  - `python3 scripts/colab_cli.py` (optional local orchestrator wrapping `google-colab-cli` for guided `up`, `queue`, `upload-dataset`, `prep`, `qa`, `train`, `pull-samples`, `status`, and `stop` lifecycles).
  - `python3 scripts/prep_dataset.py` (unzip/flatten, EXIF transpose, OpenRouter VLM captioning, optional BiRefNet masking + QA contact sheet, Drive prep cache).
  - `python3 scripts/run_job.py` (GPU tier detection, YAML rendering + invariant checks, supervised `ai-toolkit/run.py` execution, crash-safe Drive sync with guaranteed final flush).

## Hardware Guardrails
- Require NVIDIA Ampere+ (`SM >= 8.0`) and `>= 20 GB` VRAM. Reject T4 (`SM 7.5`, no native `bf16`).
- `run_job.py` auto-selects verified VRAM profiles:
  - **G4 96 GB (RTX PRO 6000 Blackwell, SM 12.0 — Recommended):** full `bf16` DiT + TE (`quantize: false`, `low_vram: false`), `batch_size: 2–4`, `gradient_checkpointing: false`, `optimizer: "adamw"` (native PyTorch SDPA + FP32 AdamW avoids older `bitsandbytes`/`xformers` `sm_120` kernel fallbacks), `[768, 1024]`, `sample_every: 250`, 2 sample prompts @ `1024x1024`.
  - **A100 80 GB:** full `bf16` DiT + TE, `[768, 1024]`, 4 sample prompts @ `1024x1024`.
  - **A100 40 GB:** `bf16` DiT + `convrot8` TE (`quantize_te: true, qtype_te: convrot8`), `[768, 1024]`.
  - **L4 24 GB:** `convrot8` DiT + TE (`quantize: true, quantize_te: true`), `low_vram: true`, `cache_text_embeddings: true` on both `train` and `datasets[0]`, `caption_dropout_rate: 0.0`, `[512, 768]`, 2 sample prompts @ `768x768`.

## MOSS-Image (`moss_image:base`) Hard Constraints
- Always train on `OpenMOSS-Team/MOSS-Image-Base` (`arch: "moss_image:base"`), never SFT.
- Keep `train_text_encoder: false`.
- Always exclude block 22 from guidance and adapter weights:
  - `model.model_kwargs.uncond_skip_layers: [22]`
  - `network.network_kwargs.ignore_if_contains: ["layers.22."]`
- Use `type: "lokr"`, `lokr_full_rank: true`, `lokr_factor: 8`, `optimizer: "adamw"` (G4 96 GB) or `"adamw8bit"` (A100/L4), `lr: 0.0001`, `timestep_type: "sigmoid"`, `ema_config.use_ema: false`.
- Use `[trigger]` placeholder in `.txt` captions and sample prompts; set `trigger_word` once in YAML.
- If masked loss is enabled (`--mask-dir` / `--use-masks`), set `mask_min_value: 0.1` so background retains 10% gradient regularization.

## Mandatory QA Gates
- Before launching training: inspect 3 sample `.txt` captions (confirm `[trigger]` prefix, variable traits described, no hallucinations) and inspect `/content/work/mask_preview.jpg` if `--mask` was used (fix or drop any flagged `<15%` or `>85%` coverage masks).
- Mid-run: inspect sample grids every 200 steps; stop early if facial distortion / overfitting appears.
- ComfyUI evaluation: LoKr keeps `proj.qkv` fused on save -> evaluate on fused ComfyUI **MOSS-Image-SFT (bf16)** without any Turbo LoRA attached (`res_multistep` + `simple`, 30–35 steps, CFG 3.0–4.0, Shift 5.0, SLG layer 22).

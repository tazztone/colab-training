# colab-training

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tazztone/colab-training/blob/main/colab_launch.ipynb)

Dead-simple, crash-safe MOSS-Image character LoKr training harness for Google Colab (AI Pro) using `ostris/ai-toolkit` and native Antigravity CLI (`agy`).

## 3-Step Quickstart

1. Upload your character image archive (20–45 images, `.zip`) to your Google Drive folder (e.g. `/content/drive/MyDrive/<your_folder>/my_char.zip`).
2. Open [`colab_launch.ipynb`](colab_launch.ipynb) via the **Open in Colab** badge (requests **A100** + **High-RAM** `machine_shape: "hm"`), add `HF_TOKEN` (and optional `OPENROUTER_API_KEY` for `--caption`) to Colab Secrets, and click **Run All**.
3. Open Colab's **Terminal** tab (`Ctrl+Shift+P` → *Antigravity CLI*), run `cd /content/trainer && agy`, and ask:
   > Train a MOSS-Image character LoKr from `/content/drive/MyDrive/<your_folder>/my_char.zip` as `my_char_v1` with trigger `ohwx`.

Or run the deterministic CLI directly without an agent (G4 96 GB Blackwell preset; use `--caption-model` to pick any OpenRouter vision model, default `google/gemini-2.5-flash`):
```bash
python3 scripts/prep_dataset.py \
  --input /content/drive/MyDrive/<your_folder>/my_char.zip \
  --caption \
  --drive-cache-dir /content/drive/MyDrive/<your_folder>/my_char_prepped

python3 scripts/run_job.py \
  --run-name my_char_v1 \
  --trigger ohwx \
  --profile g4_96g \
  --drive-out-dir /content/drive/MyDrive/<your_folder>/lora_outputs
```

## Local Terminal Quickstart (`google-colab-cli`)

Prefer driving Colab GPUs headlessly from your local terminal or local coding agent (macOS / Linux / WSL) without opening the browser notebook? Install the official [`google-colab-cli`](https://github.com/googlecolab/google-colab-cli) once and use the guided local orchestrator (`scripts/colab_cli.py`):

```bash
# One-time local install & OAuth
uv tool install google-colab-cli
colab auth

# Copy .env.example -> .env locally (set HF_TOKEN and optional OPENROUTER_API_KEY)
cp .env.example .env

# 1. Provision G4 High-RAM VM, mount Drive, bootstrap harness, and upload /content/work/.env (chmod 600)
python3 scripts/colab_cli.py up -s moss-g4 --gpu G4 --profile g4_96g --env-file .env

# 2. Optional: push a local .zip into Google Drive first (skip if already uploaded to Drive)
python3 scripts/colab_cli.py upload-dataset -s moss-g4 \
  --local-zip ./my_char.zip \
  --drive-dest /content/drive/MyDrive/datasets/my_char.zip

# 3. Prep dataset on Colab NVMe & mirror captions/masks to Drive cache
python3 scripts/colab_cli.py prep -s moss-g4 \
  --input /content/drive/MyDrive/datasets/my_char.zip \
  --caption \
  --drive-cache-dir /content/drive/MyDrive/datasets/my_char_prepped

# 4. Mandatory QA Gate: inspect 3 sample .txt captions & local mask_preview.jpg before training
python3 scripts/colab_cli.py qa -s moss-g4 --local-qa-dir ./qa_review

# 5. Dry-run config invariants, then launch supervised training with crash-safe Drive sync
python3 scripts/colab_cli.py train -s moss-g4 --run-name my_char_v1 --trigger ohwx --profile g4_96g --drive-out-dir /content/drive/MyDrive/datasets/lora_outputs --dry-run
python3 scripts/colab_cli.py train -s moss-g4 --run-name my_char_v1 --trigger ohwx --profile g4_96g --drive-out-dir /content/drive/MyDrive/datasets/lora_outputs

# 6. Inspect mid-run sample grids locally & terminate VM immediately when done to save CCUs
python3 scripts/colab_cli.py pull-samples -s moss-g4 --run-name my_char_v1 --local-dir ./qa_review
python3 scripts/colab_cli.py stop -s moss-g4
```

Pass `--print-only` before any subcommand to inspect the exact `colab` commands without executing them.

### Scarce GPU Wait Queue (`scripts/colab_cli.py queue`)

When G4 or A100 capacity is busy, use `queue` to retry politely over hours with jittered backoff, orphan-session cleanup (protecting against `ReadTimeout` CCU leaks), optional ntfy/Discord/Slack alerts (`COLAB_NOTIFY_WEBHOOK_URL` in `.env`), and either **strict** (`--fallback-strategy strict`) or **tiered fallback** (`--gpu-order G4,A100,L4`) GPU selection:

```bash
# Auto-train overnight once a GPU lands (restores your QA-verified Drive prep cache, trains, and guarantees `colab stop`)
python3 scripts/colab_cli.py queue -s moss-night \
  --mode train-and-stop \
  --gpu-order G4,A100,L4 --fallback-strategy windowed --tier-wait-min 60 \
  --poll-sec 300 --max-poll-sec 900 --max-wait-hours 6 \
  --env-file .env --log-file ./queue.log \
  --run-name my_char_v1 --trigger ohwx --profile auto \
  --input /content/drive/MyDrive/datasets/my_char.zip \
  --restore-cache-dir /content/drive/MyDrive/datasets/my_char_prepped \
  --drive-out-dir /content/drive/MyDrive/datasets/lora_outputs

# Or provision + notify only (strict G4 wait, alerts you when ready for interactive prep/QA)
python3 scripts/colab_cli.py queue -s moss-g4 \
  --mode provision-only --gpu-order G4 --fallback-strategy strict --max-wait-hours 6 --env-file .env
```

> **Storage note:** Do **not** download base MOSS-Image or Qwen3.5 weights (~20–29 GB) to Google Drive, and never train directly off `/content/drive/` FUSE. Colab pulls weights directly from Hugging Face onto local NVMe (`HF_XET_HIGH_PERFORMANCE=1`). Keep Drive for dataset `.zip`s, prepped caption/mask caches, and finished LoKr checkpoints.

## Hardware Profiles (`scripts/run_job.py`)

| GPU Tier | DiT | Text Encoder (Qwen3.5-9B) | `batch_size` / `grad_ckpt` | Optimizer | Sampling | Buckets |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **G4 96 GB (RTX PRO 6000 Blackwell)** | `bf16` | `bf16` | `4` (`2–4`) / `false` | `adamw` | `250` steps · `2` prompts | `[768, 1024]` |
| **A100 80 GB** | `bf16` | `bf16` | `1` / `true` | `adamw8bit` | `200` steps · `4` prompts | `[768, 1024]` |
| **A100 40 GB** | `bf16` | `convrot8` | `1` / `true` | `adamw8bit` | `200` steps · `4` prompts | `[768, 1024]` |
| **L4 24 GB** | `convrot8` | `convrot8` | `1` / `true` (`low_vram`, cached TE) | `adamw8bit` | `200` steps · `2` prompts | `[512, 768]` |
| **T4 16 GB** | Rejected | Rejected | — | — | — | Unsupported (SM 7.5 lacks native `bf16`) |

`convrot8` downloads MOSS-Image's pre-quantized `Comfy-Org/MOSS-Image` checkpoints directly rather than quantizing `bf16` on the fly. On **G4 (sm_120)**, disabling `quantize`, `low_vram`, and `gradient_checkpointing` while raising `batch_size` to `2–4` and keeping `sample_every: 250` with 1–2 prompts saturates the ~960 TFLOPS BF16 tensor cores and avoids `sm_120` kernel fallbacks.

## Interactive Web Studio

Start the browser-based MOSS-Image LoKr Configurator, Dataset/Mask QA Inspector, and Safetensors Validator:
```bash
npm install
npm run dev
```

## ComfyUI Evaluation Protocol (v0.42.0+)

- **Checkpoint:** `MOSS-Image-SFT` **bf16 fused** checkpoint (`Comfy-Org/MOSS-Image` layout). LoKr keeps `proj.qkv` fused on save and does not map onto split-QKV diffusers checkpoints.
- **Evaluate without Turbo first:** `res_multistep` + `simple`, 30–35 steps, CFG `3.0–4.0`, Shift `5.0`, Skip-Layer Guidance on layer `22`, LoKr weight `0.85–1.0`.
- **Optional speed stack (after picking best step):** stack an SFT-matched 8-step DMD Turbo LoRA (`lodestones/MOSS-Image-SFT-8-steps-dmd` or `lodestones/Kromoss`) at 8–12 steps, CFG `1.5–2.0`.

## Local Tests

```bash
python3 -m unittest discover -s tests -v
```

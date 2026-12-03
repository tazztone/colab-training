# colab-training

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tazztone/colab-training/blob/main/colab_launch.ipynb)

Dead-simple, crash-safe MOSS-Image character LoKr training harness for Google Colab (AI Pro) using `ostris/ai-toolkit` and native Antigravity CLI (`agy`).

## 3-Step Quickstart

1. Upload your character image archive (20–45 images, `.zip`) to `/content/drive/MyDrive/datasets/my_char.zip`.
2. Open [`colab_launch.ipynb`](colab_launch.ipynb) via the **Open in Colab** badge, select an **A100** or **L4** runtime, add `HF_TOKEN` (and optional `GEMINI_API_KEY`) to Colab Secrets, and click **Run All**.
3. Open Colab's **Terminal** tab (`Ctrl+Shift+P` → *Antigravity CLI*), run `cd /content/trainer && agy`, and ask:
   > Train a MOSS-Image character LoKr from `/content/drive/MyDrive/datasets/my_char.zip` as `my_char_v1` with trigger `ohwx`.

Or run the deterministic CLI directly without an agent:
```bash
python3 scripts/prep_dataset.py \
  --input /content/drive/MyDrive/datasets/my_char.zip \
  --caption \
  --drive-cache-dir /content/drive/MyDrive/datasets/my_char_prepped

python3 scripts/run_job.py \
  --run-name my_char_v1 \
  --trigger ohwx \
  --drive-out-dir /content/drive/MyDrive/lora_outputs
```

## Hardware Profiles (`scripts/run_job.py`)

| GPU Tier | DiT | Text Encoder (Qwen3.5-9B) | `low_vram` | `cache_text_embeddings` | Buckets |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **A100 80 GB** | `bf16` | `bf16` | `false` | `false` | `[768, 1024]` |
| **A100 40 GB** | `bf16` | `convrot8` | `false` | `false` | `[768, 1024]` |
| **L4 24 GB** | `convrot8` | `convrot8` | `true` | `true` (`dropout: 0.0`) | `[512, 768]` |
| **T4 16 GB** | Rejected | Rejected | — | — | Unsupported (SM 7.5 lacks native `bf16`) |

`convrot8` downloads MOSS-Image's pre-quantized `Comfy-Org/MOSS-Image` checkpoints directly rather than quantizing `bf16` on the fly.

## ComfyUI Evaluation Protocol (v0.42.0+)

- **Checkpoint:** `MOSS-Image-SFT` **bf16 fused** checkpoint (`Comfy-Org/MOSS-Image` layout). LoKr keeps `proj.qkv` fused on save and does not map onto split-QKV diffusers checkpoints.
- **Evaluate without Turbo first:** `res_multistep` + `simple`, 30–35 steps, CFG `3.0–4.0`, Shift `5.0`, Skip-Layer Guidance on layer `22`, LoKr weight `0.85–1.0`.
- **Optional speed stack (after picking best step):** stack an SFT-matched 8-step DMD Turbo LoRA (`lodestones/MOSS-Image-SFT-8-steps-dmd` or `lodestones/Kromoss`) at 8–12 steps, CFG `1.5–2.0`.

## Local Tests

```bash
python3 -m unittest discover -s tests -v
```

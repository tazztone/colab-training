---
name: train-lora
description: End-to-end SOP for preparing a character dataset, verifying captions/masks, running MOSS-Image LoKr training on Google Colab via ostris/ai-toolkit, and syncing checkpoints to Google Drive.
---

# Train MOSS-Image Character LoKr (Colab SOP)

## 1. Preflight
1. **Browser Colab mode:** Verify GPU (`nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv,noheader,nounits`) is `SM >= 8.0` (G4 Blackwell, A100, or L4) and `/content/work/.env` exists.
2. **Local terminal mode (`google-colab-cli`):** Run `python3 scripts/colab_cli.py up -s <session> --gpu <G4|A100|L4> --env-file .env` to provision High-RAM GPU, mount Drive, bootstrap `/content/trainer` + pinned `ai-toolkit`, and upload `/content/work/.env` (`chmod 600`). If the dataset `.zip` is local rather than in Drive, push it to Drive first with `python3 scripts/colab_cli.py upload-dataset -s <session> --local-zip <local.zip> --drive-dest /content/drive/MyDrive/datasets/<dataset.zip>`.
3. Confirm source dataset path on Google Drive (`.zip` or folder) and desired `run_name` and `trigger_word` (default `ohwx`). Use `colab_cli.py qa` for the mandatory QA pause, `colab_cli.py pull-samples` for mid-run review, `colab_cli.py stop` immediately after final Drive sync, or `colab_cli.py queue` (strict or `G4,A100,L4` fallback) when GPU capacity is scarce.

## 2. Dataset Prep
Run `scripts/prep_dataset.py`:
```bash
python3 scripts/prep_dataset.py \
  --input /content/drive/MyDrive/datasets/<dataset.zip> \
  --output-dir /content/work/dataset \
  --caption \
  --drive-cache-dir /content/drive/MyDrive/datasets/<run_name>_prepped
```
- Add `--mask` only when backgrounds are repetitive or cluttered.
- Check JSON summary for `skipped_small` and `flagged_masks`.

## 3. QA Gate (Required Before Training)
1. Read 3 generated `.txt` files in `/content/work/dataset/` to verify `[trigger]` prefix and accurate variable-trait descriptions.
2. If `--mask` was used, inspect `/content/work/mask_preview.jpg`. If any tile has a red border (`<15%` or `>85%` coverage) or masks the wrong subject, fix/remove that mask or drop `--use-masks` before training.

## 4. Dry-Run & Launch Training
1. Render and verify `config.yaml`:
   ```bash
   python3 scripts/run_job.py \
     --run-name <run_name> \
     --trigger <trigger_word> \
     --profile a100_40g \
     --dataset-dir /content/work/dataset \
     --drive-out-dir /content/drive/MyDrive/lora_outputs \
     --dry-run
   ```
   (Use `--profile auto` on A100 80 GB / L4, and add `--use-masks` if masks passed QA.)
2. Launch live training (remove `--dry-run`). Prefer running in an active notebook cell or logged terminal command so Colab's idle monitor sees activity.

## 5. Monitor & Evaluate
1. Watch `/content/work/output/<run_name>/train.log` and inspect sample grids in `/content/work/output/<run_name>/samples/` every 200 steps.
2. Stop early if likeness peaks and later steps introduce facial distortion ("funhouse mirror").
3. Confirm final `.safetensors`, `config.yaml`, `train.log`, and `samples/` landed in `/content/drive/MyDrive/lora_outputs/<run_name>/`.
4. Report top 2–3 candidate checkpoint steps and remind user to evaluate on **MOSS-Image-SFT (bf16, fused ComfyUI checkpoint)** without Turbo LoRA first (`res_multistep` + `simple`, 30–35 steps, CFG 3.0–4.0, Shift 5.0, SLG layer 22).

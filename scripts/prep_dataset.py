#!/usr/bin/env python3
"""Dataset ingestion, EXIF sanitization, OpenRouter VLM captioning, and BiRefNet mask QA."""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import re
import shutil
import sys
import tempfile
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from PIL import Image, ImageDraw, ImageFilter, ImageOps

SCRIPTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPTS_DIR.parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from run_job import IMAGE_EXTENSIONS, load_env_file  # noqa: E402
from sync_to_drive import atomic_copy  # noqa: E402

CAPTION_SYSTEM_PROMPT = (
    "You are captioning training images for a character LoRA. "
    "Write ONE concise natural-language paragraph starting with `[trigger]`. "
    "Describe variable attributes only: pose, facial expression, gaze, clothing, "
    "hairstyle if styled differently, camera framing/angle, lighting, and background/setting. "
    "Do NOT invent unseen details. Do NOT describe permanent facial bone structure, "
    "ethnicity, or eye color so invariant identity binds cleanly to `[trigger]`. "
    "Return plain text only (no markdown, no bullet points, no quotes)."
)


@dataclass
class MaskReport:
    image_path: Path
    mask_path: Path
    fg_ratio: float
    flagged: bool


def _is_ignored_member(rel_parts: tuple[str, ...]) -> bool:
    for part in rel_parts:
        if not part or part == "__MACOSX" or part.startswith(".") or part.startswith("._"):
            return True
    return False


def _extract_zip_safely(zip_path: Path, extract_dir: Path) -> Path:
    with zipfile.ZipFile(zip_path, "r") as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            rel = Path(info.filename)
            if rel.is_absolute() or ".." in rel.parts:
                raise ValueError(f"Unsafe zip member path: {info.filename}")
            if _is_ignored_member(rel.parts):
                continue
            target = extract_dir / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info, "r") as src, target.open("wb") as dst:
                shutil.copyfileobj(src, dst)

    # Flatten single top-level nested directory if present
    entries = [p for p in extract_dir.iterdir() if not p.name.startswith(".")]
    if len(entries) == 1 and entries[0].is_dir():
        return entries[0]
    return extract_dir


def _collect_source_images(src_root: Path) -> list[Path]:
    images: list[Path] = []
    for p in sorted(src_root.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(src_root)
        if _is_ignored_member(rel.parts):
            continue
        if p.suffix.lower() in IMAGE_EXTENSIONS:
            images.append(p)
    return images


def sanitize_dataset(
    input_path: Path,
    output_dir: Path,
    *,
    min_short_side: int = 512,
    allow_small: bool = False,
) -> dict[str, object]:
    """Ingest zip/folder, fix EXIF rotation, deduplicate stems, and filter tiny images."""
    output_dir.mkdir(parents=True, exist_ok=True)
    temp_ctx: tempfile.TemporaryDirectory[str] | None = None
    try:
        if input_path.is_file() and input_path.suffix.lower() == ".zip":
            temp_ctx = tempfile.TemporaryDirectory()
            src_root = _extract_zip_safely(input_path, Path(temp_ctx.name))
        elif input_path.is_dir():
            src_root = input_path
        else:
            raise FileNotFoundError(f"Input must be a .zip file or directory: {input_path}")

        src_images = _collect_source_images(src_root)
        used_stems: set[str] = set()
        kept: list[Path] = []
        skipped_small: list[str] = []

        for img_path in src_images:
            with Image.open(img_path) as raw:
                img = ImageOps.exif_transpose(raw).convert("RGB")
                w, h = img.size

            if min(w, h) < min_short_side and not allow_small:
                skipped_small.append(f"{img_path.name} ({w}x{h})")
                continue

            base_stem = img_path.stem
            stem = base_stem
            idx = 1
            while stem in used_stems:
                stem = f"{base_stem}_{idx}"
                idx += 1
            used_stems.add(stem)

            ext = ".jpg" if img_path.suffix.lower() in {".jpg", ".jpeg"} else ".png"
            dst_img = output_dir / f"{stem}{ext}"
            if ext == ".jpg":
                img.save(dst_img, format="JPEG", quality=95)
            else:
                img.save(dst_img, format="PNG")
            kept.append(dst_img)

            sidecar = img_path.with_suffix(".txt")
            if sidecar.is_file():
                text = sidecar.read_text(encoding="utf-8").strip()
                if text:
                    (output_dir / f"{stem}.txt").write_text(text + "\n", encoding="utf-8")

        return {
            "kept": kept,
            "skipped_small": skipped_small,
        }
    finally:
        if temp_ctx is not None:
            temp_ctx.cleanup()


def _normalize_caption(raw: str) -> str:
    text = raw.strip()
    text = re.sub(r"^```[a-zA-Z]*\s*|\s*```$", "", text).strip()
    text = " ".join(text.splitlines()).strip().strip('"').strip("'")
    if "[trigger]" not in text:
        text = f"[trigger], {text}" if text else "[trigger]"
    return text


def make_openrouter_captioner(
    api_key: str,
    model: str = "z-ai/glm-5.3-flash",
    endpoint: str = "https://openrouter.ai/api/v1/chat/completions",
    timeout_sec: float = 60.0,
) -> Callable[[Path], str]:
    """Create a stdlib-only OpenRouter vision captioner callable."""

    def _caption(img_path: Path) -> str:
        with Image.open(img_path) as raw:
            im = raw.convert("RGB")
            im.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
            buf = io.BytesIO()
            im.save(buf, format="JPEG", quality=85)
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        data_uri = f"data:image/jpeg;base64,{b64}"

        payload = {
            "model": model,
            "temperature": 0.2,
            "messages": [
                {"role": "system", "content": CAPTION_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Caption this training image."},
                        {"type": "image_url", "image_url": {"url": data_uri}},
                    ],
                },
            ],
        }
        req = urllib.request.Request(
            endpoint,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
                "HTTP-Referer": "https://github.com/tazztone/colab-training",
                "X-Title": "colab-training",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            data = json.loads(resp.read().decode("utf-8"))

        content = data["choices"][0]["message"]["content"]
        if isinstance(content, list):
            parts = [
                p.get("text", "")
                for p in content
                if isinstance(p, dict) and p.get("type") == "text"
            ]
            return " ".join(parts)
        return str(content or "")

    return _caption


def caption_dataset(
    dataset_dir: Path,
    caption_fn: Callable[[Path], str],
    *,
    overwrite: bool = False,
) -> list[Path]:
    """Generate .txt sidecars for images missing captions."""
    written: list[Path] = []
    images = [
        p
        for p in sorted(dataset_dir.iterdir())
        if p.is_file() and not p.name.startswith(".") and p.suffix.lower() in IMAGE_EXTENSIONS
    ]
    for img_path in images:
        txt_path = img_path.with_suffix(".txt")
        if not overwrite and txt_path.is_file() and txt_path.read_text(encoding="utf-8").strip():
            continue
        raw = caption_fn(img_path)
        caption = _normalize_caption(raw)
        txt_path.write_text(caption + "\n", encoding="utf-8")
        written.append(txt_path)
    return written


def make_birefnet_masker(model_id: str = "ZhengPeng7/BiRefNet") -> Callable[[Image.Image], Image.Image]:
    """Create a BiRefNet grayscale masker callable (lazy torch/transformers import)."""
    import torch
    from torchvision import transforms
    from transformers import AutoModelForImageSegmentation

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    model = AutoModelForImageSegmentation.from_pretrained(model_id, trust_remote_code=True)
    model.to(device=device, dtype=dtype).eval()

    preproc = transforms.Compose(
        [
            transforms.Resize((1024, 1024)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )

    def _mask(img: Image.Image) -> Image.Image:
        rgb = img.convert("RGB")
        inp = preproc(rgb).unsqueeze(0).to(device=device, dtype=dtype)
        with torch.no_grad():
            preds = model(inp)[-1].sigmoid().float().cpu()
        arr = (preds[0].squeeze().clamp(0, 1).numpy() * 255).astype("uint8")
        return Image.fromarray(arr, mode="L").resize(rgb.size, Image.Resampling.BILINEAR)

    return _mask


def compute_mask_coverage(mask: Image.Image) -> float:
    gray = mask.convert("L")
    raw = gray.tobytes()
    total = len(raw)
    if total == 0:
        return 0.0
    fg = sum(1 for px in raw if px >= 128)
    return fg / total


def render_mask_contact_sheet(
    reports: list[MaskReport],
    out_path: Path,
    *,
    cols: int = 4,
    tile_size: int = 256,
) -> Path:
    """Render a visual QA contact sheet overlaying masks onto source images."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if not reports:
        sheet = Image.new("RGB", (tile_size, tile_size), (32, 32, 32))
        sheet.save(out_path, format="JPEG", quality=90)
        return out_path

    rows = (len(reports) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * tile_size, rows * tile_size), (24, 24, 24))

    for idx, rep in enumerate(reports):
        r, c = divmod(idx, cols)
        with Image.open(rep.image_path) as src_im, Image.open(rep.mask_path) as m_im:
            base = ImageOps.fit(src_im.convert("RGB"), (tile_size, tile_size))
            mask_l = ImageOps.fit(m_im.convert("L"), (tile_size, tile_size))

        # Tint background (inverted mask) with translucent red
        inv_mask = ImageOps.invert(mask_l)
        red_bg = Image.new("RGB", (tile_size, tile_size), (200, 30, 30))
        overlay = Image.blend(base, red_bg, alpha=0.45)
        tile = Image.composite(overlay, base, inv_mask)

        draw = ImageDraw.Draw(tile)
        border_color = (255, 60, 60) if rep.flagged else (60, 210, 90)
        draw.rectangle([0, 0, tile_size - 1, tile_size - 1], outline=border_color, width=4)
        label = f"{rep.image_path.stem[:18]} ({rep.fg_ratio * 100:.0f}%)"
        if rep.flagged:
            label += " !"
        draw.rectangle([4, tile_size - 24, tile_size - 4, tile_size - 4], fill=(0, 0, 0))
        draw.text((8, tile_size - 20), label, fill=(255, 255, 255))
        sheet.paste(tile, (c * tile_size, r * tile_size))

    sheet.save(out_path, format="JPEG", quality=90)
    return out_path


def generate_masks(
    dataset_dir: Path,
    mask_dir: Path,
    mask_fn: Callable[[Image.Image], Image.Image],
    *,
    feather_radius: float = 5.0,
    min_coverage: float = 0.15,
    max_coverage: float = 0.85,
    preview_path: Path | None = None,
) -> list[MaskReport]:
    """Generate feathered grayscale masks, flag bad coverage, and render contact sheet."""
    mask_dir.mkdir(parents=True, exist_ok=True)
    reports: list[MaskReport] = []
    images = [
        p
        for p in sorted(dataset_dir.iterdir())
        if p.is_file() and not p.name.startswith(".") and p.suffix.lower() in IMAGE_EXTENSIONS
    ]
    for img_path in images:
        with Image.open(img_path) as img:
            raw_mask = mask_fn(img).convert("L")
        if feather_radius > 0:
            raw_mask = raw_mask.filter(ImageFilter.GaussianBlur(radius=feather_radius))
        out_mask = mask_dir / f"{img_path.stem}.png"
        raw_mask.save(out_mask, format="PNG")
        fg_ratio = compute_mask_coverage(raw_mask)
        flagged = fg_ratio < min_coverage or fg_ratio > max_coverage
        reports.append(
            MaskReport(
                image_path=img_path,
                mask_path=out_mask,
                fg_ratio=fg_ratio,
                flagged=flagged,
            )
        )

    if preview_path is not None:
        render_mask_contact_sheet(reports, preview_path)
    return reports


def mirror_prep_to_drive(
    dataset_dir: Path,
    drive_cache_dir: Path,
    *,
    mask_dir: Path | None = None,
    preview_path: Path | None = None,
) -> list[Path]:
    """Mirror generated captions, masks, and mask contact sheet to Drive cache."""
    copied: list[Path] = []
    for txt in sorted(dataset_dir.glob("*.txt")):
        dst = drive_cache_dir / "captions" / txt.name
        atomic_copy(txt, dst)
        copied.append(dst)
    if mask_dir and mask_dir.is_dir():
        for m in sorted(mask_dir.glob("*.png")):
            dst = drive_cache_dir / "masks" / m.name
            atomic_copy(m, dst)
            copied.append(dst)
    if preview_path and preview_path.is_file():
        dst = drive_cache_dir / preview_path.name
        atomic_copy(preview_path, dst)
        copied.append(dst)
    return copied


def restore_prep_from_drive(
    dataset_dir: Path,
    drive_cache_dir: Path,
    *,
    mask_dir: Path | None = None,
    restore_masks: bool = False,
) -> dict[str, int]:
    """Restore QA-verified captions and optional masks from Drive prep cache onto local NVMe."""
    if not drive_cache_dir.is_dir():
        raise FileNotFoundError(f"Drive prep cache directory not found: {drive_cache_dir}")

    kept_stems = {
        p.stem
        for p in dataset_dir.iterdir()
        if p.is_file() and not p.name.startswith(".") and p.suffix.lower() in IMAGE_EXTENSIONS
    }

    restored_captions = 0
    captions_src = drive_cache_dir / "captions"
    if captions_src.is_dir():
        for txt in sorted(captions_src.glob("*.txt")):
            if txt.stem in kept_stems:
                shutil.copy2(txt, dataset_dir / txt.name)
                restored_captions += 1

    restored_masks = 0
    if restore_masks and mask_dir is not None:
        masks_src = drive_cache_dir / "masks"
        if not masks_src.is_dir():
            raise FileNotFoundError(f"Drive prep cache masks directory not found: {masks_src}")
        mask_dir.mkdir(parents=True, exist_ok=True)
        for m in sorted(masks_src.glob("*.png")):
            if m.stem in kept_stems:
                shutil.copy2(m, mask_dir / m.name)
                restored_masks += 1

    return {
        "restored_captions": restored_captions,
        "restored_masks": restored_masks,
    }


def verify_dataset_captions(dataset_dir: Path) -> list[str]:
    """Return image filenames missing a .txt sidecar or missing the [trigger] token."""
    problems: list[str] = []
    images = [
        p
        for p in sorted(dataset_dir.iterdir())
        if p.is_file() and not p.name.startswith(".") and p.suffix.lower() in IMAGE_EXTENSIONS
    ]
    for img_path in images:
        txt_path = img_path.with_suffix(".txt")
        if not txt_path.is_file():
            problems.append(f"{img_path.name} (missing .txt)")
            continue
        text = txt_path.read_text(encoding="utf-8").strip()
        if not text or "[trigger]" not in text:
            problems.append(f"{img_path.name} (missing [trigger])")
    return problems


def _resolve_api_key(env_file: Path | None) -> str | None:
    if os.environ.get("OPENROUTER_API_KEY"):
        return os.environ["OPENROUTER_API_KEY"]
    candidates = [env_file] if env_file else [Path("/content/work/.env"), REPO_ROOT / ".env"]
    for cand in candidates:
        if cand and cand.is_file():
            val = load_env_file(cand).get("OPENROUTER_API_KEY")
            if val:
                return val
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare, caption, and mask character dataset")
    parser.add_argument("--input", type=Path, required=True, help="Source .zip or image folder")
    parser.add_argument("--output-dir", type=Path, default=Path("/content/work/dataset"))
    parser.add_argument("--mask-dir", type=Path, default=Path("/content/work/masks"))
    parser.add_argument("--preview-path", type=Path, default=Path("/content/work/mask_preview.jpg"))
    parser.add_argument("--min-short-side", type=int, default=512)
    parser.add_argument("--allow-small", action="store_true")
    parser.add_argument("--caption", action="store_true")
    parser.add_argument("--overwrite-captions", action="store_true")
    parser.add_argument("--caption-model", default="google/gemini-2.5-flash")
    parser.add_argument("--mask", action="store_true")
    parser.add_argument("--birefnet-model", default="ZhengPeng7/BiRefNet")
    parser.add_argument("--drive-cache-dir", type=Path, default=None)
    parser.add_argument("--restore-cache-dir", type=Path, default=None)
    parser.add_argument("--restore-masks", action="store_true")
    parser.add_argument("--require-captions", action="store_true")
    parser.add_argument("--env-file", type=Path, default=None)
    args = parser.parse_args()

    res = sanitize_dataset(
        args.input,
        args.output_dir,
        min_short_side=args.min_short_side,
        allow_small=args.allow_small,
    )
    kept: list[Path] = res["kept"]  # type: ignore[assignment]
    skipped_small: list[str] = res["skipped_small"]  # type: ignore[assignment]

    restored = {"restored_captions": 0, "restored_masks": 0}
    if args.restore_cache_dir is not None:
        restored = restore_prep_from_drive(
            args.output_dir,
            args.restore_cache_dir,
            mask_dir=args.mask_dir,
            restore_masks=args.restore_masks,
        )

    captioned: list[Path] = []
    if args.caption:
        api_key = _resolve_api_key(args.env_file)
        if not api_key:
            raise RuntimeError(
                "OPENROUTER_API_KEY not found in environment or .env file. "
                "Add OPENROUTER_API_KEY to Colab Secrets and re-run Cell 1."
            )
        caption_fn = make_openrouter_captioner(api_key, model=args.caption_model)
        captioned = caption_dataset(
            args.output_dir, caption_fn, overwrite=args.overwrite_captions
        )

    mask_reports: list[MaskReport] = []
    if args.mask:
        mask_fn = make_birefnet_masker(model_id=args.birefnet_model)
        mask_reports = generate_masks(
            args.output_dir,
            args.mask_dir,
            mask_fn,
            preview_path=args.preview_path,
        )

    if args.require_captions:
        caption_issues = verify_dataset_captions(args.output_dir)
        if caption_issues:
            preview = ", ".join(caption_issues[:8])
            raise RuntimeError(
                f"Dataset failed QA caption check ({len(caption_issues)} issue(s)): {preview}"
            )

    if args.drive_cache_dir is not None:
        mirror_prep_to_drive(
            args.output_dir,
            args.drive_cache_dir,
            mask_dir=args.mask_dir if args.mask else None,
            preview_path=args.preview_path if args.mask else None,
        )

    summary = {
        "kept_images": len(kept),
        "skipped_small": skipped_small,
        "restored_captions": restored["restored_captions"],
        "restored_masks": restored["restored_masks"],
        "captioned": len(captioned),
        "masks_generated": len(mask_reports),
        "flagged_masks": [
            {"image": r.image_path.name, "fg_ratio": round(r.fg_ratio, 3)}
            for r in mask_reports
            if r.flagged
        ],
        "mask_preview": str(args.preview_path) if args.mask else None,
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

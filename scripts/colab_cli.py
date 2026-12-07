#!/usr/bin/env python3
"""Local guided orchestrator wrapping google-colab-cli for MOSS-Image LoKr training."""

from __future__ import annotations

import argparse
import json
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Callable, Sequence

DEFAULT_REPO_URL = "https://github.com/tazztone/colab-training.git"
DEFAULT_AI_TOOLKIT_URL = "https://github.com/ostris/ai-toolkit.git"
DEFAULT_AI_TOOLKIT_SHA = "e811eda3e4ab1684542eafc63ad3648d8dc532d9"
DEFAULT_SESSION = "moss-lokr"

PROFILE_TO_COLAB_GPU: dict[str, str] = {
    "g4_96g": "G4",
    "a100_80g": "A100",
    "a100_40g": "A100",
    "l4_24g": "L4",
}

SUPPORTED_COLAB_GPUS: tuple[str, ...] = ("G4", "A100", "L4")


def resolve_colab_gpu(gpu: str | None = None, profile: str | None = None) -> str:
    """Resolve and validate the Colab --gpu accelerator name; reject T4 / unsupported tiers."""
    if gpu:
        normalized = gpu.strip().upper()
    elif profile:
        key = profile.strip().lower()
        if key not in PROFILE_TO_COLAB_GPU:
            raise ValueError(
                f"Unsupported profile {profile!r}. Choose from: {', '.join(PROFILE_TO_COLAB_GPU)}."
            )
        normalized = PROFILE_TO_COLAB_GPU[key]
    else:
        normalized = "G4"

    if normalized == "T4":
        raise ValueError(
            "Unsupported GPU 'T4' (SM 7.5 lacks native bf16). "
            "MOSS-Image requires Ampere+ (G4, A100, or L4)."
        )
    if normalized not in SUPPORTED_COLAB_GPUS:
        raise ValueError(
            f"Unsupported GPU {normalized!r}. Supported MOSS-Image Colab GPUs: "
            f"{', '.join(SUPPORTED_COLAB_GPUS)}."
        )
    return normalized


def parse_env_file(env_path: Path) -> dict[str, str]:
    """Parse KEY=VALUE pairs from a local dotenv file."""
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


def collect_runtime_secrets(
    env_file: Path | None,
    *,
    environ: dict[str, str] | None = None,
    require_hf_token: bool = True,
) -> dict[str, str]:
    """Collect minimal runtime secrets for /content/work/.env without leaking unrelated vars."""
    source_env = environ if environ is not None else dict(os.environ)
    file_vals = parse_env_file(env_file) if env_file else {}

    hf_token = (source_env.get("HF_TOKEN") or file_vals.get("HF_TOKEN") or "").strip()
    openrouter_key = (
        source_env.get("OPENROUTER_API_KEY") or file_vals.get("OPENROUTER_API_KEY") or ""
    ).strip()

    if require_hf_token and not hf_token:
        raise RuntimeError(
            "Missing HF_TOKEN. Set HF_TOKEN in your local .env file or shell environment "
            "before running `colab_cli.py up`."
        )

    payload: dict[str, str] = {"HF_XET_HIGH_PERFORMANCE": "1"}
    if hf_token:
        payload["HF_TOKEN"] = hf_token
    if openrouter_key:
        payload["OPENROUTER_API_KEY"] = openrouter_key
    return payload


def format_env_payload(secrets: dict[str, str]) -> str:
    """Serialize runtime secrets to dotenv format."""
    ordered_keys = ["HF_TOKEN", "HF_XET_HIGH_PERFORMANCE", "OPENROUTER_API_KEY"]
    lines: list[str] = []
    for key in ordered_keys:
        if key in secrets and secrets[key]:
            lines.append(f"{key}={secrets[key]}")
    for key in sorted(secrets):
        if key not in ordered_keys and secrets[key]:
            lines.append(f"{key}={secrets[key]}")
    return "\n".join(lines) + "\n"


def _colab_cmd(colab_bin: str, subcommand: str, session: str | None, *extra: str) -> list[str]:
    cmd = [colab_bin, subcommand]
    if session:
        cmd.extend(["-s", session])
    cmd.extend(extra)
    return cmd


def _format_cmd_for_display(cmd: Sequence[str], stdin_preview: str | None = None) -> str:
    rendered = " ".join(shlex.quote(part) for part in cmd)
    if stdin_preview:
        return f"{rendered} <<'PY'\n{stdin_preview.rstrip()}\nPY"
    return rendered


class ColabRunner:
    """Executes or prints google-colab-cli subprocess invocations."""

    def __init__(
        self,
        *,
        colab_bin: str = "colab",
        print_only: bool = False,
        exec_fn: Callable[..., subprocess.CompletedProcess[str]] | None = None,
    ) -> None:
        self.colab_bin = colab_bin
        self.print_only = print_only
        self.exec_fn = exec_fn or subprocess.run

    def ensure_binary(self) -> None:
        if self.print_only:
            return
        if shutil.which(self.colab_bin) is None:
            raise RuntimeError(
                f"'{self.colab_bin}' not found on PATH. Install google-colab-cli first:\n"
                "  uv tool install google-colab-cli\n"
                "  colab auth"
            )

    def run(
        self,
        cmd: Sequence[str],
        *,
        stdin_text: str | None = None,
        capture_output: bool = False,
    ) -> subprocess.CompletedProcess[str]:
        if self.print_only:
            print(_format_cmd_for_display(cmd, stdin_text))
            return subprocess.CompletedProcess(list(cmd), 0, stdout="", stderr="")
        return self.exec_fn(
            list(cmd),
            input=stdin_text,
            text=True,
            check=True,
            capture_output=capture_output,
        )


def build_bootstrap_script(
    *,
    repo_url: str = DEFAULT_REPO_URL,
    ai_toolkit_url: str = DEFAULT_AI_TOOLKIT_URL,
    ai_toolkit_sha: str = DEFAULT_AI_TOOLKIT_SHA,
    use_latest_toolkit: bool = False,
) -> str:
    """Build remote Python snippet mirroring colab_launch.ipynb Cell 2 + /content/work setup."""
    cfg = json.dumps(
        {
            "repo_url": repo_url,
            "ai_toolkit_url": ai_toolkit_url,
            "ai_toolkit_sha": ai_toolkit_sha,
            "use_latest_toolkit": use_latest_toolkit,
        }
    )
    return f"""import json, os, shutil, subprocess
from pathlib import Path
import torch

cfg = json.loads({cfg!r})
work_dir = Path('/content/work')
work_dir.mkdir(parents=True, exist_ok=True)
os.chmod(work_dir, 0o700)

def run(cmd):
    print('+', ' '.join(cmd), flush=True)
    subprocess.run(cmd, check=True)

if not Path('/content/trainer/.git').exists():
    run(['git', 'clone', '--depth', '1', cfg['repo_url'], '/content/trainer'])
else:
    run(['git', '-C', '/content/trainer', 'pull', '--ff-only'])

if not Path('/content/ai-toolkit/.git').exists():
    if cfg['use_latest_toolkit']:
        run(['git', 'clone', '--depth', '1', cfg['ai_toolkit_url'], '/content/ai-toolkit'])
    else:
        run(['git', 'clone', cfg['ai_toolkit_url'], '/content/ai-toolkit'])
        run(['git', '-C', '/content/ai-toolkit', 'checkout', cfg['ai_toolkit_sha']])

if not shutil.which('uv'):
    run(['pip', 'install', '-q', 'uv'])

run(['uv', 'pip', 'install', '--system', '--quiet', '-r', '/content/ai-toolkit/requirements_base.txt'])

gpu_out = subprocess.check_output(
    ['nvidia-smi', '--query-gpu=name,memory.total,compute_cap', '--format=csv,noheader,nounits'],
    text=True,
).strip()
cap = torch.cuda.get_device_capability() if torch.cuda.is_available() else (0, 0)
print(f'GPU: {{gpu_out}} | torch.cuda: {{torch.version.cuda}} | capability: {{cap}}', flush=True)
if cap < (8, 0):
    raise RuntimeError(
        f'Unsupported GPU compute capability {{cap}}. Switch to G4, A100, or L4 (SM >= 8.0).'
    )
if cap >= (12, 0):
    print('Blackwell sm_120 detected: g4_96g profile uses unquantized BF16, batch_size=4, gradient_checkpointing=false, native SDPA + FP32 AdamW.', flush=True)
"""


def build_env_finalize_script() -> str:
    """Lock down /content/work/.env (0600) and authenticate Hugging Face without printing tokens."""
    return """import os, subprocess
from pathlib import Path

env_path = Path('/content/work/.env')
if not env_path.is_file():
    raise RuntimeError('Missing /content/work/.env on remote runtime.')
os.chmod(env_path, 0o600)

vals = {}
for raw in env_path.read_text(encoding='utf-8').splitlines():
    line = raw.strip()
    if not line or line.startswith('#') or '=' not in line:
        continue
    k, v = line.split('=', 1)
    vals[k.strip()] = v.strip()

os.environ['HF_XET_HIGH_PERFORMANCE'] = '1'
hf_token = vals.get('HF_TOKEN', '')
if hf_token:
    os.environ['HF_TOKEN'] = hf_token
    try:
        from huggingface_hub import login
        login(token=hf_token, add_to_git_credential=False)
    except Exception:
        subprocess.run(['hf', 'auth', 'login', '--token', hf_token], check=True)
    print('/content/work/.env locked (chmod 600) and Hugging Face authenticated.', flush=True)
else:
    print('/content/work/.env locked (chmod 600) (no HF_TOKEN provided).', flush=True)
"""


def build_remote_subprocess_script(argv: Sequence[str], *, cwd: str = "/content/trainer") -> str:
    """Build a safe remote Python snippet invoking a harness script with JSON-encoded argv."""
    payload = json.dumps({"argv": list(argv), "cwd": cwd})
    return f"""import json, subprocess, sys
spec = json.loads({payload!r})
res = subprocess.run(spec['argv'], cwd=spec['cwd'])
if res.returncode != 0:
    raise SystemExit(res.returncode)
"""


def build_drive_stage_move_script(staging_path: str, drive_dest: str) -> str:
    """Atomically copy an uploaded staging zip onto mounted Google Drive and clean staging."""
    payload = json.dumps({"src": staging_path, "dst": drive_dest})
    return f"""import json, sys
from pathlib import Path

sys.path.insert(0, '/content/trainer/scripts')
from sync_to_drive import atomic_copy

spec = json.loads({payload!r})
src = Path(spec['src'])
dst = Path(spec['dst'])
if not Path('/content/drive/MyDrive').exists():
    raise RuntimeError('Google Drive is not mounted at /content/drive/MyDrive. Run `colab drivemount` first.')
if not src.is_file():
    raise FileNotFoundError(f'Staged upload not found: {{src}}')
atomic_copy(src, dst)
src.unlink(missing_ok=True)
print(f'[drive] verified upload -> {{dst}} ({{dst.stat().st_size}} bytes)', flush=True)
"""


def build_qa_inspect_script(
    *,
    dataset_dir: str = "/content/work/dataset",
    preview_path: str = "/content/work/mask_preview.jpg",
    sample_count: int = 3,
) -> str:
    """Inspect caption files and mask preview status remotely for the mandatory QA gate."""
    payload = json.dumps(
        {
            "dataset_dir": dataset_dir,
            "preview_path": preview_path,
            "sample_count": sample_count,
        }
    )
    return f"""import json
from pathlib import Path

spec = json.loads({payload!r})
ds = Path(spec['dataset_dir'])
if not ds.is_dir():
    raise FileNotFoundError(f'Dataset directory not found: {{ds}}')

exts = {{'.jpg', '.jpeg', '.png', '.webp'}}
images = sorted(p for p in ds.iterdir() if p.is_file() and not p.name.startswith('.') and p.suffix.lower() in exts)
txts = sorted(p for p in ds.iterdir() if p.is_file() and not p.name.startswith('.') and p.suffix.lower() == '.txt')
missing_trigger = [p.name for p in txts if '[trigger]' not in p.read_text(encoding='utf-8')]

print(f'=== QA Summary: {{len(images)}} images | {{len(txts)}} captions | {{len(missing_trigger)}} missing [trigger] ===', flush=True)
if missing_trigger:
    print('WARNING missing [trigger]:', ', '.join(missing_trigger[:10]), flush=True)

for txt in txts[: spec['sample_count']]:
    print(f'--- {{txt.name}} ---', flush=True)
    print(txt.read_text(encoding='utf-8').strip(), flush=True)

preview = Path(spec['preview_path'])
print(f'MASK_PREVIEW_EXISTS={{1 if preview.is_file() else 0}}', flush=True)
"""


def build_pull_samples_script(
    *,
    run_name: str,
    output_dir: str = "/content/work/output",
    bundle_path: str = "/content/work/_samples_bundle.zip",
    tail_lines: int = 40,
) -> str:
    """Tail train.log and zip available mid-run sample grids for local review."""
    payload = json.dumps(
        {
            "run_name": run_name,
            "output_dir": output_dir,
            "bundle_path": bundle_path,
            "tail_lines": tail_lines,
        }
    )
    return f"""import json, zipfile
from pathlib import Path

spec = json.loads({payload!r})
run_dir = Path(spec['output_dir']) / spec['run_name']
log_path = run_dir / 'train.log'
if log_path.is_file():
    lines = log_path.read_text(encoding='utf-8', errors='replace').splitlines()
    print(f'=== train.log (last {{min(len(lines), spec["tail_lines"])}} lines) ===', flush=True)
    for ln in lines[-spec['tail_lines']:]:
        print(ln, flush=True)
else:
    print(f'No train.log yet at {{log_path}}', flush=True)

samples_dir = run_dir / 'samples'
sample_files = sorted(
    p for p in samples_dir.rglob('*')
    if p.is_file() and p.suffix.lower() in {{'.jpg', '.jpeg', '.png', '.webp'}}
) if samples_dir.is_dir() else []

bundle = Path(spec['bundle_path'])
if sample_files:
    with zipfile.ZipFile(bundle, 'w', compression=zipfile.ZIP_DEFLATED) as zf:
        for f in sample_files:
            zf.write(f, arcname=f.relative_to(samples_dir).as_posix())
    print(f'SAMPLES_BUNDLE_COUNT={{len(sample_files)}}', flush=True)
else:
    bundle.unlink(missing_ok=True)
    print('SAMPLES_BUNDLE_COUNT=0', flush=True)
"""


def cmd_up(args: argparse.Namespace, runner: ColabRunner) -> int:
    gpu = resolve_colab_gpu(gpu=args.gpu, profile=args.profile)
    runner.ensure_binary()

    new_flags = ["--gpu", gpu]
    if not args.no_high_mem:
        new_flags.append("--high-mem")
    runner.run(_colab_cmd(runner.colab_bin, "new", args.session, *new_flags))

    if not args.skip_drivemount:
        runner.run(_colab_cmd(runner.colab_bin, "drivemount", args.session))

    bootstrap = build_bootstrap_script(
        repo_url=args.repo_url,
        ai_toolkit_url=args.ai_toolkit_url,
        ai_toolkit_sha=args.ai_toolkit_sha,
        use_latest_toolkit=args.use_latest_toolkit,
    )
    runner.run(_colab_cmd(runner.colab_bin, "exec", args.session), stdin_text=bootstrap)

    secrets = collect_runtime_secrets(
        args.env_file,
        require_hf_token=not (args.print_only or args.allow_missing_hf_token),
    )

    if runner.print_only:
        runner.run(
            _colab_cmd(
                runner.colab_bin,
                "upload",
                args.session,
                str(args.env_file),
                "/content/work/.env",
            )
        )
    else:
        env_text = format_env_payload(secrets)
        fd, tmp_name = tempfile.mkstemp(prefix="moss_colab_env_", suffix=".env")
        tmp_path = Path(tmp_name)
        try:
            os.chmod(tmp_path, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(env_text)
            runner.run(
                _colab_cmd(
                    runner.colab_bin,
                    "upload",
                    args.session,
                    str(tmp_path),
                    "/content/work/.env",
                )
            )
        finally:
            tmp_path.unlink(missing_ok=True)

    runner.run(
        _colab_cmd(runner.colab_bin, "exec", args.session),
        stdin_text=build_env_finalize_script(),
    )
    return 0


def cmd_upload_dataset(args: argparse.Namespace, runner: ColabRunner) -> int:
    local_zip: Path = args.local_zip
    if not runner.print_only and not local_zip.is_file():
        raise FileNotFoundError(f"Local dataset archive not found: {local_zip}")

    drive_dest = args.drive_dest.rstrip("/")
    if not drive_dest.startswith("/content/drive/"):
        raise ValueError(
            f"--drive-dest must target mounted Google Drive (/content/drive/...), got {drive_dest!r}"
        )
    if not drive_dest.lower().endswith(".zip"):
        drive_dest = f"{drive_dest}/{local_zip.name}"

    staging_path = "/content/work/_staging_upload.zip"
    runner.ensure_binary()
    runner.run(
        _colab_cmd(
            runner.colab_bin,
            "upload",
            args.session,
            str(local_zip),
            staging_path,
        )
    )
    runner.run(
        _colab_cmd(runner.colab_bin, "exec", args.session),
        stdin_text=build_drive_stage_move_script(staging_path, drive_dest),
    )
    return 0


def build_prep_argv(args: argparse.Namespace) -> list[str]:
    argv = [
        "python3",
        "/content/trainer/scripts/prep_dataset.py",
        "--input",
        str(args.input),
        "--output-dir",
        str(args.output_dir),
        "--mask-dir",
        str(args.mask_dir),
        "--preview-path",
        str(args.preview_path),
        "--min-short-side",
        str(args.min_short_side),
    ]
    if args.allow_small:
        argv.append("--allow-small")
    if args.caption:
        argv.extend(["--caption", "--caption-model", str(args.caption_model)])
    if args.overwrite_captions:
        argv.append("--overwrite-captions")
    if args.mask:
        argv.extend(["--mask", "--birefnet-model", str(args.birefnet_model)])
    if args.drive_cache_dir:
        argv.extend(["--drive-cache-dir", str(args.drive_cache_dir)])
    return argv


def cmd_prep(args: argparse.Namespace, runner: ColabRunner) -> int:
    runner.ensure_binary()
    argv = build_prep_argv(args)
    runner.run(
        _colab_cmd(runner.colab_bin, "exec", args.session),
        stdin_text=build_remote_subprocess_script(argv),
    )
    return 0


def cmd_qa(args: argparse.Namespace, runner: ColabRunner) -> int:
    runner.ensure_binary()
    qa_script = build_qa_inspect_script(
        dataset_dir=args.dataset_dir,
        preview_path=args.preview_path,
        sample_count=args.sample_count,
    )
    res = runner.run(
        _colab_cmd(runner.colab_bin, "exec", args.session),
        stdin_text=qa_script,
        capture_output=not runner.print_only,
    )
    if not runner.print_only and res.stdout:
        print(res.stdout, end="")

    should_download = not args.skip_mask_preview and (
        runner.print_only or "MASK_PREVIEW_EXISTS=1" in (res.stdout or "")
    )
    if should_download:
        local_qa_dir: Path = args.local_qa_dir
        if not runner.print_only:
            local_qa_dir.mkdir(parents=True, exist_ok=True)
        local_preview = local_qa_dir / Path(args.preview_path).name
        runner.run(
            _colab_cmd(
                runner.colab_bin,
                "download",
                args.session,
                args.preview_path,
                str(local_preview),
            )
        )
        if not runner.print_only:
            print(f"[qa] Saved mask contact sheet -> {local_preview}")
    return 0


def build_train_argv(args: argparse.Namespace) -> list[str]:
    argv = [
        "python3",
        "/content/trainer/scripts/run_job.py",
        "--run-name",
        str(args.run_name),
        "--trigger",
        str(args.trigger),
        "--profile",
        str(args.profile),
        "--dataset-dir",
        str(args.dataset_dir),
        "--output-dir",
        str(args.output_dir),
    ]
    if args.drive_out_dir:
        argv.extend(["--drive-out-dir", str(args.drive_out_dir)])
    if args.use_masks:
        argv.append("--use-masks")
    if args.mask_dir:
        argv.extend(["--mask-dir", str(args.mask_dir)])
    if args.mask_min_value is not None:
        argv.extend(["--mask-min-value", str(args.mask_min_value)])
    if args.steps is not None:
        argv.extend(["--steps", str(args.steps)])
    if args.save_every is not None:
        argv.extend(["--save-every", str(args.save_every)])
    if args.sample_every is not None:
        argv.extend(["--sample-every", str(args.sample_every)])
    if args.max_sample_prompts is not None:
        argv.extend(["--max-sample-prompts", str(args.max_sample_prompts)])
    if args.batch_size is not None:
        argv.extend(["--batch-size", str(args.batch_size)])
    if args.no_gradient_checkpointing:
        argv.append("--no-gradient-checkpointing")
    if args.optimizer:
        argv.extend(["--optimizer", str(args.optimizer)])
    if args.lr is not None:
        argv.extend(["--lr", str(args.lr)])
    if args.dry_run:
        argv.append("--dry-run")
    return argv


def cmd_train(args: argparse.Namespace, runner: ColabRunner) -> int:
    if not args.dry_run and not args.drive_out_dir:
        raise ValueError(
            "Live training requires --drive-out-dir (e.g. /content/drive/MyDrive/lora_outputs) "
            "for crash-safe checkpoint syncing, or pass --dry-run to validate config only."
        )
    runner.ensure_binary()
    argv = build_train_argv(args)
    runner.run(
        _colab_cmd(runner.colab_bin, "exec", args.session),
        stdin_text=build_remote_subprocess_script(argv),
    )
    return 0


def cmd_pull_samples(args: argparse.Namespace, runner: ColabRunner) -> int:
    runner.ensure_binary()
    bundle_remote = "/content/work/_samples_bundle.zip"
    script = build_pull_samples_script(
        run_name=args.run_name,
        output_dir=args.output_dir,
        bundle_path=bundle_remote,
        tail_lines=args.tail_lines,
    )
    res = runner.run(
        _colab_cmd(runner.colab_bin, "exec", args.session),
        stdin_text=script,
        capture_output=not runner.print_only,
    )
    if not runner.print_only and res.stdout:
        print(res.stdout, end="")

    has_samples = runner.print_only or (
        "SAMPLES_BUNDLE_COUNT=" in (res.stdout or "")
        and "SAMPLES_BUNDLE_COUNT=0" not in (res.stdout or "")
    )
    if has_samples:
        local_dir: Path = args.local_dir
        if not runner.print_only:
            local_dir.mkdir(parents=True, exist_ok=True)
        local_zip = local_dir / f"{args.run_name}_samples.zip"
        runner.run(
            _colab_cmd(
                runner.colab_bin,
                "download",
                args.session,
                bundle_remote,
                str(local_zip),
            )
        )
        if not runner.print_only:
            print(f"[samples] Downloaded sample grids -> {local_zip}")
    return 0


def cmd_status(args: argparse.Namespace, runner: ColabRunner) -> int:
    runner.ensure_binary()
    runner.run([runner.colab_bin, "sessions"])
    if args.gpu_check and args.session:
        gpu_script = (
            "import subprocess\n"
            "print(subprocess.check_output(['nvidia-smi'], text=True))\n"
        )
        runner.run(_colab_cmd(runner.colab_bin, "exec", args.session), stdin_text=gpu_script)
    return 0


def cmd_stop(args: argparse.Namespace, runner: ColabRunner) -> int:
    runner.ensure_binary()
    runner.run(_colab_cmd(runner.colab_bin, "stop", args.session))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Guided local orchestrator for MOSS-Image LoKr training via google-colab-cli"
    )
    parser.add_argument(
        "--colab-bin",
        default="colab",
        help="Path or binary name for google-colab-cli (default: colab)",
    )
    parser.add_argument(
        "--print-only",
        action="store_true",
        help="Print the exact google-colab-cli commands without executing them",
    )

    sub = parser.add_subparsers(dest="command", required=True)

    # 1. up
    p_up = sub.add_parser("up", help="Provision Colab GPU runtime, mount Drive, bootstrap harness & .env")
    p_up.add_argument("-s", "--session", default=DEFAULT_SESSION)
    p_up.add_argument("--gpu", default=None, help="Colab GPU tier: G4, A100, or L4 (T4 rejected)")
    p_up.add_argument(
        "--profile",
        choices=list(PROFILE_TO_COLAB_GPU.keys()),
        default="g4_96g",
        help="Hardware profile used to select Colab --gpu when --gpu is omitted",
    )
    p_up.add_argument("--no-high-mem", action="store_true", help="Omit --high-mem machine shape flag")
    p_up.add_argument("--skip-drivemount", action="store_true")
    p_up.add_argument("--env-file", type=Path, default=Path(".env"))
    p_up.add_argument("--allow-missing-hf-token", action="store_true")
    p_up.add_argument("--repo-url", default=DEFAULT_REPO_URL)
    p_up.add_argument("--ai-toolkit-url", default=DEFAULT_AI_TOOLKIT_URL)
    p_up.add_argument("--ai-toolkit-sha", default=DEFAULT_AI_TOOLKIT_SHA)
    p_up.add_argument("--use-latest-toolkit", action="store_true")
    p_up.set_defaults(func=cmd_up)

    # 2. upload-dataset (optional Drive-first helper)
    p_upload = sub.add_parser(
        "upload-dataset",
        help="Optionally upload a local dataset .zip into mounted Google Drive via the Colab session",
    )
    p_upload.add_argument("-s", "--session", default=DEFAULT_SESSION)
    p_upload.add_argument("--local-zip", type=Path, required=True, help="Local dataset .zip path")
    p_upload.add_argument(
        "--drive-dest",
        required=True,
        help="Destination folder or .zip path inside /content/drive/MyDrive/...",
    )
    p_upload.set_defaults(func=cmd_upload_dataset)

    # 3. prep
    p_prep = sub.add_parser("prep", help="Run prep_dataset.py on Colab NVMe from a Drive dataset .zip")
    p_prep.add_argument("-s", "--session", default=DEFAULT_SESSION)
    p_prep.add_argument("--input", required=True, help="Remote Drive .zip or folder path")
    p_prep.add_argument("--output-dir", default="/content/work/dataset")
    p_prep.add_argument("--mask-dir", default="/content/work/masks")
    p_prep.add_argument("--preview-path", default="/content/work/mask_preview.jpg")
    p_prep.add_argument("--min-short-side", type=int, default=512)
    p_prep.add_argument("--allow-small", action="store_true")
    p_prep.add_argument("--caption", action="store_true")
    p_prep.add_argument("--overwrite-captions", action="store_true")
    p_prep.add_argument("--caption-model", default="google/gemini-2.5-flash")
    p_prep.add_argument("--mask", action="store_true")
    p_prep.add_argument("--birefnet-model", default="ZhengPeng7/BiRefNet")
    p_prep.add_argument("--drive-cache-dir", default=None)
    p_prep.set_defaults(func=cmd_prep)

    # 4. qa (mandatory pause before train)
    p_qa = sub.add_parser("qa", help="Inspect sample captions & pull mask_preview.jpg locally before training")
    p_qa.add_argument("-s", "--session", default=DEFAULT_SESSION)
    p_qa.add_argument("--dataset-dir", default="/content/work/dataset")
    p_qa.add_argument("--preview-path", default="/content/work/mask_preview.jpg")
    p_qa.add_argument("--local-qa-dir", type=Path, default=Path("./qa_review"))
    p_qa.add_argument("--sample-count", type=int, default=3)
    p_qa.add_argument("--skip-mask-preview", action="store_true")
    p_qa.set_defaults(func=cmd_qa)

    # 5. train
    p_train = sub.add_parser("train", help="Run run_job.py remotely with supervised Drive sync")
    p_train.add_argument("-s", "--session", default=DEFAULT_SESSION)
    p_train.add_argument("--run-name", required=True)
    p_train.add_argument("--trigger", default="ohwx")
    p_train.add_argument(
        "--profile",
        choices=["auto", "g4_96g", "a100_80g", "a100_40g", "l4_24g"],
        default="auto",
    )
    p_train.add_argument("--dataset-dir", default="/content/work/dataset")
    p_train.add_argument("--mask-dir", default=None)
    p_train.add_argument("--use-masks", action="store_true")
    p_train.add_argument("--mask-min-value", type=float, default=None)
    p_train.add_argument("--output-dir", default="/content/work/output")
    p_train.add_argument("--drive-out-dir", default=None)
    p_train.add_argument("--steps", type=int, default=None)
    p_train.add_argument("--save-every", type=int, default=None)
    p_train.add_argument("--sample-every", type=int, default=None)
    p_train.add_argument("--max-sample-prompts", type=int, default=None)
    p_train.add_argument("--batch-size", type=int, default=None)
    p_train.add_argument("--no-gradient-checkpointing", action="store_true")
    p_train.add_argument("--optimizer", choices=["adamw", "adamw8bit"], default=None)
    p_train.add_argument("--lr", type=float, default=None)
    p_train.add_argument("--dry-run", action="store_true")
    p_train.set_defaults(func=cmd_train)

    # 6. pull-samples
    p_samples = sub.add_parser("pull-samples", help="Tail train.log and download mid-run sample grids locally")
    p_samples.add_argument("-s", "--session", default=DEFAULT_SESSION)
    p_samples.add_argument("--run-name", required=True)
    p_samples.add_argument("--output-dir", default="/content/work/output")
    p_samples.add_argument("--local-dir", type=Path, default=Path("./qa_review"))
    p_samples.add_argument("--tail-lines", type=int, default=40)
    p_samples.set_defaults(func=cmd_pull_samples)

    # 7. status
    p_status = sub.add_parser("status", help="List active Colab CLI sessions and optional GPU status")
    p_status.add_argument("-s", "--session", default=None)
    p_status.add_argument("--gpu-check", action="store_true")
    p_status.set_defaults(func=cmd_status)

    # 8. stop
    p_stop = sub.add_parser("stop", help="Terminate the remote Colab runtime to stop CCU billing")
    p_stop.add_argument("-s", "--session", default=DEFAULT_SESSION)
    p_stop.set_defaults(func=cmd_stop)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    runner = ColabRunner(colab_bin=args.colab_bin, print_only=args.print_only)
    return int(args.func(args, runner))


if __name__ == "__main__":
    raise SystemExit(main())

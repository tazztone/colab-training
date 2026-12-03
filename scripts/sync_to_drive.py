#!/usr/bin/env python3
"""Crash-safe checkpoint and artifact sync from local NVMe to Google Drive."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import struct
import threading
import time
from pathlib import Path

SYNC_EXTENSIONS = {
    ".safetensors",
    ".jpg",
    ".jpeg",
    ".png",
    ".yaml",
    ".yml",
    ".log",
    ".txt",
}
MAX_SAFETENSORS_HEADER_BYTES = 64 * 1024 * 1024  # 64 MiB


def validate_safetensors_file(path: Path) -> bool:
    """Validate safetensors binary header and exact total byte length."""
    try:
        total_size = path.stat().st_size
        if total_size < 8:
            return False
        with path.open("rb") as f:
            header_len = struct.unpack("<Q", f.read(8))[0]
            if header_len == 0 or header_len > MAX_SAFETENSORS_HEADER_BYTES:
                return False
            if 8 + header_len > total_size:
                return False
            raw_header = f.read(header_len)
        header = json.loads(raw_header.decode("utf-8"))
        if not isinstance(header, dict):
            return False
        max_end = 0
        for key, entry in header.items():
            if key == "__metadata__":
                continue
            if not isinstance(entry, dict) or "data_offsets" not in entry:
                return False
            offsets = entry["data_offsets"]
            if (
                not isinstance(offsets, list)
                or len(offsets) != 2
                or not all(isinstance(v, int) and v >= 0 for v in offsets)
                or offsets[1] < offsets[0]
            ):
                return False
            if offsets[1] > max_end:
                max_end = offsets[1]
        return total_size == 8 + header_len + max_end
    except (OSError, struct.error, UnicodeDecodeError, json.JSONDecodeError):
        return False


def is_file_stable(
    path: Path,
    min_age_sec: float = 5.0,
    recheck_sec: float = 2.0,
) -> bool:
    """Ensure file is not actively being written before copying."""
    try:
        st1 = path.stat()
    except OSError:
        return False
    if min_age_sec > 0 and (time.time() - st1.st_mtime) < min_age_sec:
        return False
    if recheck_sec > 0:
        time.sleep(recheck_sec)
        try:
            st2 = path.stat()
        except OSError:
            return False
        if (st1.st_size, st1.st_mtime_ns) != (st2.st_size, st2.st_mtime_ns):
            return False
    return True


def atomic_copy(src: Path, dst: Path) -> None:
    """Copy src to dst via temporary sibling file with size verification."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.name}.tmp")
    expected_size = src.stat().st_size
    try:
        with src.open("rb") as fsrc, tmp.open("wb") as fdst:
            shutil.copyfileobj(fsrc, fdst, length=1024 * 1024)
            fdst.flush()
            os.fsync(fdst.fileno())
        if tmp.stat().st_size != expected_size:
            raise OSError(f"Size mismatch copying {src} -> {tmp}")
        try:
            os.replace(tmp, dst)
        except OSError:
            shutil.move(str(tmp), str(dst))
    except Exception:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
        raise


def sync_once(
    src_dir: Path,
    dst_dir: Path,
    *,
    min_age_sec: float = 5.0,
    recheck_sec: float = 2.0,
    final: bool = False,
    state: dict[str, tuple[int, int]] | None = None,
) -> list[Path]:
    """Sync eligible, stable, verified artifacts from src_dir to dst_dir."""
    if state is None:
        state = {}
    if not src_dir.exists():
        return []

    copied: list[Path] = []
    for path in sorted(src_dir.rglob("*")):
        if not path.is_file():
            continue
        if path.name.startswith(".") or path.suffix.lower() == ".tmp":
            continue
        if path.suffix.lower() not in SYNC_EXTENSIONS:
            continue

        rel = path.relative_to(src_dir)
        rel_key = rel.as_posix()
        try:
            st = path.stat()
        except OSError:
            continue
        sig = (st.st_size, st.st_mtime_ns)
        if state.get(rel_key) == sig:
            continue

        if not final and not is_file_stable(
            path, min_age_sec=min_age_sec, recheck_sec=recheck_sec
        ):
            continue

        if path.suffix.lower() == ".safetensors" and not validate_safetensors_file(path):
            continue

        dst = dst_dir / rel
        atomic_copy(path, dst)
        state[rel_key] = sig
        copied.append(dst)

    return copied


class DriveSyncWatcher:
    """Background daemon thread syncing artifacts with guaranteed final flush."""

    def __init__(
        self,
        src_dir: Path,
        dst_dir: Path,
        interval_sec: float = 30.0,
        min_age_sec: float = 5.0,
        recheck_sec: float = 2.0,
    ) -> None:
        self.src_dir = Path(src_dir)
        self.dst_dir = Path(dst_dir)
        self.interval_sec = interval_sec
        self.min_age_sec = min_age_sec
        self.recheck_sec = recheck_sec
        self._state: dict[str, tuple[int, int]] = {}
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self) -> None:
        self._thread.start()

    def _run(self) -> None:
        while not self._stop.wait(self.interval_sec):
            try:
                copied = sync_once(
                    self.src_dir,
                    self.dst_dir,
                    min_age_sec=self.min_age_sec,
                    recheck_sec=self.recheck_sec,
                    final=False,
                    state=self._state,
                )
                for dst in copied:
                    print(f"[sync] -> {dst}", flush=True)
            except Exception as exc:
                print(f"[sync] warning: {exc}", flush=True)

    def stop_and_final_sync(self) -> list[Path]:
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join(timeout=15.0)
        copied = sync_once(
            self.src_dir,
            self.dst_dir,
            min_age_sec=0.0,
            recheck_sec=0.0,
            final=True,
            state=self._state,
        )
        for dst in copied:
            print(f"[sync:final] -> {dst}", flush=True)
        return copied


def main() -> int:
    parser = argparse.ArgumentParser(description="Crash-safe Drive artifact sync")
    parser.add_argument("--src", type=Path, required=True)
    parser.add_argument("--dst", type=Path, required=True)
    parser.add_argument("--interval", type=float, default=30.0)
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()

    if args.once:
        copied = sync_once(
            args.src,
            args.dst,
            min_age_sec=0.0,
            recheck_sec=0.0,
            final=True,
        )
        print(f"Synced {len(copied)} file(s).")
        return 0

    watcher = DriveSyncWatcher(args.src, args.dst, interval_sec=args.interval)
    watcher.start()
    try:
        while True:
            time.sleep(1.0)
    except KeyboardInterrupt:
        watcher.stop_and_final_sync()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

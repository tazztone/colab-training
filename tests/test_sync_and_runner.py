import json
import os
import struct
import sys
import tempfile
import time
import unittest
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent.parent / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import run_job  # noqa: E402
import sync_to_drive  # noqa: E402


def write_fake_safetensors(path: Path, payload_bytes: int = 16, truncate_by: int = 0) -> None:
    header = {
        "__metadata__": {"format": "pt"},
        "weight": {"dtype": "BF16", "shape": [payload_bytes // 2], "data_offsets": [0, payload_bytes]},
    }
    raw_header = json.dumps(header).encode("utf-8")
    data = struct.pack("<Q", len(raw_header)) + raw_header + (b"\x00" * payload_bytes)
    if truncate_by:
        data = data[:-truncate_by]
    path.write_bytes(data)


class TestSyncToDrive(unittest.TestCase):
    def test_validate_safetensors_valid_and_invalid(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            good = root / "good.safetensors"
            trunc = root / "trunc.safetensors"
            corrupt = root / "corrupt.safetensors"
            empty = root / "empty.safetensors"

            write_fake_safetensors(good, payload_bytes=32)
            write_fake_safetensors(trunc, payload_bytes=32, truncate_by=4)
            corrupt.write_bytes(struct.pack("<Q", 5) + b"{bad!")
            empty.write_bytes(b"")

            self.assertTrue(sync_to_drive.validate_safetensors_file(good))
            self.assertFalse(sync_to_drive.validate_safetensors_file(trunc))
            self.assertFalse(sync_to_drive.validate_safetensors_file(corrupt))
            self.assertFalse(sync_to_drive.validate_safetensors_file(empty))

    def test_sync_once_skips_truncated_and_resyncs_updated_log(self):
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "src"
            dst = Path(td) / "dst"
            src.mkdir()

            good = src / "step_000200.safetensors"
            trunc = src / "step_000400.safetensors"
            log = src / "train.log"
            cfg = src / "config.yaml"

            write_fake_safetensors(good, payload_bytes=64)
            write_fake_safetensors(trunc, payload_bytes=64, truncate_by=8)
            log.write_text("step 100\n", encoding="utf-8")
            cfg.write_text("job: extension\n", encoding="utf-8")

            old_time = time.time() - 30
            for p in (good, trunc, log, cfg):
                os.utime(p, (old_time, old_time))

            state: dict[str, tuple[int, int]] = {}
            copied1 = sync_to_drive.sync_once(
                src, dst, min_age_sec=5.0, recheck_sec=0.0, state=state
            )
            names1 = {p.name for p in copied1}
            self.assertEqual(names1, {"step_000200.safetensors", "train.log", "config.yaml"})
            self.assertFalse((dst / "step_000400.safetensors").exists())

            # Unchanged files should not re-copy
            copied2 = sync_to_drive.sync_once(
                src, dst, min_age_sec=5.0, recheck_sec=0.0, state=state
            )
            self.assertEqual(copied2, [])

            # Updated log should re-copy
            log.write_text("step 100\nstep 200\n", encoding="utf-8")
            os.utime(log, (old_time + 10, old_time + 10))
            copied3 = sync_to_drive.sync_once(
                src, dst, min_age_sec=5.0, recheck_sec=0.0, state=state
            )
            self.assertEqual([p.name for p in copied3], ["train.log"])
            self.assertIn("step 200", (dst / "train.log").read_text(encoding="utf-8"))


class TestRunJob(unittest.TestCase):
    def test_hardware_profile_selection(self):
        t4 = run_job.GpuInfo("Tesla T4", 15360, (7, 5))
        with self.assertRaises(RuntimeError):
            run_job.select_hardware_profile(t4)

        small_ampere = run_job.GpuInfo("RTX 3060", 12288, (8, 6))
        with self.assertRaises(RuntimeError):
            run_job.select_hardware_profile(small_ampere)

        l4 = run_job.GpuInfo("NVIDIA L4", 23034, (8, 9))
        p_l4 = run_job.select_hardware_profile(l4)
        self.assertEqual(p_l4["name"], "l4_24g")
        self.assertTrue(p_l4["quantize"])
        self.assertEqual(p_l4["qtype"], "convrot8")
        self.assertTrue(p_l4["quantize_te"])
        self.assertEqual(p_l4["qtype_te"], "convrot8")
        self.assertTrue(p_l4["cache_text_embeddings"])
        self.assertEqual(p_l4["caption_dropout_rate"], 0.0)

        a100_40 = run_job.GpuInfo("NVIDIA A100-SXM4-40GB", 40960, (8, 0))
        p_40 = run_job.select_hardware_profile(a100_40)
        self.assertEqual(p_40["name"], "a100_40g")
        self.assertFalse(p_40["quantize"])
        self.assertTrue(p_40["quantize_te"])
        self.assertEqual(p_40["qtype_te"], "convrot8")

        a100_80 = run_job.GpuInfo("NVIDIA A100-SXM4-80GB", 81920, (8, 0))
        p_80 = run_job.select_hardware_profile(a100_80)
        self.assertEqual(p_80["name"], "a100_80g")
        self.assertFalse(p_80["quantize"])
        self.assertFalse(p_80["quantize_te"])

        g4 = run_job.GpuInfo("NVIDIA RTX PRO 6000 Blackwell", 97887, (12, 0))
        p_g4 = run_job.select_hardware_profile(g4)
        self.assertEqual(p_g4["name"], "g4_96g")
        self.assertFalse(p_g4["quantize"])
        self.assertFalse(p_g4["quantize_te"])
        self.assertFalse(p_g4["low_vram"])
        self.assertEqual(p_g4["batch_size"], 4)
        self.assertFalse(p_g4["gradient_checkpointing"])
        self.assertEqual(p_g4["optimizer"], "adamw")
        self.assertEqual(p_g4["sample_every"], 250)
        self.assertEqual(p_g4["max_sample_prompts"], 2)

    def test_compute_steps_scaling(self):
        self.assertEqual(run_job.compute_steps(10), 1000)
        self.assertEqual(run_job.compute_steps(25), 1000)
        self.assertEqual(run_job.compute_steps(40), 1600)
        self.assertEqual(run_job.compute_steps(80), 2000)

    def test_render_config_invariants_and_masks(self):
        cfg = run_job.render_config(
            run_name="char_v1",
            trigger_word="ohwx",
            dataset_dir=Path("/content/work/dataset"),
            output_dir=Path("/content/work/output"),
            profile=run_job.PROFILES["l4_24g"],
            steps=1200,
            mask_dir=Path("/content/work/masks"),
            mask_min_value=0.1,
        )
        proc = cfg["config"]["process"][0]
        self.assertEqual(cfg["config"]["name"], "char_v1")
        self.assertEqual(proc["trigger_word"], "ohwx")
        self.assertEqual(proc["model"]["arch"], "moss_image:base")
        self.assertEqual(proc["model"]["model_kwargs"]["uncond_skip_layers"], [22])
        self.assertIn("layers.22.", proc["network"]["network_kwargs"]["ignore_if_contains"])
        self.assertTrue(proc["train"]["cache_text_embeddings"])
        self.assertTrue(proc["datasets"][0]["cache_text_embeddings"])
        self.assertEqual(proc["datasets"][0]["caption_dropout_rate"], 0.0)
        self.assertEqual(proc["datasets"][0]["mask_path"], "/content/work/masks")
        self.assertEqual(proc["datasets"][0]["mask_min_value"], 0.1)
        self.assertEqual(len(proc["sample"]["prompts"]), 2)
        self.assertTrue(all("[trigger]" in p for p in proc["sample"]["prompts"]))

    def test_render_config_g4_blackwell_saturation(self):
        cfg = run_job.render_config(
            run_name="char_g4_v1",
            trigger_word="ohwx",
            dataset_dir=Path("/content/work/dataset"),
            output_dir=Path("/content/work/output"),
            profile=run_job.PROFILES["g4_96g"],
            steps=1250,
        )
        proc = cfg["config"]["process"][0]
        self.assertFalse(proc["model"]["quantize"])
        self.assertFalse(proc["model"]["quantize_te"])
        self.assertFalse(proc["model"]["low_vram"])
        self.assertEqual(proc["train"]["batch_size"], 4)
        self.assertFalse(proc["train"]["gradient_checkpointing"])
        self.assertEqual(proc["train"]["optimizer"], "adamw")
        self.assertEqual(proc["save"]["save_every"], 250)
        self.assertEqual(proc["sample"]["sample_every"], 250)
        self.assertEqual(len(proc["sample"]["prompts"]), 2)


if __name__ == "__main__":
    unittest.main()

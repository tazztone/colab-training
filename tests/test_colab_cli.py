import io
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

SCRIPTS_DIR = Path(__file__).resolve().parent.parent / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import colab_cli  # noqa: E402


class TestColabCli(unittest.TestCase):
    def test_resolve_colab_gpu_and_reject_t4(self):
        self.assertEqual(colab_cli.resolve_colab_gpu(profile="g4_96g"), "G4")
        self.assertEqual(colab_cli.resolve_colab_gpu(profile="a100_80g"), "A100")
        self.assertEqual(colab_cli.resolve_colab_gpu(profile="a100_40g"), "A100")
        self.assertEqual(colab_cli.resolve_colab_gpu(profile="l4_24g"), "L4")
        self.assertEqual(colab_cli.resolve_colab_gpu(gpu="g4"), "G4")

        with self.assertRaises(ValueError):
            colab_cli.resolve_colab_gpu(gpu="T4")
        with self.assertRaises(ValueError):
            colab_cli.resolve_colab_gpu(gpu="V100")

    def test_collect_runtime_secrets_isolates_required_keys(self):
        with tempfile.TemporaryDirectory() as td:
            env_path = Path(td) / ".env"
            env_path.write_text(
                "HF_TOKEN=hf_test_123\n"
                "OPENROUTER_API_KEY=sk-or-test\n"
                "UNRELATED_SECRET=should_not_copy\n",
                encoding="utf-8",
            )
            secrets = colab_cli.collect_runtime_secrets(env_path, environ={})
            self.assertEqual(secrets["HF_TOKEN"], "hf_test_123")
            self.assertEqual(secrets["OPENROUTER_API_KEY"], "sk-or-test")
            self.assertEqual(secrets["HF_XET_HIGH_PERFORMANCE"], "1")
            self.assertNotIn("UNRELATED_SECRET", secrets)

            with self.assertRaises(RuntimeError):
                colab_cli.collect_runtime_secrets(Path(td) / "missing.env", environ={})

    def test_up_sequence_provisions_drivemount_bootstraps_and_uploads_env(self):
        calls: list[tuple[list[str], str | None]] = []

        def fake_exec(cmd, input=None, text=True, check=True, capture_output=False):
            calls.append((list(cmd), input))
            return subprocess.CompletedProcess(list(cmd), 0, stdout="", stderr="")

        with tempfile.TemporaryDirectory() as td:
            env_path = Path(td) / ".env"
            env_path.write_text("HF_TOKEN=hf_secret_abc\n", encoding="utf-8")

            parser = colab_cli.build_parser()
            args = parser.parse_args(
                ["up", "-s", "char-g4", "--profile", "g4_96g", "--env-file", str(env_path)]
            )
            runner = colab_cli.ColabRunner(colab_bin="colab", print_only=False, exec_fn=fake_exec)
            with patch("shutil.which", return_value="/usr/local/bin/colab"):
                rc = args.func(args, runner)

            self.assertEqual(rc, 0)
            self.assertEqual(calls[0][0], ["colab", "new", "-s", "char-g4", "--gpu", "G4", "--high-mem"])
            self.assertEqual(calls[1][0], ["colab", "drivemount", "-s", "char-g4"])
            self.assertEqual(calls[2][0], ["colab", "exec", "-s", "char-g4"])
            self.assertIn("requirements_base.txt", calls[2][1] or "")
            # Upload temp env file to /content/work/.env, and temp file must be cleaned up
            self.assertEqual(calls[3][0][:4], ["colab", "upload", "-s", "char-g4"])
            self.assertEqual(calls[3][0][5], "/content/work/.env")
            self.assertFalse(Path(calls[3][0][4]).exists())
            # Finalize env must chmod 600 and never embed literal token
            self.assertEqual(calls[4][0], ["colab", "exec", "-s", "char-g4"])
            self.assertIn("0o600", calls[4][1] or "")
            self.assertNotIn("hf_secret_abc", calls[4][1] or "")

    def test_upload_dataset_validates_drive_path_and_stages_atomically(self):
        calls: list[tuple[list[str], str | None]] = []

        def fake_exec(cmd, input=None, text=True, check=True, capture_output=False):
            calls.append((list(cmd), input))
            return subprocess.CompletedProcess(list(cmd), 0, stdout="", stderr="")

        with tempfile.TemporaryDirectory() as td:
            local_zip = Path(td) / "my_char.zip"
            local_zip.write_bytes(b"PK\x05\x06" + b"\x00" * 18)

            parser = colab_cli.build_parser()
            runner = colab_cli.ColabRunner(colab_bin="colab", print_only=False, exec_fn=fake_exec)

            bad_args = parser.parse_args(
                ["upload-dataset", "-s", "s1", "--local-zip", str(local_zip), "--drive-dest", "/content/work/bad.zip"]
            )
            with self.assertRaises(ValueError):
                bad_args.func(bad_args, runner)

            good_args = parser.parse_args(
                [
                    "upload-dataset",
                    "-s",
                    "s1",
                    "--local-zip",
                    str(local_zip),
                    "--drive-dest",
                    "/content/drive/MyDrive/datasets",
                ]
            )
            with patch("shutil.which", return_value="/usr/local/bin/colab"):
                rc = good_args.func(good_args, runner)

            self.assertEqual(rc, 0)
            self.assertEqual(
                calls[0][0],
                ["colab", "upload", "-s", "s1", str(local_zip), "/content/work/_staging_upload.zip"],
            )
            self.assertEqual(calls[1][0], ["colab", "exec", "-s", "s1"])
            self.assertIn("/content/drive/MyDrive/datasets/my_char.zip", calls[1][1] or "")
            self.assertIn("atomic_copy", calls[1][1] or "")

    def test_qa_downloads_mask_preview_when_present(self):
        calls: list[list[str]] = []

        def fake_exec(cmd, input=None, text=True, check=True, capture_output=False):
            calls.append(list(cmd))
            if cmd[1] == "exec":
                return subprocess.CompletedProcess(
                    list(cmd),
                    0,
                    stdout="=== QA Summary ===\nMASK_PREVIEW_EXISTS=1\n",
                    stderr="",
                )
            return subprocess.CompletedProcess(list(cmd), 0, stdout="", stderr="")

        with tempfile.TemporaryDirectory() as td:
            qa_dir = Path(td) / "qa"
            parser = colab_cli.build_parser()
            args = parser.parse_args(["qa", "-s", "s1", "--local-qa-dir", str(qa_dir)])
            runner = colab_cli.ColabRunner(colab_bin="colab", print_only=False, exec_fn=fake_exec)

            buf = io.StringIO()
            with patch("shutil.which", return_value="/usr/local/bin/colab"), redirect_stdout(buf):
                rc = args.func(args, runner)

            self.assertEqual(rc, 0)
            self.assertEqual(calls[0], ["colab", "exec", "-s", "s1"])
            self.assertEqual(
                calls[1],
                ["colab", "download", "-s", "s1", "/content/work/mask_preview.jpg", str(qa_dir / "mask_preview.jpg")],
            )

    def test_train_requires_drive_out_dir_unless_dry_run_and_print_only(self):
        parser = colab_cli.build_parser()
        runner = colab_cli.ColabRunner(colab_bin="colab", print_only=True)

        missing_drive = parser.parse_args(["--print-only", "train", "-s", "s1", "--run-name", "char_v1"])
        with self.assertRaises(ValueError):
            missing_drive.func(missing_drive, runner)

        dry_args = parser.parse_args(
            ["--print-only", "train", "-s", "s1", "--run-name", "char_v1", "--dry-run"]
        )
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = dry_args.func(dry_args, runner)
        self.assertEqual(rc, 0)
        out = buf.getvalue()
        self.assertIn("colab exec -s s1", out)
        self.assertIn("--dry-run", out)

        stop_args = parser.parse_args(["--print-only", "stop", "-s", "s1"])
        buf2 = io.StringIO()
        with redirect_stdout(buf2):
            rc2 = stop_args.func(stop_args, runner)
        self.assertEqual(rc2, 0)
        self.assertIn("colab stop -s s1", buf2.getvalue())


if __name__ == "__main__":
    unittest.main()

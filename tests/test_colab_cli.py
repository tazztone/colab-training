import io
import json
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

    def test_parse_gpu_order_and_fallback_strategies(self):
        order = colab_cli.parse_gpu_order("g4, A100, G4, l4")
        self.assertEqual(order, ("G4", "A100", "L4"))
        with self.assertRaises(ValueError):
            colab_cli.parse_gpu_order("G4,T4")

        self.assertEqual(
            colab_cli.select_candidate_gpus(order, strategy="strict", elapsed_sec=9999, tier_wait_sec=60),
            ["G4"],
        )
        self.assertEqual(
            colab_cli.select_candidate_gpus(order, strategy="cycle", elapsed_sec=0, tier_wait_sec=3600),
            ["G4", "A100", "L4"],
        )
        self.assertEqual(
            colab_cli.select_candidate_gpus(order, strategy="windowed", elapsed_sec=100, tier_wait_sec=3600),
            ["G4"],
        )
        self.assertEqual(
            colab_cli.select_candidate_gpus(order, strategy="windowed", elapsed_sec=3601, tier_wait_sec=3600),
            ["G4", "A100"],
        )
        self.assertEqual(
            colab_cli.select_candidate_gpus(order, strategy="windowed", elapsed_sec=7500, tier_wait_sec=3600),
            ["G4", "A100", "L4"],
        )

    def test_classify_provision_error_and_backoff(self):
        self.assertEqual(
            colab_cli.classify_provision_error("HTTP 503 Service Unavailable"),
            colab_cli.AttemptOutcome.RETRYABLE_CAPACITY,
        )
        self.assertEqual(
            colab_cli.classify_provision_error("httpx.ReadTimeout: The read operation timed out"),
            colab_cli.AttemptOutcome.RETRYABLE_TIMEOUT,
        )
        self.assertEqual(
            colab_cli.classify_provision_error("401 Unauthorized: run colab auth"),
            colab_cli.AttemptOutcome.FATAL_AUTH,
        )
        self.assertEqual(
            colab_cli.classify_provision_error("412 TooManyAssignmentsError", has_active_sessions=True),
            colab_cli.AttemptOutcome.FATAL_QUOTA,
        )
        self.assertEqual(
            colab_cli.classify_provision_error("412 TooManyAssignmentsError", has_active_sessions=False),
            colab_cli.AttemptOutcome.RETRYABLE_CAPACITY,
        )

        d1 = colab_cli.compute_backoff_delay(1, base_sec=300, max_sec=900, jitter_ratio=0.0)
        d2 = colab_cli.compute_backoff_delay(2, base_sec=300, max_sec=900, jitter_ratio=0.0)
        d9 = colab_cli.compute_backoff_delay(9, base_sec=300, max_sec=900, jitter_ratio=0.0)
        self.assertEqual(d1, 300.0)
        self.assertEqual(d2, 375.0)
        self.assertEqual(d9, 900.0)

    def test_parse_colab_sessions_detects_orphans(self):
        sample = (
            "SESSION       STATUS   GPU\n"
            "moss-g4       [?]      G4\n"
            "other-run     running  A100\n"
        )
        parsed = colab_cli.parse_colab_sessions(sample)
        self.assertIn("moss-g4", parsed)
        self.assertTrue(parsed["moss-g4"].orphaned)
        self.assertIn("other-run", parsed)
        self.assertFalse(parsed["other-run"].orphaned)

    def test_webhook_formatting_and_non_fatal_errors(self):
        d_body, d_headers = colab_cli.build_webhook_request(
            "https://discord.com/api/webhooks/123/abc", "GPU Ready", "G4 acquired"
        )
        self.assertEqual(d_headers["Content-Type"], "application/json")
        self.assertIn("**GPU Ready**", json.loads(d_body.decode("utf-8"))["content"])

        s_body, _ = colab_cli.build_webhook_request(
            "https://hooks.slack.com/services/T0/B0/XX", "GPU Ready", "G4 acquired"
        )
        self.assertIn("*GPU Ready*", json.loads(s_body.decode("utf-8"))["text"])

        n_body, n_headers = colab_cli.build_webhook_request(
            "https://ntfy.sh/my-moss-topic", "GPU Ready", "G4 acquired"
        )
        self.assertEqual(n_body.decode("utf-8"), "G4 acquired")
        self.assertEqual(n_headers["Title"], "GPU Ready")

        def broken_urlopen(_req, timeout=10.0):
            raise OSError("network down")

        buf = io.StringIO()
        with redirect_stdout(buf):
            ok = colab_cli.send_webhook_notification(
                "https://ntfy.sh/test", "Title", "Body", urlopen_fn=broken_urlopen
            )
        self.assertFalse(ok)
        self.assertIn("warning", buf.getvalue().lower())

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
        calls: list[tuple[list[str], str | None, dict[str, str] | None]] = []

        def fake_exec(cmd, input=None, text=True, check=True, capture_output=False, env=None):
            calls.append((list(cmd), input, env))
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
            self.assertEqual(calls[0][2]["COLAB_CLI_REQUEST_TIMEOUT"], "240")
            self.assertEqual(calls[1][0], ["colab", "drivemount", "-s", "char-g4"])
            self.assertEqual(calls[2][0], ["colab", "exec", "-s", "char-g4"])
            self.assertIn("requirements_base.txt", calls[2][1] or "")
            self.assertEqual(calls[3][0][:4], ["colab", "upload", "-s", "char-g4"])
            self.assertEqual(calls[3][0][5], "/content/work/.env")
            self.assertFalse(Path(calls[3][0][4]).exists())
            self.assertEqual(calls[4][0], ["colab", "exec", "-s", "char-g4"])
            self.assertIn("0o600", calls[4][1] or "")
            self.assertNotIn("hf_secret_abc", calls[4][1] or "")

    def test_queue_provision_only_cleans_orphan_retries_and_falls_back(self):
        clock = {"now": 0.0}
        sleeps: list[float] = []
        notifies: list[tuple[str | None, str, str]] = []
        commands: list[list[str]] = []
        sessions_calls = {"n": 0}
        new_calls = {"n": 0}

        def fake_monotonic() -> float:
            return clock["now"]

        def fake_sleep(sec: float) -> None:
            sleeps.append(sec)
            clock["now"] += sec

        def fake_notify(url, title, msg):
            notifies.append((url, title, msg))
            return True

        def fake_exec(cmd, input=None, text=True, check=True, capture_output=False, env=None):
            commands.append(list(cmd))
            if cmd[:2] == ["colab", "sessions"]:
                sessions_calls["n"] += 1
                if sessions_calls["n"] == 1:
                    return subprocess.CompletedProcess(cmd, 0, stdout="moss-q   [?]   G4\n", stderr="")
                return subprocess.CompletedProcess(cmd, 0, stdout="No active sessions\n", stderr="")
            if cmd[:2] == ["colab", "new"]:
                new_calls["n"] += 1
                gpu = cmd[cmd.index("--gpu") + 1]
                # Fail first G4 attempt (503), fail second G4 attempt (503), succeed on fallback A100!
                if gpu == "G4":
                    return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="HTTP 503 Service Unavailable")
                return subprocess.CompletedProcess(cmd, 0, stdout="Assigned A100\n", stderr="")
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

        with tempfile.TemporaryDirectory() as td:
            env_path = Path(td) / ".env"
            env_path.write_text("HF_TOKEN=hf_abc\n", encoding="utf-8")

            parser = colab_cli.build_parser()
            args = parser.parse_args(
                [
                    "queue",
                    "-s",
                    "moss-q",
                    "--mode",
                    "provision-only",
                    "--gpu-order",
                    "G4,A100,L4",
                    "--fallback-strategy",
                    "windowed",
                    "--tier-wait-min",
                    "5",
                    "--poll-sec",
                    "360",
                    "--max-poll-sec",
                    "360",
                    "--jitter-ratio",
                    "0.0",
                    "--max-wait-hours",
                    "2",
                    "--env-file",
                    str(env_path),
                    "--notify-url",
                    "https://ntfy.sh/moss-test",
                ]
            )
            runner = colab_cli.ColabRunner(colab_bin="colab", print_only=False, exec_fn=fake_exec)
            buf = io.StringIO()
            with patch("shutil.which", return_value="/usr/local/bin/colab"), redirect_stdout(buf):
                rc = colab_cli.cmd_queue(
                    args,
                    runner,
                    sleep_fn=fake_sleep,
                    monotonic_fn=fake_monotonic,
                    notify_fn=fake_notify,
                )

            self.assertEqual(rc, 0)
            # First session check cleaned up orphan [?] moss-q before attempting colab new
            self.assertIn(["colab", "stop", "-s", "moss-q"], commands[:3])
            # Slept once for 360s, then A100 unlocked (> 5m) and succeeded
            self.assertEqual(sleeps, [360.0])
            self.assertEqual(len(notifies), 1)
            self.assertIn("Colab GPU Ready", notifies[0][1])
            self.assertIn("A100", notifies[0][2])
            # provision-only must NOT stop the newly acquired session at the end
            self.assertNotEqual(commands[-1], ["colab", "stop", "-s", "moss-q"])

    def test_queue_train_and_stop_guarantees_stop_on_training_failure(self):
        commands: list[tuple[list[str], str | None]] = []
        notifies: list[tuple[str | None, str, str]] = []

        def fake_notify(url, title, msg):
            notifies.append((url, title, msg))
            return True

        def fake_exec(cmd, input=None, text=True, check=True, capture_output=False, env=None):
            commands.append((list(cmd), input))
            if cmd[:2] == ["colab", "sessions"]:
                return subprocess.CompletedProcess(cmd, 0, stdout="No active sessions\n", stderr="")
            if cmd[:2] == ["colab", "exec"] and input and "run_job.py" in input:
                raise subprocess.CalledProcessError(1, cmd)
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

        with tempfile.TemporaryDirectory() as td:
            env_path = Path(td) / ".env"
            env_path.write_text("HF_TOKEN=hf_abc\n", encoding="utf-8")

            parser = colab_cli.build_parser()
            args = parser.parse_args(
                [
                    "queue",
                    "-s",
                    "moss-night",
                    "--mode",
                    "train-and-stop",
                    "--gpu-order",
                    "G4",
                    "--fallback-strategy",
                    "strict",
                    "--env-file",
                    str(env_path),
                    "--run-name",
                    "char_v1",
                    "--input",
                    "/content/drive/MyDrive/datasets/char.zip",
                    "--restore-cache-dir",
                    "/content/drive/MyDrive/datasets/char_prepped",
                    "--drive-out-dir",
                    "/content/drive/MyDrive/datasets/lora_outputs",
                ]
            )
            runner = colab_cli.ColabRunner(colab_bin="colab", print_only=False, exec_fn=fake_exec)
            buf = io.StringIO()
            with patch("shutil.which", return_value="/usr/local/bin/colab"), redirect_stdout(buf):
                rc = colab_cli.cmd_queue(
                    args,
                    runner,
                    sleep_fn=lambda _: None,
                    monotonic_fn=lambda: 0.0,
                    notify_fn=fake_notify,
                )

            self.assertEqual(rc, 1)
            # Must have restored prep cache with --require-captions
            restore_cmds = [inp for cmd, inp in commands if cmd[:2] == ["colab", "exec"] and inp and "--restore-cache-dir" in inp]
            self.assertEqual(len(restore_cmds), 1)
            self.assertIn("--require-captions", restore_cmds[0])
            # Must have guaranteed colab stop at the end despite training error
            self.assertEqual(commands[-1][0], ["colab", "stop", "-s", "moss-night"])
            self.assertEqual(len(notifies), 2)
            self.assertIn("Started", notifies[0][1])
            self.assertIn("Failed", notifies[1][1])

    def test_queue_fails_fast_on_auth_error(self):
        sleeps: list[float] = []
        notifies: list[tuple[str | None, str, str]] = []

        def fake_exec(cmd, input=None, text=True, check=True, capture_output=False, env=None):
            if cmd[:2] == ["colab", "sessions"]:
                return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
            return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="401 Unauthorized: run colab auth")

        with tempfile.TemporaryDirectory() as td:
            env_path = Path(td) / ".env"
            env_path.write_text("HF_TOKEN=hf_abc\n", encoding="utf-8")

            parser = colab_cli.build_parser()
            args = parser.parse_args(
                [
                    "queue",
                    "-s",
                    "moss-auth",
                    "--mode",
                    "provision-only",
                    "--gpu-order",
                    "G4",
                    "--env-file",
                    str(env_path),
                ]
            )
            runner = colab_cli.ColabRunner(colab_bin="colab", print_only=False, exec_fn=fake_exec)
            buf = io.StringIO()
            with patch("shutil.which", return_value="/usr/local/bin/colab"), redirect_stdout(buf):
                rc = colab_cli.cmd_queue(
                    args,
                    runner,
                    sleep_fn=sleeps.append,
                    monotonic_fn=lambda: 0.0,
                    notify_fn=lambda u, t, m: (notifies.append((u, t, m)) or True),
                )

            self.assertEqual(rc, 1)
            self.assertEqual(sleeps, [])
            self.assertIn("Stopped", notifies[0][1])

    def test_upload_dataset_validates_drive_path_and_stages_atomically(self):
        calls: list[tuple[list[str], str | None]] = []

        def fake_exec(cmd, input=None, text=True, check=True, capture_output=False, env=None):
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

        def fake_exec(cmd, input=None, text=True, check=True, capture_output=False, env=None):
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

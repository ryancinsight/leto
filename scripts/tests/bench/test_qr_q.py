"""Source-only runner controls; hosted Rust execution remains mandatory."""

import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

SCRIPTS = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(SCRIPTS))

import verify_qr_q as qr  # noqa: E402
from benchlib.process import ProcessResult  # noqa: E402


class RunnerTests(unittest.TestCase):
    def test_timeout_preserves_separate_streams(self):
        result = ProcessResult(124, "last case", "deadline", True)
        with patch.object(qr, "run_process", return_value=result):
            with self.assertRaisesRegex(RuntimeError, "timeout=True[\\s\\S]*last case[\\s\\S]*deadline"):
                qr.invoke(["cargo", "test"], Path("."))

    def test_post_capture_report_retains_both_tails_and_counts(self):
        result = ProcessResult(0, "abcdef", "1234567", False)
        with patch.object(qr, "run_process", return_value=result), patch.object(qr, "MAX_CAPTURE_CHARS", 4):
            with self.assertRaisesRegex(
                RuntimeError,
                r"stdout \(dropped 2 characters\)[\s\S]*cdef[\s\S]*stderr \(dropped 3 characters\)[\s\S]*4567",
            ):
                qr.invoke(["cargo", "test"], Path("."))


    def test_exact_test_rejects_zero_execution(self):
        outputs = ["module::selected: test\n", "test result: ok. 0 passed; 0 failed; 0 ignored;"]
        with patch.object(qr, "invoke", side_effect=outputs) as command:
            with self.assertRaisesRegex(AssertionError, "did not execute exactly one"):
                qr.exact_test(Path("."), ["--lib"], "selected", True, {"CARGO_BUILD_TARGET": "x86_64-unknown-linux-gnu"})
        self.assertIn("--ignored", command.call_args_list[1].args[0])
        self.assertIn("--color", command.call_args_list[0].args[0])
        self.assertIn("never", command.call_args_list[0].args[0])
        self.assertIn("+1.97.0", command.call_args_list[0].args[0])

    def test_exact_test_pretty_success_and_diagnostics(self):
        summary = "test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 42 filtered out; finished in 0.02s"
        for newline in ("\n", "\r\n"):
            with self.subTest(newline=repr(newline)):
                report = newline.join(("", "running 1 test", "test module::selected ... ok", "",
                                       "successes:", "", "---- module::selected stdout ----",
                                       "qr-q reconstruction=1e-7", "", "successes:",
                                       "    module::selected", "", summary, ""))
                with patch.object(qr, "invoke", side_effect=["module::selected: test\n", report]) as command:
                    qr.exact_test(Path("."), ["--lib"], "selected", True, {"CARGO_BUILD_TARGET": "x86_64-unknown-linux-gnu"})
                self.assertIn("--show-output", command.call_args_list[1].args[0])
                self.assertNotIn("--nocapture", command.call_args_list[1].args[0])

    def test_pretty_parser_refuses_false_green_and_ambiguity(self):
        summary = "test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 42 filtered out; finished in 0.02s"
        success = f"running 1 test\ntest module::selected ... ok\n{summary}"
        invalid = (
            "running 0 tests\ntrace: test result: ok. 1 passed; 0 failed; 0 ignored;\ntest result: ok. 0 passed; 0 failed; 0 ignored;",
            f"running 1 test\ntest module::different ... ok\n{summary}",
            success + "\n" + summary,
            "running 1 test\n" + success,
            f"running 1 test\ntest module::selected ... ok\ntest module::selected ... ok\n{summary}",
            success + "\ntrailing diagnostic",
            success.replace("running 1 test", "running 2 tests"),
            success.replace("1 passed", "10 passed"),
        )
        for report in invalid:
            with self.subTest(report=report):
                with self.assertRaisesRegex(AssertionError, "did not execute exactly one"):
                    qr.require_one_test(report, "module::selected")

    def test_toolchain_demands_actual_exact_release(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            compiler = root / "rustc"
            compiler.touch()
            with patch.object(qr, "invoke", side_effect=[
                str(compiler), "release: 1.96.0", "cargo 1.97.0 (hash)",
            ]):
                with self.assertRaisesRegex(AssertionError, "actual toolchain mismatch"):
                    qr.toolchain(root)
            with patch.object(qr, "invoke", side_effect=[
                str(compiler), "release: 1.97.0\nhost: aarch64-apple-darwin", "cargo 1.97.0 (hash)",
            ]), patch.object(qr.platform, "machine", return_value="arm64"), \
                 patch.object(qr.platform, "system", return_value="Darwin"):
                env, _, _ = qr.toolchain(root)
            self.assertEqual(env["RUSTC"], str(compiler))
            self.assertEqual(env["RUSTC_WRAPPER"], "")
            self.assertEqual(env["RUSTC_WORKSPACE_WRAPPER"], "")
            self.assertEqual(env["CARGO_BUILD_TARGET"], "aarch64-apple-darwin")

    def test_native_target_rejects_mac_cross_compile(self):
        with self.assertRaisesRegex(AssertionError, "not the runner's native target"):
            qr.native_host("host: x86_64-apple-darwin", "arm64", "Darwin")
        self.assertEqual(qr.native_host("host: x86_64-pc-windows-msvc", "AMD64", "Windows"),
                         "x86_64-pc-windows-msvc")
        with self.assertRaises(AssertionError):
            qr.native_host("host: aarch64-apple-darwin\nhost: x86_64-apple-darwin", "arm64", "Darwin")

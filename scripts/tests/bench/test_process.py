"""The pinned-checkout consumer's contract: resolution, pin verification, and
the benchmark-facing surface over the Atlas runner (ADR 0067)."""

from __future__ import annotations

import io
import os
import subprocess
import sys
import time
import unittest
from pathlib import Path
from unittest import mock

SCRIPTS = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(SCRIPTS))

from benchlib import process  # noqa: E402


class FakeRunner:
    """A stand-in for the imported Atlas module, for the mapping tests."""

    class ProcessTreeTimeout(subprocess.TimeoutExpired):
        pass

    def __init__(self, *, timeout: bool = False, returncode: int = 0) -> None:
        self._timeout = timeout
        self._returncode = returncode
        self.commands: list[list[str]] = []
        self.timeouts: list[float] = []
        self.environments: list[dict[str, str] | None] = []

    def run(self, command, *, cwd=None, env=None, input=None, timeout):
        self.commands.append(list(command))
        self.timeouts.append(timeout)
        self.environments.append(env)
        if self._timeout:
            raise self.ProcessTreeTimeout(
                command,
                timeout,
                output=b"case result\n",
                stderr=b"last case\n",
            )
        return subprocess.CompletedProcess(command, self._returncode, b"out", b"err")


class PinResolutionTests(unittest.TestCase):
    def test_the_stack_tree_is_the_default_checkout(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("ATLAS_TOOLING_CHECKOUT", None)
            resolved = process.atlas_checkout()
            self.assertEqual(resolved, Path(__file__).resolve().parents[5])

    def test_the_override_names_the_checkout(self) -> None:
        with mock.patch.dict(os.environ, {"ATLAS_TOOLING_CHECKOUT": "/tmp/atlas"}):
            self.assertEqual(process.atlas_checkout(), Path("/tmp/atlas"))

    def test_a_checkout_at_the_wrong_commit_is_refused(self) -> None:
        wrong = FakeRunner()
        with mock.patch.object(process, "atlas_checkout", return_value=Path(".")), \
                mock.patch.object(process, "_verify_pin", side_effect=process.ProcessTreeError(
                    "Atlas checkout is deadbeef, not the pinned " + process.ATLAS_PIN)):
            with self.assertRaises(process.ProcessTreeError):
                process.run_process(
                    ["true"],
                    working_directory=Path("."),
                    deadline=process.Deadline.after(30.0),
                    termination_grace_seconds=1.0,
                    capture=True,
                )


class PinnedConsumerTests(unittest.TestCase):
    def test_the_pinned_runner_receives_the_remaining_deadline(self) -> None:
        fake = FakeRunner(returncode=7)
        deadline = process.Deadline.after(30.0)
        with mock.patch.object(process, "_load_runner", return_value=fake):
            result = process.run_process(
                ["cargo", "bench", "--bench", "kernels"],
                working_directory=Path("/repo"),
                deadline=deadline,
                termination_grace_seconds=1.5,
                capture=True,
            )
        self.assertEqual(fake.commands, [["cargo", "bench", "--bench", "kernels"]])
        self.assertLessEqual(fake.timeouts[0], 30.0)
        self.assertGreater(fake.timeouts[0], 29.0)
        self.assertEqual(result.returncode, 7)
        self.assertEqual(result.stdout, "out")
        self.assertEqual(result.stderr, "err")
        self.assertFalse(result.timed_out)
        self.assertEqual(fake.environments, [None])

    def test_explicit_child_environment_is_forwarded(self) -> None:
        fake = FakeRunner()
        env = {"RUSTC": "verified-compiler", "CARGO_TERM_COLOR": "never"}
        with mock.patch.object(process, "_load_runner", return_value=fake):
            process.run_process(
                ["cargo", "test"], working_directory=Path("/repo"),
                deadline=process.Deadline.after(30.0), termination_grace_seconds=1.0,
                capture=True, env=env,
            )
        self.assertEqual(fake.environments, [env])

    def test_the_runner_timeout_preserves_partial_output(self) -> None:
        fake = FakeRunner(timeout=True)
        captured_out, captured_err = io.StringIO(), io.StringIO()
        with mock.patch.object(process, "_load_runner", return_value=fake), \
                mock.patch.object(sys, "stdout", captured_out), \
                mock.patch.object(sys, "stderr", captured_err):
            result = process.run_process(
                ["cargo", "bench"],
                working_directory=Path("/repo"),
                deadline=process.Deadline.after(30.0),
                termination_grace_seconds=1.5,
                capture=False,
            )
        self.assertTrue(result.timed_out)
        self.assertEqual(result.returncode, process.TIMEOUT_EXIT_CODE)
        self.assertEqual(result.stdout, "case result\n")
        self.assertTrue(result.stderr.startswith("last case\n"))
        self.assertIn("timed out", result.stderr)
        self.assertEqual(captured_out.getvalue(), result.stdout)
        self.assertEqual(captured_err.getvalue(), result.stderr)

    def test_a_past_deadline_never_launches(self) -> None:
        expired = process.Deadline(time.monotonic() - 1.0)
        with mock.patch.object(process, "_load_runner") as loader:
            with self.assertRaises(process.ProcessDeadlineError):
                process.run_process(
                    ["cargo", "bench"],
                    working_directory=Path("."),
                    deadline=expired,
                    termination_grace_seconds=1.0,
                    capture=True,
                )
            loader.assert_not_called()

    def test_uncaptured_output_reaches_the_callers_streams(self) -> None:
        fake = FakeRunner(returncode=0)
        captured_out, captured_err = io.StringIO(), io.StringIO()
        with mock.patch.object(process, "_load_runner", return_value=fake), \
                mock.patch.object(sys, "stdout", captured_out), \
                mock.patch.object(sys, "stderr", captured_err):
            process.run_process(
                ["cargo", "bench"],
                working_directory=Path("."),
                deadline=process.Deadline.after(30.0),
                termination_grace_seconds=1.0,
                capture=False,
            )
        self.assertEqual(captured_out.getvalue(), "out")
        self.assertEqual(captured_err.getvalue(), "err")

    def test_replay_replaces_characters_the_terminal_cannot_encode(self) -> None:
        sink = io.BytesIO()
        destination = io.TextIOWrapper(sink, encoding="ascii")
        process._replay(destination, "1.0 µs → 0.5 µs")
        self.assertEqual(sink.getvalue(), b"1.0 ?s ? 0.5 ?s")


class SuiteDeadlineTests(unittest.TestCase):
    def test_an_exhausted_suite_refuses_new_work(self) -> None:
        suite = process.Deadline.after(0.0)
        with self.assertRaises(process.ProcessDeadlineError):
            process.operation_deadline(suite, 10.0)

    def test_an_operation_never_outlives_its_suite(self) -> None:
        suite = process.Deadline.after(5.0)
        operation = process.operation_deadline(suite, 60.0)
        self.assertLessEqual(operation.ends_at, suite.ends_at)


if __name__ == "__main__":
    unittest.main()

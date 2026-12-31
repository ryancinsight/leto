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
from benchlib import qr_q_role as role  # noqa: E402
from benchlib.process import ProcessResult  # noqa: E402


class RunnerTests(unittest.TestCase):
    def test_timeout_preserves_separate_streams(self):
        result = ProcessResult(124, "last case", "deadline", True)
        with patch.object(role, "run_process", return_value=result):
            with self.assertRaisesRegex(RuntimeError, "timeout=True[\\s\\S]*last case[\\s\\S]*deadline"):
                role.invoke(["cargo", "test"], Path("."))

    def test_role_cannot_accept_timing_from_stderr(self):
        result = ProcessResult(0, "elapsed_ns=123", "unexpected", False)
        with patch.object(role, "run_process", return_value=result):
            with self.assertRaisesRegex(RuntimeError, "unexpected role stderr"):
                role.invoke_role(Path("role"), [], Path("."))

    def test_post_capture_report_retains_both_tails_and_counts(self):
        result = ProcessResult(0, "abcdef", "1234567", False)
        with patch.object(role, "run_process", return_value=result), patch.object(role, "MAX_CAPTURE_CHARS", 4):
            with self.assertRaisesRegex(
                RuntimeError,
                r"stdout \(dropped 2 characters\)[\s\S]*cdef[\s\S]*stderr \(dropped 3 characters\)[\s\S]*4567",
            ):
                role.invoke(["cargo", "test"], Path("."))


    def test_exact_test_rejects_zero_execution(self):
        outputs = ["module::selected: test\n", "test result: ok. 0 passed; 0 failed; 0 ignored;"]
        with patch.object(role, "invoke", side_effect=outputs) as command:
            with self.assertRaisesRegex(AssertionError, "did not execute exactly one"):
                role.exact_test(Path("."), ["--lib"], "selected", True, {"CARGO_BUILD_TARGET": "x86_64-unknown-linux-gnu"})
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
                with patch.object(role, "invoke", side_effect=["module::selected: test\n", report]) as command:
                    role.exact_test(Path("."), ["--lib"], "selected", True, {"CARGO_BUILD_TARGET": "x86_64-unknown-linux-gnu"})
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
                    role.require_one_test(report, "module::selected")

    def test_toolchain_demands_actual_exact_release(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            compiler = root / "rustc"
            compiler.touch()
            with patch.object(role, "invoke", side_effect=[
                str(compiler), "release: 1.96.0", "cargo 1.97.0 (hash)",
            ]):
                with self.assertRaisesRegex(AssertionError, "actual toolchain mismatch"):
                    role.toolchain(root)
            with patch.object(role, "invoke", side_effect=[
                str(compiler), "release: 1.97.0\nhost: aarch64-apple-darwin", "cargo 1.97.0 (hash)",
            ]), patch.object(role.platform, "machine", return_value="arm64"), \
                 patch.object(role.platform, "system", return_value="Darwin"):
                env, _, _ = role.toolchain(root)
            self.assertEqual(env["RUSTC"], str(compiler))
            self.assertEqual(env["RUSTC_WRAPPER"], "")
            self.assertEqual(env["RUSTC_WORKSPACE_WRAPPER"], "")
            self.assertEqual(env["CARGO_BUILD_TARGET"], "aarch64-apple-darwin")

    def test_native_target_rejects_mac_cross_compile(self):
        with self.assertRaisesRegex(AssertionError, "not the runner's native target"):
            role.native_host("host: x86_64-apple-darwin", "arm64", "Darwin")
        self.assertEqual(role.native_host("host: x86_64-pc-windows-msvc", "AMD64", "Windows"),
                         "x86_64-pc-windows-msvc")
        with self.assertRaises(AssertionError):
            role.native_host("host: aarch64-apple-darwin\nhost: x86_64-apple-darwin", "arm64", "Darwin")


class ProfileIdentityTests(unittest.TestCase):
    def test_test_profile_overrides_and_actual_artifact_identity(self):
        env = role.profile_env({"CARGO_PROFILE_TEST_OPT_LEVEL": "3"}, "test")
        self.assertEqual(env["CARGO_PROFILE_TEST_OPT_LEVEL"], "0")
        self.assertEqual(env["CARGO_PROFILE_TEST_DEBUG"], "0")
        self.assertEqual(env["CARGO_PROFILE_TEST_DEBUG_ASSERTIONS"], "true")
        self.assertEqual(env["CARGO_PROFILE_TEST_OVERFLOW_CHECKS"], "true")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            target, build_dir = root / "target", root / "build"
            host = "aarch64-apple-darwin"
            (target / host).mkdir(parents=True)
            (build_dir / host).mkdir(parents=True)
            executable = target / host / "qr_q_cost"
            library_file = build_dir / host / "libleto_ops.rlib"
            executable.write_bytes(b"example")
            library_file.write_bytes(b"library")
            profile = {"opt_level": "0", "debug_assertions": True, "overflow_checks": True,
                       "debuginfo": 0, "test": False}
            library = {"reason": "compiler-artifact", "target": {"name": "leto_ops", "kind": ["lib"]},
                       "manifest_path": str(root / "crates/leto-ops/Cargo.toml"),
                       "features": list(role.HEPH_FEATURES), "profile": dict(profile), "executable": None,
                       "fresh": False, "filenames": [str(library_file)]}
            example = {**library, "target": {"name": "qr_q_cost", "kind": ["example"]},
                       "profile": {**profile, "test": True}, "executable": str(executable),
                       "filenames": [str(executable)]}
            wire = lambda rows: "\n".join(json.dumps(row) for row in rows)
            parse = lambda rows: role.role_artifacts(wire(rows), root, target, build_dir, "test", host)
            binary, actual, provenance = parse([library, example])
            self.assertEqual(binary, executable.resolve())
            self.assertEqual(len(actual), 2)
            self.assertEqual(len(provenance), 2)
            null_debug = {**library, "profile": {**profile, "debuginfo": None}}
            parse([null_debug, example])
            for wrong in (False, True, "0", 2):
                with self.subTest(wrong=wrong), self.assertRaisesRegex(AssertionError, "unexpected test-profile debuginfo"):
                    parse([{**library, "profile": {**profile, "debuginfo": wrong}}, example])
            missing_debug = dict(profile)
            del missing_debug["debuginfo"]
            with self.assertRaisesRegex(AssertionError, "unexpected test-profile debuginfo"):
                parse([{**library, "profile": missing_debug}, example])
            with self.assertRaisesRegex(AssertionError, "wrong actual test artifact profile"):
                parse([library, {**example, "profile": {**profile, "test": True, "opt_level": "3"}}])
            with self.assertRaisesRegex(AssertionError, "wrong actual test artifact profile"):
                parse([{**library, "profile": {**profile, "overflow_checks": 1}}, example])
            with self.assertRaisesRegex(AssertionError, "unexpected Hephaestus-direct features"):
                parse([library, {**example, "features": [*role.HEPH_FEATURES, "parallel"]}])
            with self.assertRaisesRegex(AssertionError, "missing or ambiguous"):
                parse([library, example, example])
            with self.assertRaisesRegex(AssertionError, "not built fresh"):
                parse([{**library, "fresh": True}, example])
            with self.assertRaisesRegex(AssertionError, "not built fresh"):
                parse([library, {key: value for key, value in example.items() if key != "fresh"}])
            outside = root / "outside.rlib"
            outside.touch()
            with self.assertRaisesRegex(AssertionError, "outside dedicated role roots"):
                parse([{**library, "filenames": [str(outside)]}, example])
            with self.assertRaisesRegex(AssertionError, "outside dedicated role roots"):
                parse([library, {**example, "executable": str(outside)}])
            wrong_target = target / "x86_64-apple-darwin" / "qr_q_cost"
            wrong_target.parent.mkdir()
            wrong_target.touch()
            with self.assertRaisesRegex(AssertionError, "outside dedicated role roots"):
                parse([library, {**example, "executable": str(wrong_target), "filenames": [str(wrong_target)]}])
            with self.assertRaisesRegex(AssertionError, "native role executable absent"):
                parse([library, {**example, "filenames": [str(library_file)]}])
            seen = set()
            provider = next(row for row in provenance if row["name"] == "leto_ops")
            role.require_unshared_artifacts([provider], seen)
            other_role = root / "other-role" / host
            other_role.mkdir(parents=True)
            alias = other_role / "alias.rlib"
            os.link(library_file, alias)
            shared = [{"name": "leto_ops", "files": [role.artifact_file(str(alias), (other_role,))]}]
            # Different role directory, different path, same actual provider file.
            with self.assertRaisesRegex(AssertionError, "share file identity"):
                role.require_unshared_artifacts(shared, seen)
            library_file.write_bytes(b"tampered")
            with self.assertRaisesRegex(AssertionError, "artifact changed"):
                role.require_unshared_artifacts(provenance, set())

    def test_role_directories_bind_and_verify_actual_metadata(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            target, build_dir = root / "target", root / "build"
            env = {"CARGO_BUILD_BUILD_DIR": "/foreign", "CARGO_TARGET_DIR": "/other"}
            metadata = {"workspace_root": str(root), "target_directory": str(target),
                        "build_directory": str(build_dir)}
            with patch.object(role, "invoke", return_value=json.dumps(metadata)) as command:
                effective = role.role_directories(root, target, build_dir, env, "1.95.0")
            self.assertEqual(effective["CARGO_BUILD_BUILD_DIR"], str(build_dir.resolve()))
            self.assertEqual(effective["CARGO_TARGET_DIR"], str(target.resolve()))
            self.assertIn("+1.95.0", command.call_args.args[0])
            with self.assertRaises(FileExistsError):
                role.role_directories(root, target, build_dir, env, "1.95.0")
            other_target, other_build = root / "other-target", root / "other-build"
            # Cargo reports the original foreign build root despite explicit bind.
            with patch.object(role, "invoke", return_value=json.dumps({
                "workspace_root": str(root), "target_directory": str(other_target),
                "build_directory": str(build_dir),
            })):
                with self.assertRaisesRegex(AssertionError, "metadata build_directory"):
                    role.role_directories(root, other_target, other_build, env, "1.95.0")



    def test_actual_test_harness_requires_exact_role_and_one_elapsed_record(self):
        summary = ("test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; "
                   "0 filtered out; finished in 0.01s")
        report = ("running 1 test\ntest qr_q_cost_test_role ... ok\n"
                  "successes:\n---- qr_q_cost_test_role stdout ----\n"
                  f"elapsed_ns=7000000\n{summary}\n")
        args = ["sample", "63", "5", "/fixture", "64"]
        with patch.object(role, "invoke", return_value=report) as command:
            self.assertEqual(role.invoke_role(Path("role"), args, Path("."), "test"),
                             "elapsed_ns=7000000")
        call = command.call_args
        self.assertIn("qr_q_cost_test_role", call.args[0])
        self.assertEqual(call.args[2]["QR_Q_ROLE_FACTOR"], "/fixture")
        self.assertEqual(call.args[2]["QR_Q_ROLE_OUTPUT_OR_REPEAT"], "64")
        self.assertTrue(call.kwargs["quiet_stderr"])
        for bad in (report.replace("elapsed_ns=7000000", "elapsed_ns=7\nelapsed_ns=8"),
                    report.replace("qr_q_cost_test_role ... ok", "different ... ok"),
                    report.replace("elapsed_ns=7000000", "trace: elapsed_ns=7000000")):
            with self.subTest(bad=bad), patch.object(role, "invoke", return_value=bad):
                with self.assertRaises(AssertionError):
                    role.invoke_role(Path("role"), args, Path("."), "test")
        with patch.object(role, "invoke", return_value=report):
            with self.assertRaisesRegex(AssertionError, "non-sample"):
                role.invoke_role(Path("role"), ["verify", "63", "5", "/fixture", "/out"],
                               Path("."), "test")


class HarnessOwnershipTests(unittest.TestCase):
    def test_preexisting_file_is_never_removed(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            example = root / role.EXAMPLE
            example.parent.mkdir(parents=True)
            example.write_bytes(b"owner")
            with self.assertRaises(FileExistsError):
                role.build(root, root / "target", b"candidate", {})
            self.assertEqual(example.read_bytes(), b"owner")

    def test_dangling_symlink_is_never_followed_or_removed(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            example = root / role.EXAMPLE
            example.parent.mkdir(parents=True)
            missing = root / "missing"
            try:
                example.symlink_to(missing)
            except OSError as error:
                self.skipTest(f"host does not support symlink creation: {error}")
            with self.assertRaises(FileExistsError):
                role.build(root, root / "target", b"candidate", {})
            self.assertTrue(example.is_symlink())
            self.assertFalse(missing.exists())

    def test_failed_build_removes_only_its_own_harness(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            example = root / role.EXAMPLE
            example.parent.mkdir(parents=True)
            with patch.object(role, "invoke", side_effect=RuntimeError("build failed")):
                with self.assertRaisesRegex(RuntimeError, "build failed"):
                    role.build(root, root / "target", b"candidate", {})
            self.assertFalse(example.exists())

    def test_replaced_harness_is_not_deleted(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            example = root / role.EXAMPLE
            example.parent.mkdir(parents=True)

            def replace(*args, **kwargs):
                replacement = root / "replacement"
                replacement.write_bytes(b"owner")
                replacement.replace(example)
                raise RuntimeError("build failed")

            with patch.object(role, "invoke", side_effect=replace):
                with self.assertRaisesRegex(AssertionError, "refusing to remove replacement"):
                    role.build(root, root / "target", b"candidate", {})
            self.assertEqual(example.read_bytes(), b"owner")


class HistoricalScopeTests(unittest.TestCase):
    def test_external_graph_digest_separates_version_only_workspace_edits(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "Cargo.lock"
            text = (
                'version = 4\n[[package]]\nname = "leto-ops"\nversion = "0.65.0"\n'
                'dependencies = ["external"]\n[[package]]\nname = "external"\nversion = "1.0.0"\n'
                'source = "registry+https://github.com/rust-lang/crates.io-index"\nchecksum = "a"\n'
            )
            path.write_text(text)
            old = qr.lock_graph(path)
            path.write_text(text.replace("0.65.0", "0.65.1"))
            version_only = qr.lock_graph(path)
            self.assertEqual(old["external_graph_sha256"], version_only["external_graph_sha256"])
            self.assertNotEqual(old["workspace_lock_entries"], version_only["workspace_lock_entries"])
            path.write_text(text.replace("1.0.0", "1.1.0"))
            self.assertNotEqual(old["external_graph_sha256"], qr.lock_graph(path)["external_graph_sha256"])

    def test_manifest_drift_refuses_historical_comparison_before_build(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            old, new = root / "old", root / "new"
            old.mkdir()
            new.mkdir()
            for checkout in (old, new):
                (checkout / "Cargo.lock").write_bytes(b"same lock")
            (old / "Cargo.toml").write_bytes(b"old version")
            (new / "Cargo.toml").write_bytes(b"new version")
            with patch.dict("os.environ", {"GITHUB_SHA": "new-sha"}), \
                 patch.object(qr, "checkout_sha", side_effect=[qr.BASELINE, "new-sha"]), \
                 patch.object(qr, "build") as build:
                with self.assertRaisesRegex(AssertionError, "different build input: Cargo.toml"):
                    qr.compare(new, old, root)
            build.assert_not_called()

    def assert_gate(self, workflow, *, historical):
        matrix = workflow.split("  qr-q-qualification:", 1)[1].split("\n  verify:", 1)[0]
        gate = workflow.split("\n  verify:", 1)[1].split("\n  python-wheel:", 1)[0]
        self.assertIn("verify_qr_q.py correctness", matrix)
        self.assertIn("needs: qr-q-qualification", gate)
        self.assertIn("if: always()", gate)
        self.assertIn("needs.qr-q-qualification.result != 'success'", gate)
        self.assertIn("run: exit 1", gate)
        if historical:
            self.assertIn(qr.BASELINE, matrix)
            self.assertIn("verify_qr_q.py compare", matrix)
            self.assertIn("toolchain: 1.95.0", matrix)
            self.assertIn("explicitly disarm it before a release bump", matrix)
        else:
            self.assertNotIn(qr.BASELINE, matrix)
            self.assertNotIn("verify_qr_q.py compare", matrix)
            self.assertNotIn("path: old-q", matrix)
            self.assertNotIn("toolchain: 1.95.0", matrix)

    def test_temporary_route_does_not_bypass_permanent_gate(self):
        workflow = (SCRIPTS.parent / ".github/workflows/ci.yml").read_text()
        self.assert_gate(workflow, historical=True)

    def test_disarm_removes_historical_route_but_preserves_permanent_gate(self):
        workflow = (SCRIPTS.parent / ".github/workflows/ci.yml").read_text()
        start = workflow.index("      # TEMPORARY exact historical comparison")
        end = workflow.index("\n  verify:", start)
        disarmed = workflow[:start] + workflow[end:]
        self.assert_gate(disarmed, historical=False)
        with self.assertRaises(AssertionError):
            self.assert_gate(workflow, historical=False)
        with self.assertRaises(AssertionError):
            self.assert_gate(disarmed.replace("verify_qr_q.py correctness", "echo skipped"), historical=False)
        with self.assertRaises(AssertionError):
            self.assert_gate(disarmed.replace("if: always()", "if: success()"), historical=False)

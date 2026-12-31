"""Native Q qualification and temporary exact-revision Q-only comparison."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import stat
import sys
import tempfile
import tomllib

# Imports must not create untracked bytecode inside the exact role checkout.
sys.dont_write_bytecode = True
from benchlib.process import ATLAS_PIN, Deadline, operation_deadline, run_process  # noqa: E402

BASELINE = "8f97cd9f9723a6557b300f6febbb9ae85d69121a"
TOOLCHAIN = "1.97.0"
CARGO = ["cargo", f"+{TOOLCHAIN}"]
HEPH_TOOLCHAIN = "1.95.0"
HEPH_FEATURES = ("std", "mnemosyne-memory", "topology")
PROFILES = ("release", "test")
SUITE = Deadline.after(75 * 60)
MAX_CAPTURE_CHARS = 2_000_000

HARNESS = Path("scripts/bench/qr_q_cost.rs")
EXAMPLE = Path("crates/leto-ops/examples/qr_q_cost.rs")
SHAPES = ((63, 5, 2048), (64, 5, 2048), (65, 5, 2048), (70, 35, 512), (2048, 129, 1))
TEST_REPEATS = (64, 64, 64, 32, 1)


def digest(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def bound_report(stream: str) -> tuple[str, int]:
    # The shared provider owns file-backed capture and process-tree retirement.
    # This limit is *after* capture; it is not a provider-side disk/heap bound.
    dropped = max(0, len(stream) - MAX_CAPTURE_CHARS)
    return stream[dropped:], dropped


def invoke(cmd: list[str], cwd: Path, env: dict[str, str] | None = None,
           *, quiet_stderr: bool = False, ceiling_seconds: float = 1800) -> str:
    result = run_process(
        cmd, working_directory=cwd, deadline=operation_deadline(SUITE, ceiling_seconds),
        termination_grace_seconds=10, capture=True, env=env,
    )
    # Bound both report streams separately even if the child timed out.
    stdout, stdout_dropped = bound_report(result.stdout)
    stderr, stderr_dropped = bound_report(result.stderr)
    if result.timed_out or result.returncode or stdout_dropped or stderr_dropped:
        raise RuntimeError(f"{cmd!r} failed (exit={result.returncode}, timeout={result.timed_out})\n"
                           f"stdout (dropped {stdout_dropped} characters):\n{stdout}\n"
                           f"stderr (dropped {stderr_dropped} characters):\n{stderr}")
    if stderr:
        if quiet_stderr:
            raise RuntimeError(f"unexpected role stderr: {stderr}")
        print(stderr, file=sys.stderr, flush=True)
    return stdout


def native_host(rustc: str, machine: str, system: str) -> str:
    hosts = [line.removeprefix("host: ") for line in rustc.splitlines() if line.startswith("host: ")]
    arch = {"x86_64": "x86_64", "amd64": "x86_64", "arm64": "aarch64",
            "aarch64": "aarch64"}.get(machine.lower())
    suffix = {"Linux": "unknown-linux-gnu", "Darwin": "apple-darwin",
              "Windows": "pc-windows-msvc"}.get(system)
    if arch is None or suffix is None or hosts != [f"{arch}-{suffix}"]:
        raise AssertionError(f"compiler host is not the runner's native target: {hosts}, {machine}, {system}")
    return hosts[0]


def toolchain(root: Path, channel: str = TOOLCHAIN) -> tuple[dict[str, str], str, str]:
    compiler = Path(invoke(["rustup", "which", "--toolchain", channel, "rustc"], root).strip())
    if not compiler.is_absolute() or not compiler.is_file():
        raise AssertionError("rustup did not resolve an installed absolute compiler")
    rustc = invoke([str(compiler), "-Vv"], root).strip()
    cargo = invoke(["cargo", f"+{channel}", "-V"], root).strip()
    if (f"release: {channel}" not in rustc.splitlines()
            or not cargo.startswith(f"cargo {channel} ")):
        raise AssertionError(f"actual toolchain mismatch: rustc={rustc!r} cargo={cargo!r}")
    host = native_host(rustc, platform.machine(), platform.system())
    # Bind Cargo to the verified native compiler/target, with no inherited wrappers.
    # Other CI build settings remain common to both exact role checkouts.
    env = {**os.environ, "RUSTC": str(compiler), "RUSTC_WRAPPER": "",
           "RUSTC_WORKSPACE_WRAPPER": "", "CARGO_INCREMENTAL": "0", "CARGO_TERM_COLOR": "never",
           "CARGO_BUILD_TARGET": host}
    return env, rustc, cargo


def checkout_sha(path: Path) -> str:
    status = invoke(["git", "status", "--porcelain=v1", "--untracked-files=all"], path)
    if status.strip():
        raise AssertionError(f"checkout not clean: {path}\n{status}")
    return invoke(["git", "rev-parse", "HEAD"], path).strip()


def require_one_test(output: str, selected: str) -> None:
    # Pretty libtest output with --show-output puts successful-test output
    # after the actual test status. Reject any ambiguous duplicate control
    # lines, even in captured diagnostics, rather than accepting a substring.
    lines = [line for line in output.splitlines() if line.strip()]
    runs = [i for i, line in enumerate(lines) if re.fullmatch(r"running [0-9]+ tests?", line)]
    statuses = [i for i, line in enumerate(lines)
                if re.fullmatch(r"test .+ \.\.\. (?:ok|FAILED|ignored(?:, .*)?)", line)]
    summaries = [i for i, line in enumerate(lines) if line.startswith("test result:")]
    summary = (r"test result: ok\. 1 passed; 0 failed; 0 ignored; 0 measured; "
               r"[0-9]+ filtered out; finished in [0-9]+(?:\.[0-9]+)?s")
    if not (
        len(runs) == len(statuses) == len(summaries) == 1
        and statuses[0] == runs[0] + 1
        and summaries[0] == len(lines) - 1 > statuses[0]
        and lines[runs[0]] == "running 1 test"
        and lines[statuses[0]] == f"test {selected} ... ok"
        and re.fullmatch(summary, lines[summaries[0]])
    ):
        raise AssertionError(f"did not execute exactly one successful test: {selected}")


def exact_test(root: Path, target: list[str], suffix: str, ignored: bool,
               env: dict[str, str]) -> None:
    args = [*CARGO, "test", "--color", "never", "--locked", "--release",
            "--target", env["CARGO_BUILD_TARGET"], "-p", "leto-ops", *target]
    listed = invoke([*args, "--", "--list"], root, env)
    names = [line.removesuffix(": test") for line in listed.splitlines() if line.endswith(": test")]
    selected = [name for name in names if name == suffix or name.endswith("::" + suffix)]
    if len(selected) != 1:
        raise AssertionError(f"{suffix}: expected exactly one real test; got {selected}")
    flags = ["--ignored"] if ignored else []
    output = invoke([*args, "--", "--exact", selected[0], *flags, "--show-output",
                     "--format", "pretty", "--color", "never", "--test-threads=1"], root, env)
    print(output)
    require_one_test(output, selected[0])


def correctness(root: Path) -> None:
    env, rustc, cargo = toolchain(root)
    print(json.dumps({"kind": "qr-q-correctness-toolchain", "rustc": rustc, "cargo": cargo,
                      "compiler": env["RUSTC"], "compiler_sha256": digest(Path(env["RUSTC"])),
                      "atlas_runner": ATLAS_PIN, "candidate": os.environ["GITHUB_SHA"],
                      "lock_sha256": digest(root / "Cargo.lock"),
                      "run_id": os.environ["GITHUB_RUN_ID"], "run_attempt": os.environ["GITHUB_RUN_ATTEMPT"],
                      "runner_os": os.environ["RUNNER_OS"], "machine": platform.machine(),
                      "native_target": env["CARGO_BUILD_TARGET"]},
                     sort_keys=True), flush=True)
    for name, ignored in (
        ("q_tile_preserves_f32_and_f64_column_order", False),
        ("q_tile_preserves_reduced_precision_column_order", False),
        ("factored_q_reconstructs_and_is_orthogonal_at_tile_boundaries", False),
        ("factored_q_large_target_reconstruction_and_projected_orthogonality", True),
    ):
        exact_test(root, ["--lib"], name, ignored, env)
    for name, ignored in (
        ("q_tile_adds_no_allocation_calls_at_tile_boundaries", False),
        ("q_tile_large_target_adds_no_allocation_calls", True),
    ):
        exact_test(root, ["--test", "complex_transpose_allocations"], name, ignored, env)


def profile_env(env: dict[str, str], profile: str) -> dict[str, str]:
    settings = dict(env)
    if profile == "test":
        # Match the existing Hephaestus default nextest optimization profile.
        # Its Linux linker flag and adapter are not part of this CPU-only
        # comparison; the consumer's actual default gate remains mandatory.
        settings.update({
            "CARGO_PROFILE_TEST_OPT_LEVEL": "0", "CARGO_PROFILE_TEST_DEBUG": "0",
            "CARGO_PROFILE_TEST_DEBUG_ASSERTIONS": "true",
            "CARGO_PROFILE_TEST_OVERFLOW_CHECKS": "true",
            "CARGO_PROFILE_TEST_INCREMENTAL": "false",
        })
    return settings


def artifact_file(name: str, roots: tuple[Path, ...]) -> dict:
    path = Path(name)
    if not path.is_absolute():
        raise AssertionError(f"artifact path is not absolute: {path}")
    resolved = path.resolve(strict=True)
    if not any(resolved.is_relative_to(root.resolve()) for root in roots):
        raise AssertionError(f"artifact outside dedicated role roots: {resolved}")
    info = resolved.stat()
    if stat.S_ISDIR(info.st_mode):
        # Cargo may list a platform debug bundle alongside an executable.
        # Record its confined path without claiming directory content identity.
        return {"path": str(resolved), "kind": "directory"}
    if not stat.S_ISREG(info.st_mode) or info.st_ino == 0:
        raise AssertionError(f"artifact lacks regular-file identity: {resolved}")
    return {"path": str(resolved), "kind": "file", "sha256": digest(resolved),
            "bytes": info.st_size, "device": info.st_dev, "inode": info.st_ino}


def role_directories(root: Path, target: Path, build_dir: Path,
                     env: dict[str, str], channel: str) -> dict[str, str]:
    # Fresh non-nested roots prevent Cargo from inheriting artifacts under
    # CARGO_BUILD_BUILD_DIR or sharing a build directory across measured roles.
    if target.resolve() == build_dir.resolve() or target.resolve().is_relative_to(build_dir.resolve()) or build_dir.resolve().is_relative_to(target.resolve()):
        raise AssertionError("role target and build roots must be distinct")
    target.mkdir()
    build_dir.mkdir()
    settings = {**env, "CARGO_TARGET_DIR": str(target.resolve()),
                "CARGO_BUILD_TARGET_DIR": str(target.resolve()),
                "CARGO_BUILD_BUILD_DIR": str(build_dir.resolve())}
    metadata = json.loads(invoke(["cargo", f"+{channel}", "metadata", "--locked",
                                  "--no-deps", "--format-version", "1"], root, settings))
    for field, expected in (("workspace_root", root), ("target_directory", target),
                            ("build_directory", build_dir)):
        if Path(metadata[field]).resolve() != expected.resolve():
            raise AssertionError(f"Cargo metadata {field} does not match exact role root")
    print(json.dumps({"kind": "qr-q-role-directories", "toolchain": channel,
                      "workspace": str(root.resolve()), "target": str(target.resolve()),
                      "build": str(build_dir.resolve())}, sort_keys=True), flush=True)
    return settings


def role_artifacts(output: str, root: Path, target: Path, build_dir: Path,
                   profile: str, host: str) -> tuple[Path, list[dict], list[dict]]:
    records = []
    for line in output.splitlines():
        if not line.strip():
            continue
        message = json.loads(line)
        if message["reason"] == "compiler-artifact":
            kind = message["target"]["kind"]
            name = message["target"]["name"]
            if (name == "qr_q_cost" and "example" in kind
                    or name == "leto_ops" and "lib" in kind):
                records.append(message)
    if sorted(record["target"]["name"] for record in records) != ["leto_ops", "qr_q_cost"]:
        raise AssertionError("missing or ambiguous exact example/provider compiler-artifact")
    for record in records:
        if record.get("fresh") is not False:
            raise AssertionError("role compiler-artifact was not built fresh")
        if Path(record["manifest_path"]).resolve() != (root / "crates/leto-ops/Cargo.toml").resolve():
            raise AssertionError("compiler artifact not from the exact role's workspace package")
        actual = record["profile"]
        release = profile == "release"
        expected = {"opt_level": "3" if release else "0",
                    "debug_assertions": not release, "overflow_checks": not release,
                    "test": not release and record["target"]["name"] == "qr_q_cost"}
        if any(type(actual.get(key)) is not type(value) or actual[key] != value
               for key, value in expected.items()):
            raise AssertionError(f"wrong actual {profile} artifact profile: {actual}")
        if not release and (
            "debuginfo" not in actual or not (
                actual["debuginfo"] is None
                or type(actual["debuginfo"]) is int and actual["debuginfo"] == 0)
        ):
            raise AssertionError(f"unexpected test-profile debuginfo: {actual}")
        if not release and set(HEPH_FEATURES) != set(record["features"]):
            raise AssertionError(f"unexpected Hephaestus-direct features: {record['features']}")
    provenance = []
    binary = None
    for record in records:
        name = record["target"]["name"]
        files = [artifact_file(path, (target / host, build_dir / host)) for path in record["filenames"]]
        if not files:
            raise AssertionError(f"compiler-artifact filenames absent: {name}")
        if name == "leto_ops" and not any(
            row["kind"] == "file" and Path(row["path"]).suffix == ".rlib" for row in files
        ):
            raise AssertionError("provider compiler-artifact does not include a role-local rlib")
        if name == "qr_q_cost":
            executable = artifact_file(record["executable"], (target / host, build_dir / host))
            binary = Path(executable["path"])
            if executable["kind"] != "file" or executable not in files:
                raise AssertionError("native role executable absent from compiler-artifact filenames")
        provenance.append({"name": name, "files": files})
    if binary is None:
        raise AssertionError("native role executable missing")
    descriptors = [{"name": record["target"]["name"], "profile": record["profile"],
                    "features": sorted(record["features"])} for record in records]
    return binary, sorted(descriptors, key=lambda row: row["name"]), sorted(provenance, key=lambda row: row["name"])


def require_unshared_artifacts(provenance: list[dict], seen: set[tuple[int, int]]) -> None:
    identities = set()
    for artifact in provenance:
        for row in artifact["files"]:
            if row["kind"] != "file":
                continue
            path = Path(row["path"])
            current = path.stat()
            identity = (row["device"], row["inode"])
            if ((current.st_dev, current.st_ino) != identity or current.st_size != row["bytes"]
                    or digest(path) != row["sha256"]):
                raise AssertionError(f"role artifact changed since build: {path}")
            identities.add(identity)
    if not identities or identities & seen:
        raise AssertionError("role artifacts share file identity with a previous role")
    seen.update(identities)


def build(root: Path, target: Path, harness: bytes, env: dict[str, str],
          profile: str = "release") -> tuple[Path, list[dict], list[dict]]:
    example = root / EXAMPLE
    # Exclusive creation also rejects an existing dangling symlink. Only
    # remove a file whose identity is still the one created by this invocation.
    output = example.open("xb")
    owned = os.fstat(output.fileno())
    try:
        with output:
            output.write(harness)
            output.flush()
        channel = TOOLCHAIN if profile == "release" else HEPH_TOOLCHAIN
        features = [] if profile == "release" else [
            "--no-default-features", "--features", ",".join(HEPH_FEATURES)]
        build_dir = target.with_name(f"{target.name}-build")
        settings = role_directories(root, target, build_dir, profile_env(env, profile), channel)
        result = invoke(
            ["cargo", f"+{channel}", *(["build", "--release"] if profile == "release"
                                       else ["test", "--no-run"]),
             "--color", "never", "--locked", "--target-dir", str(target),
             "--target", settings["CARGO_BUILD_TARGET"], "-p", "leto-ops", "--example", "qr_q_cost", *features,
             "--message-format=json-render-diagnostics"], root, settings)
        if example.read_bytes() != harness:
            raise AssertionError("role harness changed during build")
        # Rendered compiler diagnostics remain in the actual hosted log.
        print(result, flush=True)
        return role_artifacts(result, root, target, build_dir, profile, settings["CARGO_BUILD_TARGET"])
    finally:
        remove_owned(example, owned)


def remove_owned(path: Path, owned: os.stat_result) -> None:
    present = path.lstat()
    if not stat.S_ISREG(present.st_mode) or not os.path.samestat(owned, present):
        raise AssertionError(f"refusing to remove replacement harness: {path}")
    path.unlink()


def invoke_role(binary: Path, args: list[str], workspace: Path, profile: str = "release") -> str:
    if profile == "release":
        return invoke([str(binary), *args], workspace, quiet_stderr=True, ceiling_seconds=180)
    # Actual Cargo test-profile example binary has a libtest harness. Execute
    # the one exact role test and take its sole elapsed record from stdout.
    names = ("MODE", "ROWS", "COLS", "FACTOR", "OUTPUT_OR_REPEAT")
    env = {**os.environ, **{f"QR_Q_ROLE_{k}": v for k, v in zip(names, args, strict=True)}}
    selected = "qr_q_cost_test_role"
    output = invoke([str(binary), "--exact", selected, "--show-output", "--format", "pretty",
                     "--color", "never", "--test-threads=1"], workspace, env,
                    quiet_stderr=True, ceiling_seconds=180)
    require_one_test(output, selected)
    elapsed = [line for line in output.splitlines() if line.startswith("elapsed_ns=")]
    if args[0] == "sample":
        if len(elapsed) != 1 or not re.fullmatch(r"elapsed_ns=[1-9][0-9]*", elapsed[0]):
            raise AssertionError("test-profile role lacks one exact elapsed record")
        return elapsed[0]
    if elapsed:
        raise AssertionError("non-sample test-profile role emitted a timing")
    return ""


if __name__ == "__main__":
    raise SystemExit("QR qualification prerequisites incomplete: CLI not active")

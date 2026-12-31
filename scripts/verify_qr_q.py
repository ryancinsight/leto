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


if __name__ == "__main__":
    raise SystemExit("QR qualification prerequisites incomplete: CLI not active")

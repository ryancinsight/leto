"""Native Q qualification and temporary exact-revision Q-only comparison."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import sys
import tempfile
import tomllib

# Imports must not create untracked bytecode inside the exact role checkout.
sys.dont_write_bytecode = True
from benchlib.process import ATLAS_PIN  # noqa: E402
from benchlib.qr_q_role import (  # noqa: E402
    HEPH_TOOLCHAIN,
    TOOLCHAIN,
    build,
    checkout_sha,
    correctness,
    digest,
    invoke,
    invoke_role,
    require_unshared_artifacts,
    toolchain,
)

BASELINE = "8f97cd9f9723a6557b300f6febbb9ae85d69121a"
PROFILES = ("release", "test")
HARNESS = Path("scripts/bench/qr_q_cost.rs")
SHAPES = ((63, 5, 2048), (64, 5, 2048), (65, 5, 2048), (70, 35, 512), (2048, 129, 1))
TEST_REPEATS = (64, 64, 64, 32, 1)


def lock_graph(path: Path) -> dict:
    with path.open("rb") as source:
        packages = tomllib.load(source)["package"]
    external = sorted((p for p in packages if "source" in p),
                      key=lambda p: (p["name"], p["version"], p["source"]))
    workspace = sorted((p for p in packages if "source" not in p), key=lambda p: p["name"])
    canonical = json.dumps(external, sort_keys=True, separators=(",", ":")).encode()
    # Keep the full immutable lock hash and explicit local outgoing edges.
    # Future version-only normalization still requires independent review.
    return {"external_packages": len(external), "external_graph_sha256": hashlib.sha256(canonical).hexdigest(),
            "workspace_lock_entries": workspace}


def compare(candidate: Path, baseline: Path, workspace: Path) -> None:
    old_sha = checkout_sha(baseline)
    new_sha = checkout_sha(candidate)
    if old_sha != BASELINE or new_sha != os.environ["GITHUB_SHA"] or old_sha == new_sha:
        raise AssertionError("baseline/candidate source identity mismatch")
    old_lock = digest(baseline / "Cargo.lock")
    new_lock = digest(candidate / "Cargo.lock")
    if old_lock != new_lock:
        raise AssertionError("historical Q comparison requires equal locked dependency graph")
    shared_build = {}
    for name in ("Cargo.toml", "crates/leto-ops/Cargo.toml", "rust-toolchain.toml", ".cargo/config.toml"):
        shared_build[name] = digest(baseline / name)
        if digest(candidate / name) != shared_build[name]:
            raise AssertionError(f"historical Q comparison has different build input: {name}")
    harness = (candidate / HARNESS).read_bytes()
    print(json.dumps({"kind": "qr-q-lock-graph", "lock_sha256": old_lock,
                      **lock_graph(candidate / "Cargo.lock")}, sort_keys=True), flush=True)
    failures: list[str] = []
    fixtures: dict[tuple[int, int], str] = {}
    seen_artifacts: set[tuple[int, int]] = set()
    for profile in PROFILES:
        failures.extend(compare_profile(
            candidate, baseline, workspace, old_sha, new_sha, old_lock, shared_build,
            harness, profile, fixtures, seen_artifacts))
    if failures:
        raise AssertionError("paired qualification failed: " + "; ".join(failures))


def compare_profile(candidate: Path, baseline: Path, workspace: Path, old_sha: str,
                    new_sha: str, lock_sha: str, shared_build: dict[str, str],
                    harness: bytes, profile: str, fixtures: dict[tuple[int, int], str],
                    seen_artifacts: set[tuple[int, int]]) -> list[str]:
    channel = TOOLCHAIN if profile == "release" else HEPH_TOOLCHAIN
    old_env, old_rustc, old_cargo = toolchain(baseline, channel)
    new_env, rustc, cargo = toolchain(candidate, channel)
    compiler_sha = digest(Path(new_env["RUSTC"]))
    if (old_rustc != rustc or old_cargo != cargo
            or old_env["CARGO_BUILD_TARGET"] != new_env["CARGO_BUILD_TARGET"]
            or digest(Path(old_env["RUSTC"])) != compiler_sha):
        raise AssertionError("role toolchains differ")
    old, old_artifacts, old_files = build(baseline, workspace / f"{profile}-old-target", harness, old_env, profile)
    new, new_artifacts, new_files = build(candidate, workspace / f"{profile}-new-target", harness, new_env, profile)
    require_unshared_artifacts(old_files, seen_artifacts)
    require_unshared_artifacts(new_files, seen_artifacts)
    if old.resolve() == new.resolve() or digest(old) == digest(new):
        raise AssertionError("distinct production binaries were not established")
    if old_artifacts != new_artifacts:
        raise AssertionError("actual role profile/features differ")
    if checkout_sha(baseline) != old_sha or checkout_sha(candidate) != new_sha:
        raise AssertionError("role checkout changed during build")
    if digest(baseline / "Cargo.lock") != lock_sha or digest(candidate / "Cargo.lock") != lock_sha:
        raise AssertionError("lock changed during role build")
    # Record exact source trees so a separately reviewed version-only bump
    # and disarm can prove the qualified production code was not changed.
    source_trees = {
        label: {path: invoke(["git", "rev-parse", f"HEAD:{path}"], root).strip()
                for path in ("crates/leto-ops/src", "crates/leto/src")}
        for label, root in (("old", baseline), ("new", candidate))
    }
    if any(not re.fullmatch(r"[0-9a-f]{40}", value)
           for paths in source_trees.values() for value in paths.values()):
        raise AssertionError("invalid role source tree identity")
    print(json.dumps({
        "kind": "qr-q-identities", "profile": profile, "baseline": old_sha, "candidate": new_sha,
        "lock_sha256": lock_sha, "harness_sha256": hashlib.sha256(harness).hexdigest(),
        "old_binary_sha256": digest(old), "new_binary_sha256": digest(new),
        "shared_build_sha256": shared_build, "rustc": rustc, "cargo": cargo,
        "compiler_sha256": compiler_sha, "compiler": new_env["RUSTC"], "atlas_runner": ATLAS_PIN,
        "actual_artifacts": new_artifacts, "source_trees": source_trees,
        "native_target": new_env["CARGO_BUILD_TARGET"],
        "old_artifact_files": old_files, "new_artifact_files": new_files,
        "platform": platform.platform(), "machine": platform.machine(),
        "run_id": os.environ["GITHUB_RUN_ID"], "run_attempt": os.environ["GITHUB_RUN_ATTEMPT"],
        "job": os.environ["GITHUB_JOB"], "runner_os": os.environ["RUNNER_OS"],
    }, sort_keys=True), flush=True)
    failures: list[str] = []
    shapes = SHAPES if profile == "release" else tuple(
        (m, n, repeat) for (m, n, _), repeat in zip(SHAPES, TEST_REPEATS, strict=True))
    for m, n, repeat in shapes:
        shape = [str(m), str(n)]
        factor = workspace / f"factor-{m}x{n}.bin"
        old_q = workspace / "old-q.bin"
        new_q = workspace / "new-q.bin"
        if profile == "release":
            invoke_role(old, ["fixture", *shape, str(factor), "-"], workspace, profile)
            fixtures[m, n] = digest(factor)
        if factor.stat().st_size != 4 * (m * n + 2 * n) or digest(factor) != fixtures[m, n]:
            raise AssertionError("invalid or changed cross-profile factor fixture")
        factor_sha = fixtures[m, n]
        for binary, q in ((old, old_q), (new, new_q)):
            invoke_role(binary, ["verify", *shape, str(factor), str(q)], workspace, profile)
            if q.stat().st_size != 4 * m * m or digest(factor) != factor_sha:
                raise AssertionError("wrong output length or changed factor")
        if digest(old_q) != digest(new_q):
            raise AssertionError(f"bitwise full-Q mismatch: {profile} {m}x{n}")
        print(json.dumps({"kind": "qr-q-parity", "profile": profile, "m": m, "n": n,
                          "factor_sha256": factor_sha, "output_sha256": digest(old_q),
                          "output_bytes": old_q.stat().st_size}, sort_keys=True), flush=True)
        old_q.unlink()
        new_q.unlink()
        ratios = []
        for index, new_first in enumerate((False, True, True, False)):
            times = {}
            for label, binary in ((("new", new), ("old", old)) if new_first else
                                  (("old", old), ("new", new))):
                raw = invoke_role(binary, ["sample", *shape, str(factor), str(repeat)], workspace, profile).strip()
                match = re.fullmatch(r"elapsed_ns=([1-9][0-9]*)", raw)
                if not match or digest(factor) != factor_sha:
                    raise AssertionError(f"invalid timing or changed factor: {raw!r}")
                times[label] = int(match[1])
                print(json.dumps({"kind": "qr-q-sample", "profile": profile, "m": m, "n": n,
                                  "pair": index, "role": label, "repeat": repeat,
                                  "factor_sha256": factor_sha, "elapsed_ns": times[label]},
                                 sort_keys=True), flush=True)
            ratio = times["new"] / times["old"]
            ratios.append(ratio)
            print(json.dumps({"kind": "qr-q-pair", "profile": profile, "m": m, "n": n,
                              "pair": index, "new_first": new_first, "repeat": repeat,
                              "old_ns": times["old"], "new_ns": times["new"], "ratio": ratio},
                             sort_keys=True), flush=True)
            if min(times.values()) < 5_000_000:
                failures.append(f"{profile} {m}x{n} pair {index} below 5ms")
        ordered = sorted(ratios)
        median = (ordered[1] + ordered[2]) * 0.5
        limit = (0.90 if profile == "release" else 0.75) if m == 2048 else 1.05
        print(json.dumps({"kind": "qr-q-median", "profile": profile, "m": m, "n": n,
                          "ratio": median, "limit": limit}, sort_keys=True), flush=True)
        if median > limit:
            failures.append(f"{profile} {m}x{n} median {median} > {limit}")
    return failures


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("correctness", "compare"))
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--baseline", type=Path)
    args = parser.parse_args()
    candidate = args.candidate.resolve()
    if checkout_sha(candidate) != os.environ["GITHUB_SHA"]:
        raise AssertionError("candidate checkout does not match CI revision")
    if args.mode == "correctness":
        if args.baseline:
            parser.error("correctness does not need historical baseline")
        correctness(candidate)
    else:
        if not args.baseline:
            parser.error("compare requires historical baseline")
        with tempfile.TemporaryDirectory(prefix="qr-q-", dir=os.environ.get("RUNNER_TEMP")) as tmp:
            compare(candidate, args.baseline.resolve(), Path(tmp))


if __name__ == "__main__":
    main()

"""Executable contract for Leto's scoped Rust release workflow."""

from __future__ import annotations

import io
import json
import tomllib
import os
import re
import subprocess
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
WORKFLOW = ROOT / ".github" / "workflows" / "rust-release.yml"
ATLAS = "https://github.com/ryancinsight/atlas.git"
COMMAND_TIMEOUT_SECONDS = 60
PENDING_REVISION = "b760c699a7191eb512db8708dab318c1c651517e"


def yaml_block(text: str, heading: str, indent: int) -> str:
    """Return one indentation-delimited YAML mapping entry."""
    lines = text.splitlines()
    marker = f"{' ' * indent}{heading}"
    start = lines.index(marker)
    end = len(lines)
    for index in range(start + 1, len(lines)):
        line = lines[index]
        stripped = line.lstrip()
        indentation = len(line) - len(stripped)
        if stripped and not stripped.startswith("#") and indentation <= indent:
            end = index
            break
    return "\n".join(lines[start:end])


def run(
    command: list[str],
    *,
    cwd: Path,
    env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    """Run one bounded command and retain complete diagnostics."""
    return subprocess.run(
        command,
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        timeout=COMMAND_TIMEOUT_SECONDS,
        check=False,
    )


class RustReleaseWorkflowTests(unittest.TestCase):
    def test_automatic_publisher_matches_public_manifests(self) -> None:
        text = WORKFLOW.read_text(encoding="utf-8")
        pending = yaml_block(text, "publish-pending:", 2)
        self.assertIn(
            f"crates-publish-pending.yml@{PENDING_REVISION}",
            pending,
        )
        self.assertIn(
            "if: github.event_name == 'push' || github.event_name == 'schedule'",
            pending,
        )
        def manifest(path: str) -> dict:
            return tomllib.loads((ROOT / path / "Cargo.toml").read_text(encoding="utf-8"))

        workspace = manifest("")["workspace"]
        # Existing 0.52 consumers pass Aequitas 0.5 lengths across the stencil API.
        if workspace["package"]["version"].startswith("0.52."):
            self.assertEqual(workspace["dependencies"]["aequitas"]["version"], "0.5.0")
        expected = {}
        for member in workspace["members"]:
            package = manifest(member)["package"]
            if package.get("publish") is False:
                continue
            version = package["version"]
            if version == {"workspace": True}:
                version = workspace["package"]["version"]
            expected[package["name"]] = version
        self.assertEqual(set(expected), {"leto", "leto-ops"})
        cohorts = re.findall(r"(?m)^      cohort-json: '(.+)'$", pending)
        self.assertEqual([json.loads(value) for value in cohorts], [expected])
        self.assertIn("semver-baseline-source: locked-registry", pending)

        manual = yaml_block(text, "publish:", 2)
        self.assertIn("github.event_name == 'workflow_dispatch'", manual)
        self.assertIn("startsWith(github.event.release.tag_name, 'crate-')", manual)
        self.assertNotIn("cohort-json", manual)

    def test_public_readmes_are_local_and_portable(self) -> None:
        metadata = run(
            ["cargo", "metadata", "--locked", "--no-deps", "--format-version", "1"],
            cwd=ROOT,
        )
        self.assertEqual(metadata.returncode, 0, metadata.stderr)
        packages = json.loads(metadata.stdout)["packages"]
        public = {p["name"]: p for p in packages if p["publish"] != []}
        self.assertEqual(set(public), {"leto", "leto-ops"})
        for name, package in public.items():
            directory = Path(package["manifest_path"]).parent
            readme = directory / "README.md"
            with self.subTest(package=name):
                self.assertEqual((directory / package["readme"]).resolve(), readme)
            # Inline Markdown links must work when the archive is unpacked
            # without its parent workspace. Check repository targets locally.
            source = readme.read_text(encoding="utf-8")
            prefix = package["repository"].removesuffix(".git") + "/blob/main/"
            for link in re.findall(r"\]\(([^)]+)\)", source):
                with self.subTest(package=name, link=link):
                    if not link.startswith(("https://", "#")):
                        target = (directory / link.split("#", 1)[0]).resolve()
                        self.assertTrue(target.is_relative_to(directory), link)
                        self.assertTrue(target.is_file(), link)
                    if link.startswith(prefix):
                        target = link.removeprefix(prefix).split("#", 1)[0]
                        self.assertTrue((ROOT / target).is_file(), target)

    def test_empty_cohort_stops_before_registry_authentication(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            provider = root / "provider.git"
            initialized = run(["git", "init", "--bare", str(provider)], cwd=root)
            self.assertEqual(initialized.returncode, 0, initialized.stderr)
            # A fetch can start maintenance in the background, which then
            # writes to the repository while the test removes it.
            for setting, value in (("maintenance.auto", "false"), ("gc.auto", "0")):
                configured = run(
                    ["git", "-C", str(provider), "config", setting, value], cwd=root
                )
                self.assertEqual(configured.returncode, 0, configured.stderr)

            fetched = run(
                [
                    "git",
                    "-C",
                    str(provider),
                    "fetch",
                    "--depth=1",
                    "--no-tags",
                    ATLAS,
                    PENDING_REVISION,
                ],
                cwd=root,
            )
            self.assertEqual(fetched.returncode, 0, fetched.stderr)
            revision = run(
                ["git", "-C", str(provider), "rev-parse", "FETCH_HEAD"],
                cwd=root,
            )
            self.assertEqual(revision.returncode, 0, revision.stderr)
            self.assertEqual(revision.stdout.strip(), PENDING_REVISION)

            shared = run(
                [
                    "git",
                    "-C",
                    str(provider),
                    "show",
                    "FETCH_HEAD:.github/workflows/crates-publish-pending.yml",
                ],
                cwd=root,
            )
            self.assertEqual(shared.returncode, 0, shared.stderr)
            action_pin = re.search(
                r"actions/crates-pending@([0-9a-f]{40})", shared.stdout
            )
            if action_pin is None:
                self.fail("shared workflow must pin the crates-pending action")

            # An older planner missed breaking entries caught only after merge.
            ci = (WORKFLOW.parent / "ci.yml").read_text(encoding="utf-8")
            self.assertIn(action_pin.group(0), yaml_block(ci, "package-plan:", 2))

            plan = yaml_block(shared.stdout, "plan:", 2)
            semver = yaml_block(shared.stdout, "semver:", 2)
            publish = yaml_block(shared.stdout, "publish:", 2)
            self.assertNotIn("crates-io-auth-action", plan)
            self.assertNotIn("crates-io-auth-action", semver)
            self.assertIn("cohort-json: ${{ inputs.cohort-json }}", plan)
            self.assertIn("if: needs.plan.outputs.count != '0'", semver)
            self.assertIn("if: needs.plan.outputs.count != '0'", publish)
            self.assertIn("crates-io-auth-action@", publish)
            self.assertIn("command: publish", publish)
            self.assertIn("command: tag", publish)
            self.assertEqual(publish.count("cohort-json: ${{ inputs.cohort-json }}"), 2)

            action_fetch = run(
                [
                    "git",
                    "-C",
                    str(provider),
                    "fetch",
                    "--depth=1",
                    "--no-tags",
                    ATLAS,
                    action_pin.group(1),
                ],
                cwd=root,
            )
            self.assertEqual(action_fetch.returncode, 0, action_fetch.stderr)
            archived = subprocess.run(
                [
                    "git",
                    "-C",
                    str(provider),
                    "archive",
                    "FETCH_HEAD",
                    ".github/actions/crates-pending",
                ],
                cwd=root,
                capture_output=True,
                timeout=COMMAND_TIMEOUT_SECONDS,
                check=False,
            )
            self.assertEqual(
                archived.returncode,
                0,
                archived.stderr.decode(errors="replace"),
            )
            with tarfile.open(fileobj=io.BytesIO(archived.stdout)) as archive:
                member = archive.getmember(
                    ".github/actions/crates-pending/crates_pending.py"
                )
                source = archive.extractfile(member)
                if source is None:
                    self.fail("pinned action archive lacks its executable helper")
                helper = root / "crates_pending.py"
                helper.write_bytes(source.read())

            workspace = root / "empty-workspace"
            workspace.mkdir()
            output = root / "github-output"
            environment = os.environ.copy()
            environment["GITHUB_OUTPUT"] = str(output)
            planned = run(
                [
                    sys.executable,
                    str(helper),
                    "plan",
                    "--owner",
                    "ryancinsight",
                    "--cohort-json",
                    "{}",
                ],
                cwd=workspace,
                env=environment,
            )
            self.assertEqual(planned.returncode, 0, planned.stderr)
            self.assertEqual(planned.stdout, "")
            self.assertEqual(output.read_text(encoding="utf-8"), "count=0\n")
            self.assertEqual(list(workspace.iterdir()), [])


if __name__ == "__main__":
    unittest.main()

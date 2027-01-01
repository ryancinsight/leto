"""Local reusable QR workflow identity, failure guard and disarm controls."""

from pathlib import Path
import sys
import unittest

SCRIPTS = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(SCRIPTS))

import verify_qr_q as qr  # noqa: E402


class QRWorkflowTests(unittest.TestCase):
    def assert_gate(self, workflow, reusable, *, historical):
        call = workflow.split("  qr-q-qualification:", 1)[1].split("\n  verify:", 1)[0]
        gate = workflow.split("\n  verify:", 1)[1].split("\n  python-wheel:", 1)[0]
        # Local workflow-call resolves from the same revision and keeps the
        # required caller check identity/explicit failure dependency intact.
        self.assertIn("uses: ./.github/workflows/qr-q-qualification.yml", call)
        self.assertIn("permissions:\n      contents: read", call)
        self.assertNotIn("if:", call)
        self.assertNotIn("secrets:", call)
        self.assertNotIn("with:", call)
        self.assertNotIn("continue-on-error", call)
        self.assertIn("name: Rust verification", gate)
        self.assertIn("needs: qr-q-qualification", gate)
        self.assertIn("if: always()", gate)
        self.assertIn("needs.qr-q-qualification.result != 'success'", gate)
        self.assertIn("run: exit 1", gate)
        self.assertIn("cancel-in-progress: ${{ github.event_name == 'pull_request' }}", workflow)
        self.assertIn("on:\n  workflow_call:\n\npermissions:\n  contents: read", reusable)
        for forbidden in ("workflow_dispatch:", "pull_request:", "push:", "schedule:",
                          "concurrency:", "id-token:", "secrets:", "continue-on-error", "if:"):
            self.assertNotIn(forbidden, reusable)
        self.assertIn("fail-fast: false", reusable)
        self.assertIn("os: [ubuntu-24.04, macos-15, windows-latest]", reusable)
        self.assertIn("ref: ${{ github.sha }}", reusable)
        self.assertIn("persist-credentials: false", reusable)
        self.assertIn("PYTHONDONTWRITEBYTECODE: \"1\"", reusable)
        self.assertIn("verify_qr_q.py correctness", reusable)
        for setting in ("ATLAS_PIN: b94ee304b83fbdc1a1542af66ba4668ebda2ae15",
                        'CARGO_INCREMENTAL: "0"', "CARGO_TERM_COLOR: always",
                        "RUST_TOOLCHAIN: 1.97.0"):
            self.assertIn(setting, workflow)
            self.assertIn(setting, reusable)
        if historical:
            self.assertIn(qr.BASELINE, reusable)
            self.assertIn("verify_qr_q.py compare", reusable)
            self.assertIn("toolchain: 1.95.0", reusable)
            self.assertIn("explicitly disarm it before a release bump", reusable)
        else:
            self.assertNotIn(qr.BASELINE, reusable)
            self.assertNotIn("verify_qr_q.py compare", reusable)
            self.assertNotIn("path: old-q", reusable)
            self.assertNotIn("toolchain: 1.95.0", reusable)

    def test_disarmed_route_preserves_permanent_gate(self):
        workflows = SCRIPTS.parent / ".github/workflows"
        workflow = (workflows / "ci.yml").read_text()
        reusable = (workflows / "qr-q-qualification.yml").read_text()
        self.assert_gate(workflow, reusable, historical=False)
        for bad in (
            reusable.replace("workflow_call:", "workflow_dispatch:"),
            reusable.replace("contents: read", "contents: write", 1),
            reusable.replace("ref: ${{ github.sha }}", "ref: main"),
            reusable.replace("fail-fast: false", "fail-fast: true"),
            reusable.replace("verify_qr_q.py correctness", "echo skipped"),
            reusable + "\n      - name: rearm old path\n        run: python candidate/scripts/verify_qr_q.py compare --candidate candidate --baseline old-q\n",
        ):
            with self.assertRaises(AssertionError):
                self.assert_gate(workflow, bad, historical=False)
        with self.assertRaises(AssertionError):
            self.assert_gate(workflow.replace("uses: ./.github/workflows/qr-q-qualification.yml",
                                              "uses: external/other/.github/workflows/qr.yml@main"),
                             reusable, historical=False)
        with self.assertRaises(AssertionError):
            self.assert_gate(workflow.replace("if: always()", "if: success()"), reusable,
                             historical=False)

    def test_historical_disarm_carries_exact_draft_receipt(self):
        receipt = (SCRIPTS.parent / "docs/qualification/qr-q-655.md").read_text()
        self.assertIn("a836ef1302639b9d91b816e1c80a989c6235e066", receipt)
        self.assertIn("7e27d3beb16466fe488b9103e7ce19b94f30b25d", receipt)
        self.assertIn("53056913220", receipt)
        for job in ("164292304148", "164292304075", "164292304361"):
            self.assertIn(job, receipt)

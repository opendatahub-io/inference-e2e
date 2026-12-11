"""Unit tests for failure diagnostics collection — no cluster required."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from conformance.diagnostics import collect_diagnostics


def test_collect_diagnostics_saves_state_and_keeps_going_on_kubectl_errors(tmp_path):
    def kubectl(*args):
        if "--previous" in args:
            if args[1] == "restarted":
                return "previous run crashed"
            raise RuntimeError('previous terminated container "main" in pod "pending" not found')
        if args[0] == "logs" and args[1] == "pending":
            raise RuntimeError('container "main" in pod "pending" is waiting to start: PodInitializing')
        if args[0] == "logs":
            return "server started"
        if args[0] == "describe":
            raise subprocess.TimeoutExpired(["kubectl", *args], 300)
        if "llminferenceservice" in args:
            raise FileNotFoundError(2, "No such file or directory", "kubectl")
        if "--field-selector" in args:
            return "Warning  FailedScheduling  0/3 nodes are available: 3 Insufficient nvidia.com/gpu."
        if "jsonpath={.items[*].metadata.name}" in args:
            return "pending restarted"
        if args[:2] == ("get", "pods"):
            return "pending    0/1  Init:0/1"
        return ""

    out = tmp_path / "single-gpu-test_05_pods"
    summary = collect_diagnostics(kubectl, "llm-conformance-test", out)

    assert "Init:0/1" in (out / "pods.txt").read_text()
    assert "ERROR: Command" in (out / "describe-pods.txt").read_text()
    assert "timed out after 300 seconds" in (out / "describe-pods.txt").read_text()
    assert "ERROR: [Errno 2]" in (out / "llminferenceservices.yaml").read_text()
    assert "waiting to start: PodInitializing" in (out / "logs" / "pending.log").read_text()
    assert not (out / "logs" / "pending.previous.log").exists()
    assert (out / "logs" / "restarted.previous.log").read_text() == "previous run crashed\n"
    assert "Insufficient nvidia.com/gpu" in summary
    assert str(out) in summary

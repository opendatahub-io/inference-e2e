"""Unit tests for failure diagnostics collection — no cluster required."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from conformance.diagnostics import collect_diagnostics

pytest_plugins = ["pytester"]

# A Pending pod stuck in its second init container, and a pod whose first container keeps crashing.
PODS = {
    "items": [
        {
            "metadata": {"name": "pending"},
            "spec": {"initContainers": [{"name": "init1"}, {"name": "init2"}], "containers": [{"name": "main"}]},
            "status": {"initContainerStatuses": [{"name": "init1", "restartCount": 0}]},
        },
        {
            "metadata": {"name": "restarter"},
            "spec": {"containers": [{"name": "crash"}, {"name": "steady"}]},
            "status": {
                "containerStatuses": [{"name": "crash", "restartCount": 2}, {"name": "steady", "restartCount": 0}]
            },
        },
    ]
}
# Per-container logs as the API server returns them; any other container has not started yet.
LOGS = {("pending", "init1"): "init1 done", ("pending", "init2"): "downloading model", ("restarter", "steady"): "ok"}


def fake_kubectl(*args):
    """Strict stand-in for ``Deployer.kubectl``: raises like a non-zero kubectl exit."""
    if args[0] == "logs":
        assert "--all-containers" not in args, "one stopped container would hide the other containers' logs"
        pod, container = args[1], args[args.index("-c") + 1]
        if (pod, container) == ("restarter", "steady"):
            # Deployer.kubectl decodes stdout strictly; one binary byte in a log raises.
            raise UnicodeDecodeError("utf-8", b"\xff", 0, 1, "invalid start byte")
        if "--previous" in args:
            if (pod, container) == ("restarter", "crash"):
                return "panic: CUDA error"
            raise RuntimeError(f'previous terminated container "{container}" in pod "{pod}" not found')
        if (pod, container) == ("restarter", "crash"):
            return "starting"
        if (pod, container) not in LOGS:
            raise RuntimeError(f'container "{container}" in pod "{pod}" is waiting to start: PodInitializing')
        return LOGS[(pod, container)]
    if args[0] == "describe":
        raise subprocess.TimeoutExpired(["kubectl", *args], 300)
    if "llminferenceservice" in args:
        raise FileNotFoundError(2, "No such file or directory", "kubectl")
    if "--field-selector" in args:
        return "Warning  FailedScheduling  0/3 nodes are available: 3 Insufficient nvidia.com/gpu."
    if args[-2:] == ("-o", "json"):
        return json.dumps(PODS)
    if args[:2] == ("get", "pods"):
        return "pending    0/1  Init:1/2"
    return ""


def test_collect_diagnostics_saves_each_container_and_keeps_going_on_errors(tmp_path):
    out = tmp_path / "single-gpu-test_05_pods"
    (out / "logs").mkdir(parents=True)
    (out / "logs" / "oldpod_main.log").write_text("from an earlier run")
    summary = collect_diagnostics(fake_kubectl, "llm-conformance-test", out)
    logs = out / "logs"

    assert "Init:1/2" in (out / "pods.txt").read_text()
    assert "timed out after 300 seconds" in (out / "describe-pods.txt").read_text()
    assert "ERROR: [Errno 2]" in (out / "llminferenceservices.yaml").read_text()
    assert (logs / "pending_init1.log").read_text() == "init1 done\n"
    assert (logs / "pending_init2.log").read_text() == "downloading model\n"
    assert "waiting to start: PodInitializing" in (logs / "pending_main.log").read_text()
    assert "ERROR: 'utf-8' codec can't decode" in (logs / "restarter_steady.log").read_text()
    assert not (logs / "oldpod_main.log").exists()
    assert (logs / "restarter_crash.previous.log").read_text() == "panic: CUDA error\n"
    assert sorted(p.name for p in logs.glob("*.previous.log")) == ["restarter_crash.previous.log"]
    assert "Insufficient nvidia.com/gpu" in summary
    assert str(out) in summary


def test_collect_diagnostics_records_unreadable_pod_listing(tmp_path):
    def kubectl(*args):
        if args[-2:] == ("-o", "json"):
            raise RuntimeError("Unauthorized")
        return ""

    collect_diagnostics(kubectl, "llm-conformance-test", tmp_path)

    assert (tmp_path / "logs" / "ERROR.txt").read_text() == "ERROR: Unauthorized\n"


def test_collect_diagnostics_reports_unwritable_report_dir(tmp_path):
    blocker = tmp_path / "file"
    blocker.write_text("")

    summary = collect_diagnostics(fake_kubectl, "llm-conformance-test", blocker / "diagnostics")

    assert summary.startswith("Diagnostics collection failed: ")


def test_hook_collects_once_per_test_case_on_first_failure(pytester):
    """Run the repo's conftest: cache-aware first fails in setup, the others first fail in a call."""
    repo_tests = Path(__file__).parent
    pytester.makeconftest(f"""
import importlib.util

spec = importlib.util.spec_from_file_location("repo_conftest", {str(repo_tests / "conftest.py")!r})
repo = importlib.util.module_from_spec(spec)
spec.loader.exec_module(repo)
globals().update({{k: v for k, v in vars(repo).items() if not k.startswith("__")}})
""")
    pytester.makepyfile("""
import pytest

class TestPhases:
    @pytest.fixture(scope="class")
    def setup_step(self, tc):
        if tc.name == "cache-aware":
            raise RuntimeError("setup boom")

    def test_01_ok(self, deployer, tc):
        pass

    def test_02_setup(self, tc, setup_step):
        pass

    def test_03_fails(self, tc):
        assert False

    def test_04_fails_again(self, tc):
        assert False
""")
    # Paths outside pytester's directory would make pytest pick the repo as rootdir and skip this conftest.
    shutil.copytree(repo_tests.parent / "configs" / "testcases", pytester.path / "testcases")
    escaping = (pytester.path / "testcases" / "single-gpu-smoke.yaml").read_text()
    escaping = escaping.replace("name: single-gpu-smoke", "name: ../escape", 1)
    assert "name: ../escape" in escaping
    (pytester.path / "testcases" / "escape.yaml").write_text(escaping)
    report_dir = pytester.path / "reports"
    sentinel = report_dir / "escape-test_03_fails" / "keep.txt"
    sentinel.parent.mkdir(parents=True)
    sentinel.write_text("must survive")
    result = pytester.runpytest(
        "--testcase-dir",
        "testcases",
        "--testcase",
        "single-gpu-smoke,cache-aware,../escape",
        "--mode",
        "discover",
        "--kubeconfig",
        str(pytester.path / "no-kubeconfig"),
        "--report-dir",
        str(report_dir),
    )

    result.assert_outcomes(passed=5, failed=6, errors=1)
    assert sorted(p.name for p in (report_dir / "diagnostics").iterdir()) == [
        "cache-aware-test_02_setup",
        "single-gpu-smoke-test_03_fails",
    ]
    assert result.stdout.str().count("Saved to ") == 2
    assert "testcase name '../escape' is not a single path component" in result.stdout.str()
    assert sentinel.read_text() == "must survive"

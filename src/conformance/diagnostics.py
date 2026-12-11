"""Collect cluster state for a failed phase, so a failure can be debugged after the cluster is gone.

``collect_diagnostics`` writes pod status, pod descriptions, events, LLMInferenceServices and the
logs of every container (init containers included) in the test namespace to a directory under
``--report-dir``. Collection is best effort: a kubectl call that fails records its error in the
file it would have written and never raises, so it cannot mask the failure that triggered it.

Logs are fetched per container, not with ``--all-containers``: that flag makes kubectl exit
non-zero as soon as one container has not started (or, with ``--previous``, has not restarted),
and ``Deployer.kubectl`` then drops the logs of the containers that did run, such as the init
container a Pending pod is stuck in.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from collections.abc import Callable
from pathlib import Path

LOG_TAIL_LINES = 2000


def collect_diagnostics(kubectl: Callable[..., str], namespace: str, out_dir: str | Path) -> str:
    """Write diagnostics for *namespace* to *out_dir*; return a short summary for the test report.

    *kubectl* is ``Deployer.kubectl``: it returns stdout and raises ``RuntimeError`` with stderr on failure,
    ``subprocess.TimeoutExpired`` when the call hangs, ``OSError`` when kubectl cannot be started, or
    ``UnicodeDecodeError`` when the output is not UTF-8 (a binary byte in a container log).
    """
    try:
        return _collect(kubectl, namespace, Path(out_dir))
    except Exception as e:  # noqa: BLE001 — this runs inside a pytest hook, where any exception is an INTERNALERROR
        return f"Diagnostics collection failed: {e!r}"


def _collect(kubectl: Callable[..., str], namespace: str, out: Path) -> str:
    # The directory name repeats across runs; stale logs from a reused workspace would pass for this failure's.
    shutil.rmtree(out, ignore_errors=True)
    (out / "logs").mkdir(parents=True)

    def run(*args: str) -> str:
        try:
            return kubectl(*args)
        except (RuntimeError, subprocess.TimeoutExpired, OSError, UnicodeDecodeError) as e:
            return f"ERROR: {e}"

    pods = run("get", "pods", "-n", namespace, "-o", "wide")
    warnings = run("get", "events", "-n", namespace, "--field-selector", "type=Warning", "--sort-by=.lastTimestamp")
    files = {
        "pods.txt": pods,
        "describe-pods.txt": run("describe", "pods", "-n", namespace),
        "events.txt": run("get", "events", "-n", namespace, "--sort-by=.lastTimestamp"),
        "llminferenceservices.yaml": run("get", "llminferenceservice", "-n", namespace, "-o", "yaml"),
    }
    for name, text in files.items():
        (out / name).write_text(text + "\n")

    listing = run("get", "pods", "-n", namespace, "-o", "json")
    try:
        items = json.loads(listing)["items"]
    except (ValueError, KeyError):
        (out / "logs" / "ERROR.txt").write_text(listing + "\n")
        items = []
    for item in items:
        pod = item["metadata"]["name"]
        spec, status = item.get("spec", {}), item.get("status", {})
        restarts = {
            s["name"]: s.get("restartCount", 0)
            for s in status.get("initContainerStatuses", []) + status.get("containerStatuses", [])
        }
        for container in spec.get("initContainers", []) + spec.get("containers", []):
            name = container["name"]
            logs = ["logs", pod, "-n", namespace, "-c", name, "--timestamps", f"--tail={LOG_TAIL_LINES}"]
            (out / "logs" / f"{pod}_{name}.log").write_text(run(*logs) + "\n")
            # A previous run exists only after a restart; it holds the crash that caused it.
            if restarts.get(name, 0) > 0:
                (out / "logs" / f"{pod}_{name}.previous.log").write_text(run(*logs, "--previous") + "\n")

    return f"Saved to {out}\n\n$ kubectl get pods -o wide\n{pods}\n\n$ kubectl get events (Warning)\n{warnings or '(none)'}"

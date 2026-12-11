"""Collect cluster state for a failed phase, so a failure can be debugged after the cluster is gone.

``collect_diagnostics`` writes pod status, pod descriptions, events, LLMInferenceServices and the
logs of every container (init containers included) in the test namespace to a directory under
``--report-dir``. Collection is best effort: a kubectl call that fails records its error in the
file it would have written and never raises, so it cannot mask the failure that triggered it.
"""

from __future__ import annotations

import subprocess
from collections.abc import Callable
from pathlib import Path

LOG_TAIL_LINES = 2000


def collect_diagnostics(kubectl: Callable[..., str], namespace: str, out_dir: str | Path) -> str:
    """Write diagnostics for *namespace* to *out_dir*; return a short summary for the test report.

    *kubectl* is ``Deployer.kubectl``: it returns stdout and raises ``RuntimeError`` with stderr on failure,
    ``subprocess.TimeoutExpired`` when the call hangs, or ``OSError`` when kubectl cannot be started.
    """
    out = Path(out_dir)
    (out / "logs").mkdir(parents=True, exist_ok=True)

    def run(*args: str) -> str:
        try:
            return kubectl(*args)
        except (RuntimeError, subprocess.TimeoutExpired, OSError) as e:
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

    names = run("get", "pods", "-n", namespace, "-o", "jsonpath={.items[*].metadata.name}")
    for pod in [] if names.startswith("ERROR: ") else names.split():
        logs = [
            "logs",
            pod,
            "-n",
            namespace,
            "--all-containers",
            "--prefix",
            "--timestamps",
            f"--tail={LOG_TAIL_LINES}",
        ]
        (out / "logs" / f"{pod}.log").write_text(run(*logs) + "\n")
        # Logs of a container's previous run exist only after a restart; record them when they do.
        previous = run(*logs, "--previous")
        if previous and not previous.startswith("ERROR: "):
            (out / "logs" / f"{pod}.previous.log").write_text(previous + "\n")

    return f"Saved to {out}\n\n$ kubectl get pods -o wide\n{pods}\n\n$ kubectl get events (Warning)\n{warnings or '(none)'}"

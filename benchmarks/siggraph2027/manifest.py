"""What a run records about its environment (``final.md`` §1.2): code revisions, hardware, toolchain."""

from __future__ import annotations

import datetime
import json
import os
import platform
import socket
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _run(command: list[str]) -> str | None:
    try:
        done = subprocess.run(command, capture_output=True, text=True, timeout=20, cwd=ROOT)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return done.stdout.strip() if done.returncode == 0 else None


def repository() -> dict:
    """The solver's commit. A ``git archive`` tree carries it in ``COMMIT``; a checkout is asked."""
    marker = ROOT / "COMMIT"
    if marker.exists():
        return dict(commit=marker.read_text().strip(), source="COMMIT file (git archive tree)", dirty=None)
    commit = _run(["git", "rev-parse", "HEAD"])
    status = _run(["git", "status", "--porcelain", "--untracked-files=no"])
    return dict(commit=commit, source="git", dirty=None if status is None else bool(status))


def gpu() -> dict | None:
    fields = "name,driver_version,memory.total,temperature.gpu,clocks.current.graphics,clocks.current.memory,power.draw,power.limit"
    out = _run(["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader"])
    if not out:
        return None
    return dict(zip(fields.split(","), [value.strip() for value in out.splitlines()[0].split(",")]))


def cpu() -> dict:
    model = None
    try:
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"):
                model = line.split(":", 1)[1].strip()
                break
    except OSError:
        model = platform.processor() or None
    return dict(model=model, logical_cores=os.cpu_count(), virtualisation=_run(["systemd-detect-virt"]))


def versions() -> dict:
    out = dict(python=sys.version.split()[0], platform=platform.platform())
    for name in ("jax", "jaxlib", "numpy", "equinox", "warp"):
        try:
            out[name] = __import__(name).__version__
        except Exception:
            out[name] = None
    try:
        from importlib import metadata
        out["cuda_wheels"] = sorted(f"{d.metadata['Name']}=={d.version}" for d in metadata.distributions()
                                    if (d.metadata["Name"] or "").startswith("nvidia-"))
    except Exception:
        out["cuda_wheels"] = None
    return out


def newton_mk_build() -> dict | None:
    """The manifest of the CUDA libraries in use: nvcc, flags, defines, source hash."""
    try:
        from diff_vbd.solver.newton_mk import library
        path = Path(library.build_dir()) / "manifest.json"
        return dict(directory=str(path.parent), **json.loads(path.read_text()))
    except Exception as error:  # no build: recorded, not fatal (other adapters do not need it)
        return dict(error=f"{type(error).__name__}: {error}")


def collect(*, precision: str, seed: int, baseline: dict | None = None) -> dict:
    return dict(
        created=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        host=socket.gethostname(), repository=repository(), baseline=baseline, gpu=gpu(), cpu=cpu(),
        versions=versions(), newton_mk_build=newton_mk_build(), precision=precision, seed=seed,
        environment={key: os.environ.get(key) for key in
                     ("XLA_PYTHON_CLIENT_MEM_FRACTION", "XLA_PYTHON_CLIENT_PREALLOCATE", "JAX_PLATFORMS",
                      "DIFF_VBD_NEWTON_MK_BUILD", "CUDA_VISIBLE_DEVICES", "LD_LIBRARY_PATH")},
        argv=sys.argv,
    )

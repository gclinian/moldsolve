"""Provenance helpers: every result records commit, versions, device and seed."""
from __future__ import annotations

import importlib.metadata as md
import json
import os
import platform
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGES = ("warp-lang", "numba", "numpy", "scipy", "jax", "jaxlib", "jax-fem", "pyamg")


def _git(*args: str) -> str:
    try:
        return subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def provenance(*, seed: int | None, source: str) -> dict:
    """Host names are deliberately not recorded."""
    versions = {}
    for p in PACKAGES:
        try:
            versions[p] = md.version(p)
        except md.PackageNotFoundError:
            pass
    jax = sys.modules.get("jax")                # only if the calculation used it
    devices = sorted({d.device_kind for d in jax.devices()}) if jax else []
    return {"git_commit": os.environ.get("MOLDSOLVE_COMMIT") or _git("rev-parse", "HEAD"),
            "git_dirty": bool(_git("status", "--porcelain")), "python": platform.python_version(),
            "packages": versions, "devices": devices, "seed": seed, "source": source}


def write_json(path: str | Path, obj: dict) -> None:
    """Write to a temporary file, then rename, so a crash never leaves a half file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    with os.fdopen(fd, "w") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, default=lambda o: getattr(o, "tolist", lambda: str(o))())
    os.replace(tmp, path)

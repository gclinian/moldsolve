"""Time of one flow solve (tol 1e-4, cold start) and of one filling step on a biconvex lens, 20 mm across, for several grids. Same code on CPU and GPU.

    python validation/benchmark/run.py --nx 48 96 144 --out validation/benchmark/cpu.json

Compilation is timed separately. Each solve is repeated and the median is reported.
"""
import argparse
import os
import platform
import sys
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from _common import provenance, write_json  # noqa: E402
from moldsolve.fill3d import fill  # noqa: E402
from moldsolve.flow3d import Spacing, solve_stokes  # noqa: E402
from moldsolve.rheology import cross_exp  # noqa: E402

R, T_CENTRE, T_EDGE, Q = 0.010, 0.004, 0.0015, 1.0e-5
ETA = cross_exp(0.21, 1.48e5, 1e-17, 24294.0, eta_max=1e6)


def lens(nx):
    ny, nz = nx // 2, max(8, nx // 4)
    g = Spacing(2 * R / nx, R / ny, 0.5 * T_CENTRE / nz, (False, False, True, False, True, False))
    x, y, z = np.meshgrid((np.arange(nx) + 0.5) * g.dx - R, (np.arange(ny) + 0.5) * g.dy, (np.arange(nz) + 0.5) * g.dz, indexing="ij")
    r = np.hypot(x, y)
    half = 0.5 * (T_EDGE + (T_CENTRE - T_EDGE) * (1 - (r / R) ** 2))
    cavity = (r < R) & (z < half)
    return g, cavity, cavity & (x < -0.93 * R) & (y < 0.2 * R), x, np.clip(z / half, 0, 1)


def cpu_name():
    try:
        return next(line.split(":")[1].strip() for line in open("/proc/cpuinfo") if line.startswith("model name"))
    except (OSError, StopIteration):
        return platform.processor()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nx", type=int, nargs="+", default=[48, 96])
    ap.add_argument("--steps", type=int, default=12, help="filling steps to time; 0 to skip")
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    dev = jax.devices()[0]
    out = {"provenance": provenance(seed=None, source="synthetic"), "device": dev.device_kind if dev.platform != "cpu" else cpu_name(), "platform": dev.platform,
           "cpu_threads": len(os.sched_getaffinity(0)), "load_average": os.getloadavg(), "cases": []}
    for nx in a.nx:
        g, cavity, gate, x, s = lens(nx)
        full = jnp.asarray(cavity & (x < 0.4 * R))
        T = 380.0 + 143.0 * (1 - s**4)                                      # cold skin, hot core
        eta = jnp.asarray(ETA(jnp.full(cavity.shape, 100.0), jnp.asarray(T)))
        q = jnp.where(gate, Q / 4 / (gate.sum() * g.vol), 0.0)
        solve = lambda: jax.block_until_ready(solve_stokes(jnp.asarray(cavity), full, jnp.where(gate, 0.01 * eta, eta), q, g, tol=1e-4, maxiter=100))
        t0 = time.perf_counter()
        f = solve()
        first, times = time.perf_counter() - t0, []
        for _ in range(a.repeats):
            t0 = time.perf_counter()
            solve()
            times.append(time.perf_counter() - t0)
        row = {"nx": nx, "grid": list(cavity.shape), "voxels": int(cavity.size), "cavity_cells": int(cavity.sum()), "solve_s": float(np.median(times)), "solve_s_all": times,
               "first_call_s": first, "krylov": int(f.iterations), "v_cycles": int(f.pcg_iterations), "residual": float(f.residual), "p_max_MPa": float(f.p.max() / 1e6)}
        if a.steps:
            kw = dict(T_melt=523.0, T_wall=353.0, k=0.1625, rhocp=1.823e6)
            fill(cavity, gate, Q / 4, g, ETA, max_steps=2, **kw)            # compile
            t0 = time.perf_counter()
            r = fill(cavity, gate, Q / 4, g, ETA, max_steps=a.steps, **kw)
            row |= {"fill_step_s": (time.perf_counter() - t0) / len(r.history["t"]), "fill_steps": len(r.history["t"]), "p_gate_last_MPa": float(r.history["p_gate"][-1] / 1e6)}
        out["cases"].append(row)
        print({k: v for k, v in row.items() if k != "solve_s_all"}, flush=True)
    write_json(Path(a.out), out)


if __name__ == "__main__":
    main()

"""Time of one cold flow solve (tolerance 1e-4) in a quarter of a biconvex lens, 20 mm across, for several grids. Same code on CPU and GPU.

    python validation/benchmark/run.py --nx 96 144 192 --out validation/benchmark/flow_cpu.json [--device cuda:0]
"""
import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from _common import provenance, write_json  # noqa: E402
from moldsolve.core import grid  # noqa: E402
from moldsolve.core.device import Device  # noqa: E402
from moldsolve.core.stokes import FULL, HELD, PART, Flow  # noqa: E402
from moldsolve.grid import Spacing  # noqa: E402
from moldsolve.rheology import cross_exp  # noqa: E402

R, T_CENTRE, T_EDGE = 0.010, 0.004, 0.0015
ETA = cross_exp(0.21, 1.48e5, 1e-17, 24294.0, eta_max=1e6)


def lens(nx):
    ny, nz = nx // 2, max(8, nx // 4)
    g = Spacing(2 * R / nx, R / ny, 0.5 * T_CENTRE / nz, (False, False, True, False, True, False))
    x, y, z = np.meshgrid((np.arange(nx) + 0.5) * g.dx - R, (np.arange(ny) + 0.5) * g.dy, (np.arange(nz) + 0.5) * g.dz, indexing="ij")
    r = np.hypot(x, y)
    half = 0.5 * (T_EDGE + (T_CENTRE - T_EDGE) * (1 - (r / R) ** 2))
    cavity = (r < R) & (z < half)
    return g, cavity, cavity & (x < -0.93 * R) & (y < 0.2 * R), x, np.clip(z / half, 0, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nx", type=int, nargs="+", default=[48, 96])
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--device")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    dev = Device(a.device)
    out = {"provenance": provenance(seed=None, source="synthetic"), "device": dev.name, "threads": dev.threads, "load_average": os.getloadavg(), "cases": []}
    for nx in a.nx:
        g, cavity, gate, x, s = lens(nx)
        full = cavity & (x < 0.4 * R)
        T = 380.0 + 143.0 * (1 - s**4)                                      # cold skin, hot core: viscosities differ by 1e4
        t0 = time.perf_counter()
        num = grid.number(cavity, g.sym)
        lev = grid.levels(num, g[:3], smallest=30)
        t1 = time.perf_counter()
        for name, eta in (("constant", np.full(cavity.shape, 300.0)), ("skin", ETA(np.full(cavity.shape, 100.0), T))):
            f = Flow(dev, num, lev, g[:3])
            f.state.assign(num.pack((PART * cavity + FULL * (full & ~gate) + HELD * gate).astype(np.uint8)))
            f.eta.assign(num.pack(eta).astype(np.float32))
            f.held.assign(num.pack(1e7 * gate))
            f.solve(fresh=True)
            times = []
            for _ in range(a.repeats):
                t = time.perf_counter()
                it, res = f.solve(fresh=True)
                dev.sync()
                times.append(time.perf_counter() - t)
            row = {"nx": nx, "viscosity": name, "cells": int(cavity.sum()), "solve_s": float(np.median(times)), "iterations": it, "residual": res, "grid_s": t1 - t0,
                   "ns_per_cell_iteration": 1e9 * float(np.median(times)) / it / cavity.sum()}
            out["cases"].append(row)
            print(row, flush=True)
            del f
    write_json(Path(a.out), out)


if __name__ == "__main__":
    main()

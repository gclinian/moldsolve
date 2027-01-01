"""Comparison with an EXPERIMENT: orientation of glass fibres in a centre-gated disk.

Velez-Garcia, PhD thesis, Virginia Tech 2012, https://vtechworks.lib.vt.edu/handle/10919/27335: PBT with 30 wt% glass fibres (aspect ratio 28.1), disk 1.38 mm thick, gate radius 2.97 mm, filled in about 1 s
(11.8 cm^3/s) until the front stood at 51.53 mm. Measured on two disks at four radii, all components over the thickness (data/literature/velezgarcia2012_disk.csv).

Nothing is fitted to the disk: C_I = 0.0112 and kappa = 0.40 were determined by others in a rheometer, in simple shear (Mazahir, PhD thesis, Virginia Tech 2013, handle 10919/50654). As in these theses the
melt is Newtonian and isothermal and the fibres do not act on the flow. Inlet: the orientation measured at the gate (r/H = 4.3), so that only the other three radii are predictions; or --inlet random.

    python validation/fibre_disk/run.py [--dx 0.75 --nz 24] [--inlet random] [--slow 1] [--device cuda:0]
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from _common import ROOT, provenance, write_json  # noqa: E402
from moldsolve.core import law  # noqa: E402
from moldsolve.core.device import Device  # noqa: E402
from moldsolve.core.fill import Filling  # noqa: E402
from moldsolve.fibre import RANDOM, Fibres, matrix  # noqa: E402

GATE, MOULD, FRONT, THICK = 2.97e-3, 57.0e-3, 51.53e-3, 1.38e-3     # m
FLOW, VISCOSITY, ASPECT, INTERACTION, SLOW = 11.8e-6, 350.0, 28.1, 0.0112, 0.40
NAMES = ("rr", "zz", "tt", "rz")


def measured():
    """{r/H: (z/H, disks (2, points, 4))} from the bottom to the top."""
    rows = list(csv.DictReader(line for line in (ROOT / "data/literature/velezgarcia2012_disk.csv").read_text().splitlines() if not line.startswith("#")))
    out = {}
    for r in dict.fromkeys(q["r_H"] for q in rows):
        mine = sorted((q for q in rows if q["r_H"] == r), key=lambda q: float(q["z_H"]))
        out[float(r)] = np.array([float(q["z_H"]) for q in mine]), np.array([[[float(q[f"{n}_{d}"]) for n in NAMES] for q in mine] for d in (1, 2)])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dx", type=float, default=0.75, help="mm, cell size in the plane")
    ap.add_argument("--nz", type=int, default=24)
    ap.add_argument("--inlet", choices=("measured", "random"), default="measured")
    ap.add_argument("--interaction", type=float, default=INTERACTION)
    ap.add_argument("--slow", type=float, default=SLOW)
    ap.add_argument("--device")
    ap.add_argument("--threads", type=int)
    a = ap.parse_args()
    seen = measured()
    n = round(MOULD / a.dx * 1e3)
    h = (MOULD / n, MOULD / n, THICK / a.nz)
    x = (np.arange(n) + 0.5) * h[0]
    X, Y = np.meshgrid(x, x, indexing="ij")
    R, C, S = np.hypot(X, Y), X / np.hypot(X, Y), Y / np.hypot(X, Y)
    z = ((np.arange(a.nz) + 0.5) / a.nz - 0.5) * 2                                  # z/H
    part = np.repeat((R < MOULD)[..., None], a.nz, 2)
    gate = part & (R < GATE)[..., None]
    sym = (True, False, True, False, False, False)
    # cylindrical components to those along x, y, z: xx, yy, zz, xy, xz, yz
    turn = lambda rr, zz, tt, rz, c, s: np.stack(np.broadcast_arrays(rr * c * c + tt * s * s, rr * s * s + tt * c * c, zz, (rr - tt) * c * s, rz * c, rz * s), -1)
    inlet = RANDOM
    if a.inlet == "measured":
        zm, d = seen[4.3]
        rr, zz, tt, rz = (np.interp(z, zm, d.mean(0)[:, i]) for i in range(4))
        total = rr + zz + tt
        inlet = turn(rr / total, zz / total, tt / total, rz, C[..., None], S[..., None])
    dev, t0 = Device(a.device, a.threads), time.time()
    F = Filling(part, [gate], sym, h, lambda d: law.from_function(d, lambda rate, T, p: np.full(np.shape(rate), VISCOSITY), 533.0),
                T_melt=533.0, T_wall=533.0, k=0.3, rhocp=2e6, h_wall=0.0, fibres=Fibres(ASPECT, a.interaction, a.slow, inlet), device=dev)
    filled = (FRONT**2 - GATE**2) / (MOULD**2 - GATE**2)
    r = F.run(FLOW / 4, stop_fraction=filled, progress=lambda s, d: print(f"{s:5d} filled {d['fraction']:.3f}", flush=True) if s % 50 == 0 else None)
    A = F.num.unpack(F.A.numpy())
    out = {"provenance": provenance(seed=None, source="simulation, compared with published measurements"), "cells": int(part.sum()), "dx_mm": h[0] * 1e3, "nz": a.nz, "inlet": a.inlet, "C_I": a.interaction, "kappa": a.slow, "fill_time_s": float(r.history["t"][-1]),
           "filled": float(r.history["fraction"][-1]), "pressure_MPa": float(r.history["p_gate"][-1] / 1e6), "wall_time_s": time.time() - t0, "device": dev.name, "z_H": z, "places": {}}
    for rH, (zm, d) in seen.items():
        ring = np.abs(R - rH * THICK / 2) < 0.75 * h[0]
        M, c, s = matrix(A[ring]), C[ring][:, None], S[ring][:, None]
        er, et, ez = np.stack([c, s, 0 * c], -1), np.stack([-s, c, 0 * c], -1), np.array([0.0, 0.0, 1.0])
        parts = [np.einsum("...i,...ij,...j->...", u, M, v) for u, v in ((er, er), (ez * np.ones_like(er), ez * np.ones_like(er)), (et, et), (er, ez * np.ones_like(er)))]
        mean, spread = np.stack([q.mean(0) for q in parts], -1), np.stack([q.std(0) for q in parts], -1)
        at = np.stack([np.interp(zm, z, mean[:, i]) for i in range(4)], -1)
        obs = d.mean(0)
        out["places"][rH] = {"calculated": mean, "spread_over_the_angle": spread.max(0), "rms": dict(zip(NAMES, np.sqrt(((at - obs) ** 2).mean(0)))), "mean_error": dict(zip(NAMES, (at - obs).mean(0))),
                             "rms_between_the_disks": dict(zip(NAMES, np.sqrt(((d[0] - d[1]) ** 2).mean(0))))}
    tag = f"{a.inlet}_kappa{a.slow:g}_CI{a.interaction:g}_dx{a.dx:g}_nz{a.nz}"
    write_json(HERE / f"results_{tag}.json", out)
    for rH, q in out["places"].items():
        print(f"r/H {rH:5}: rms " + "  ".join(f"{k} {v:.3f} (disks {q['rms_between_the_disks'][k]:.3f}, mean {q['mean_error'][k]:+.3f})" for k, v in q["rms"].items()))
    print("RESULT", tag, json.dumps({k: out[k] for k in ("cells", "fill_time_s", "filled", "pressure_MPa", "wall_time_s")}))


if __name__ == "__main__":
    main()

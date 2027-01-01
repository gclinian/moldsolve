"""HDPE plate of Krebelj et al., Polymers 13, 138 (2021), 10.3390/polym13010138: cavity pressure with crystallisation, against the measurement.

The plate is 75.75 mm long, 35.43 mm wide and 1.21 mm thick. As in the paper the pressure measured at P1, 9.5 mm from the gate, drives a strip from there to the end; the pressures at
P2 and P3 are the result. measured.dat comes with the authors' case files (GPL-3.0, 10.5281/zenodo.4308529): time (s), P1, P2, P3 (Pa), 100 kPa is ambient.

    python run.py [--nz 16] [--dx 0.5] [--device cpu] [--no-crystals]
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

from moldsolve import crystal, pvt
from moldsolve.core import law
from moldsolve.core.device import Device
from moldsolve.core.fill import Filling
from moldsolve.core.pack import Packing
from moldsolve.materials import load_yaml, thermal
from moldsolve.shape import across_wall
from moldsolve.viscoelastic import solid_from_yaml
from moldsolve.grid import Spacing

HERE = Path(__file__).parent
MELT, WALL = 493.15, 323.15                                     # K, section 2.1 and case file
CONTACT = [[0.0, 1019.52], [1e8, 5383.56]]                      # Pa, W/m^2/K, section 2.3.4 and case file
GIVE = 0.75e-12                                                 # m/Pa, section 2.3.4
START, END, THICK = 9.5e-3, 75.75e-3, 1.21e-3
SENSORS = {"P2": 37.9e-3, "P3": 66.25e-3}                       # diameter 8 mm


def measured():
    t, *p = np.loadtxt(HERE / "measured.dat").T
    return t, {n: a - 1e5 for n, a in zip(("P1", "P2", "P3"), p)}


def run(nz=16, dx=0.5e-3, device=None, t_end=6.0, crystals=True, dt_max=0.05, **change):
    doc = load_yaml(HERE.parents[1] / "data/materials/hdpe_m80064.yaml")
    doc["crystallisation"] = {**doc["crystallisation"], **change}
    eos, dev = pvt.tait_from_yaml(doc), Device(device)
    model = crystal.from_yaml(doc) if crystals else None
    k, cp = thermal(doc, eos.b5)
    if not crystals:            # then the volume follows from the temperature and the pressure alone, with b7 to b9
        k, cp = (lambda T, f=f: np.where(T > eos.b5, f[0](T), f[1](T)) for f in (k, cp))
    t_m, p_m = measured()
    nx = round((END - START) / dx)
    h = ((END - START) / nx, 1e-3, THICK / 2 / (nz // 2))
    part = np.ones((nx, 1, nz // 2), bool)
    gate = np.zeros_like(part)
    gate[0] = True
    sym = (False, False, True, True, True, False)
    F = Filling(part, [gate], sym, h, lambda d: law.from_yaml(d, doc), T_melt=MELT, T_wall=WALL, k=k, cp=cp, rhocp=float((cp[0] if crystals else cp)(np.array(MELT))) / float(eos.v(1e7, MELT)),
                h_wall=CONTACT, crystals=model, device=dev)
    p1 = lambda t: max(float(np.interp(t, t_m, p_m["P1"])), 1e5)
    began = {"t": 0.0}
    t0 = time.time()
    # the melt is driven by the pressure at P1 from the beginning
    fr = F.run(part.sum() * np.prod(h) / 0.2, switch=lambda t, x, p: True, hold=lambda t: p1(t + began["t"]), stop_fraction=0.999)
    t_fill, hf = float(fr.history["t"][-1]), fr.history
    P = Packing(F, eos, cp, glass=solid_from_yaml(doc), thin=across_wall(part, Spacing(*h, sym)), give=GIVE / THICK)
    x = START + (np.arange(nx) + 0.5) * h[0]
    probes = [(np.abs(x - at) < 4e-3)[:, None, None] & (np.arange(nz // 2) == nz // 2 - 1) for at in SENSORS.values()]
    pr = P.run(lambda t: p1(t_fill + t), t_end=t_end - t_fill, dt_max=dt_max, late=1.0, probes=probes)
    return {"status": [fr.status, pr.status], "fill_time_s": t_fill, "t": (t_fill + pr.history["t"]).tolist(), **{n: pr.probes[:, i].tolist() for i, n in enumerate(SENSORS)}, "wall_time_s": time.time() - t0,
            "mass_error": float(np.abs(pr.history["mass_error"]).max()), "failed": int(pr.history["failed"].sum() + hf["failed"].sum()), "solid_s": (t_fill + pr.t_freeze[len(x) // 2, 0]).tolist(), "T_end_C": (pr.T[len(x) // 2, 0] - 273.15).tolist()}


def compare(out, until=4.0):
    t_m, p_m = measured()
    t = np.arange(out["fill_time_s"] + 0.1, until, 0.02)
    r = {}
    for n in SENSORS:
        a, b = np.interp(t, out["t"], out[n]), np.interp(t, t_m, p_m[n])
        half = lambda s, y: float(s[np.flatnonzero(y > 0.5 * y.max())[-1]])
        r[n] = {"rms_MPa": float(np.sqrt(np.mean((a - b) ** 2)) / 1e6), "largest_MPa": [float(np.max(a) / 1e6), float(b.max() / 1e6)], "down_to_half_s": [half(np.array(out["t"]), np.array(out[n])), half(t_m, p_m[n])]}
    return r


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--nz", type=int, default=16)
    a.add_argument("--dx", type=float, default=0.5)
    a.add_argument("--device")
    a.add_argument("--no-crystals", action="store_true")
    a = a.parse_args()
    out = run(a.nz, a.dx * 1e-3, a.device, crystals=not a.no_crystals)
    out["against_measurement"] = compare(out)
    print({k: v for k, v in out.items() if not isinstance(v, list) or k == "status"}, "\nsolid after", np.round(out["solid_s"], 2))
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / f"nz{a.nz}{'_no_crystals' if a.no_crystals else ''}.json").write_text(json.dumps(out))

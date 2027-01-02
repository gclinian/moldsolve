"""Comparison with an EXPERIMENT without a mould: residual stress in a disc of polycarbonate that is dipped hot into water.

R. Wimberger-Friedl, PhD thesis, TU Eindhoven 1991 (10.6100/IR364279), chapter 3.2: Makrolon CD 2000, 2 mm thick, from 160 to 23 C. No pressure, no flow, no friction, no ejection: only the
material data and the conduction of heat decide, so this is the test of pc_cd2000.yaml and of how the glass relaxes. The stress was measured in two ways on samples of the same age.

    python validation/pc_quench/run.py          # 10 seconds, writes results.json; plot.py draws it

Calculated with the one-dimensional program (_stress1d.py), which has the material law of the 3-D solver but no mould around the part; the 3-D solver always has one.
Not given: heat transfer to the water. The author found that temperatures inside follow an ideal quench, so the base case has a high one.
"""
import csv
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from _common import ROOT, provenance, write_json  # noqa: E402
from _stress1d import elastic, layer_removal, stress  # noqa: E402
from moldsolve.materials import load_yaml, thermal, value  # noqa: E402
from moldsolve.pvt import tait_from_yaml  # noqa: E402
from moldsolve.viscoelastic import glass_from_yaml  # noqa: E402

THICKNESS, HOT, BATH, DIPPED, DAY = 2e-3, 433.15, 296.15, 60.0, 86400.0           # m, K, K, s, s
STEP, DEGREE = 50e-6, 4                                                 # m, how much was milled off at a time; degree of the polynomial through the curvatures
CASES = {"base": {}, "no relaxation below the transition": {"ageing": None}, "measured after 1 hour": {"stored": DAY / 24}, "measured after 7 days": {"stored": 7 * DAY},
         "heat transfer 5000 W/m2K": {"film": 5e3}, "heat transfer 2000 W/m2K": {"film": 2e3}, "age / relaxation time at least 0.02": {"least": 0.02}, "finer (200 layers, half the step)": {"n": 200, "dt": 0.0025}}


def literature(name="wimberger1991_pc_quench.csv"):
    out = {}
    for r in csv.DictReader(line for line in (ROOT / "data/literature" / name).read_text().splitlines() if not line.startswith("#")):
        series, x, y = r.values()
        out.setdefault(series, []).append((float(x), float(y)))
    return {k: np.array(v).T for k, v in out.items()}


def read_by_milling(z, s, E, degree=DEGREE):
    """What layer removal would report for the stress s in a strip: the curvatures after every cut down to the middle, a polynomial through them, and the formula of Treuting and Read for one axis of stress."""
    half = THICKNESS / 2
    x, _, low = layer_removal(z, s, THICKNESS, E, 0.0)
    at = np.arange(1, round(half / STEP) + 1) * STEP
    left = half - at                                                    # height of the milled face above the middle
    fit = np.polynomial.Polynomial.fit(np.r_[half, left], np.r_[0.0, np.interp(left / half, x, low)], degree)
    y = np.linspace(0, half, 101)
    total = fit.integ()
    return y / half, E / 6 * ((half + y) ** 2 * fit.deriv()(y) + 4 * (half + y) * fit(y) - 2 * (total(half) - total(y))) / 1e6


def main():
    doc, lit = load_yaml("pc_cd2000"), literature()
    eos, glass, (_, cp) = tait_from_yaml(doc), glass_from_yaml(doc), thermal(doc, 423.4)
    E, nu = elastic(eos, glass, BATH)
    at = np.array([0.0, 0.25, 0.5, 0.7, 0.8, 0.9, 0.95, 1.0])
    out = {"provenance": provenance(seed=None, source="simulation, compared with published measurements"), "E_GPa": E / 1e9, "nu": nu, "runs": {}}
    print("z / half thickness".ljust(52), at)
    for name, kw in CASES.items():
        a = {"film": 2e4, "stored": 3 * DAY, "n": 100, "dt": 0.005} | kw            # the samples were "younger than one week"
        g = glass._replace(ageing=None) if "ageing" in a else glass._replace(ageing=glass.ageing._replace(least=a["least"])) if "least" in a else glass
        r = stress(eos, g, lambda t: 0.0, THICKNESS, T_melt=HOT, T_wall=BATH, t_eject=0.0, k=value(doc, "k"), cp_melt=float(cp(428.0)), cp_glass=float(cp(360.0)), T_room=BATH, n=a["n"], dt=a["dt"], storage=a["stored"], bath=(a["film"], DIPPED))
        z, s = r["z"], (1 - nu) * r["stress_MPa"]                           # a strip cut out of the disc has no stress across it
        y, milled = read_by_milling(z, s, E)
        out["runs"][name] = {"z": z, "stress_MPa": s, "read_by_milling": {"z": y, "stress_MPa": milled}, "rms_difference_MPa": {m: float(np.sqrt(((np.interp(x, z, s) - v) ** 2).mean())) for m, (x, v) in lit.items()}}
        print(name.ljust(52), np.interp(at, z, s).round(1), "rms from", {m: round(v, 2) for m, v in out["runs"][name]["rms_difference_MPa"].items()})
        if name == "base":
            print("    as milling would read it".ljust(52), np.interp(at, y, milled).round(1))
    for m, (x, v) in lit.items():
        print(("measured: " + m if m != "author" else "calculated by the author, elastic").ljust(52), np.interp(at, x, v).round(1))
    write_json(HERE / "results.json", out)


if __name__ == "__main__":
    main()

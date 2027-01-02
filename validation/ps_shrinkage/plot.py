"""Figure for docs/validation.md from the result files in this directory.   python validation/ps_shrinkage/plot.py [--dx 5 --nz 24 --dt 0.1]"""
import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from _common import ROOT  # noqa: E402

INK, INK2, BLUE, ORANGE = "#191919", "#666666", "#257de0", "#f47230"
plt.rcParams.update({"font.size": 8, "axes.edgecolor": "#cccccc", "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titlesize": 9, "axes.titlecolor": INK, "axes.titlelocation": "left", "legend.frameon": False, "figure.facecolor": "white"})
FRICTION = 0.33             # of the material file
STANDARD = {"packing_MPa": 35.0, "velocity_mm_s": 50.0, "melt_C": 230.0, "mould_C": 50.0}
TITLE = {"packing_MPa": ("Packing pressure", "MPa"), "velocity_mm_s": ("Speed of the screw", "mm/s"), "melt_C": ("Melt temperature", "°C"), "mould_C": ("Mould temperature", "°C")}


def table(dx, nz, dt):
    """{(gate, mould, friction; None: held until ejection): {(varied, value): result}} for one grid."""
    out = {}
    for p in HERE.glob("results_*.json"):
        r = json.loads(p.read_text())
        if (r["dx_mm"], r["nz"], r["dt_max"], r["h_wall"]) == (dx, nz, dt, 3000.0) and r["ageing"] and r["stored_s"] == 2 * 86400.0:
            out.setdefault((r["gate_mm"], r["mould_m_per_Pa"], None if r["held"] else r["friction"]), {})[r["varied"], r["condition"][r["varied"]]] = r
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dx", type=float, default=5.0)
    ap.add_argument("--nz", type=int, default=24)
    ap.add_argument("--dt", type=float, default=0.1)
    a = ap.parse_args()
    T = table(a.dx, a.nz, a.dt)
    base, held = T[1.2, 1.2e-12, FRICTION], T[1.2, 1.2e-12, None]
    rows = [r for r in csv.DictReader(line for line in (ROOT / "data/literature/jansen1998_ps_shrinkage.csv").read_text().splitlines() if not line.startswith("#"))]
    fig, ax = plt.subplots(1, 4, figsize=(10.5, 3.3), sharey=True, constrained_layout=True)
    errors = []
    for x, (k, (title, unit)) in zip(ax, TITLE.items()):
        calc = sorted((v, r["shrinkage_percent"]["length"], r["shrinkage_percent"]["width"]) for (n, v), r in base.items() if n == k)
        if STANDARD[k] not in [c[0] for c in calc]:                                      # the standard condition is stored once, under the packing pressure
            r = base["packing_MPa", 35.0]["shrinkage_percent"]
            calc = sorted([*calc, (STANDARD[k], r["length"], r["width"])])
        v, L, W = np.array(calc).T
        seen = np.array([[float(r["value"]), float(r["length_percent"]), float(r["width_percent"])] for r in rows if r["varied"] == k])
        for y, col, mark, way in ((L, BLUE, "o", "along the flow"), (W, ORANGE, "s", "across the flow")):
            x.plot(v, y, color=col, lw=2, label=f"calculated, {way}")
            x.plot(seen[:, 0], seen[:, 1 + (mark == "s")], marker=mark, ls="none", ms=5, mfc="white", mec=col, mew=1.4, label=f"measured, {way}", zorder=5)
        if k == "packing_MPa":
            x.plot(v, [held[k, p]["shrinkage_percent"]["length"] for p in v], color=INK2, lw=1.2, ls=(0, (4, 3)), label="calculated, if the mould held the plate until ejection")
        errors += [(k, p, L[i] - m[1], W[i] - m[2]) for i, p in enumerate(v) for m in seen if m[0] == p]
        x.set(title=title, xlabel=unit, ylim=(0, 0.75))
        x.grid(axis="y", color="#eeeeee", lw=0.7)
        x.set_axisbelow(True)
    ax[0].set_ylabel("shrinkage in the plane (%)")
    h, l = ax[0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside lower center", ncols=3, labelcolor=INK2)
    fig.savefig(ROOT / "docs/figures/ps_shrinkage.png", dpi=170)
    for e in errors:
        print(f"{e[0]:14s} {e[1]:6g}  calculated - measured: length {e[2]:+.3f}, width {e[3]:+.3f}")
    d = np.array([e[2:] for e in errors])
    print("rms length, width", np.sqrt((d**2).mean(0)), "mean", d.mean(0))
    for c in T:
        print(c, {f"{k}={v:g}": round(r["shrinkage_percent"]["length"], 3) for (k, v), r in sorted(T[c].items())})


if __name__ == "__main__":
    main()

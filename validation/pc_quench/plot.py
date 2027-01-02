"""Figure for the two comparisons with polycarbonate: the plate (results of ps_plate) and the quenched disc (results.json of this directory).   python validation/pc_quench/plot.py"""
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
from _common import ROOT  # noqa: E402
from run import literature  # noqa: E402

PLATE = ROOT / "validation/ps_plate"
INK, INK2, BLUE, ORANGE = "#191919", "#666666", "#257de0", "#f47230"
plt.rcParams.update({"font.size": 8, "axes.edgecolor": "#cccccc", "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titlesize": 9, "axes.titlecolor": INK, "axes.titlelocation": "left", "legend.frameon": False, "figure.facecolor": "white"})
DOT, DASH = dict(ls="none", ms=4.5, mfc="white", mec=INK, mew=1.1, zorder=5), dict(color=INK2, lw=1.2, ls=(0, (4, 3)))


def main():
    read = lambda tag: json.loads((PLATE / f"results_{tag}.json").read_text())
    runs = ((read("pc_dx5_nz24_dt0.1_mould2_noageing"), ORANGE, "calculated, nothing relaxes below the transition"), (read("pc_dx5_nz24_dt0.1_mould2"), BLUE, "calculated"))
    P, S, disc = literature("douven1991_pc_pressure.csv"), literature("douven1991_pc_stress.csv"), literature("wimberger1991_pc_quench.csv")
    quench = json.loads((HERE / "results.json").read_text())["runs"]
    fig, ax = plt.subplots(1, 3, figsize=(10.5, 3.6), constrained_layout=True)
    for n, mark, at, ls in (("P3", "o", (3.55, 22), "-"), ("P4", "s", (1.05, 9), (0, (2, 1)))):
        ax[0].plot(runs[1][0]["time_s"], runs[1][0]["pressure_MPa"][n], color=BLUE, lw=2, ls=ls)
        ax[0].plot(*P[n], marker=mark, **DOT)
        ax[0].text(*at, f"{n}, " + ("41 mm (circles)" if n == "P3" else "110 mm\n(broken line,\nsquares)"), color=INK2)
    ax[0].set(title="Plate: cavity pressure", xlabel="time from the start of injection (s)", ylabel="MPa", xlim=(0.5, 8), ylim=(-1, 52))
    for r, c, s in runs:
        ax[1].plot(r["stress_MPa"]["z"], r["stress_MPa"]["x57_xx"], color=c, lw=2, label=s)
    ax[1].plot(*S["authors"], **DASH, label="calculated by the author of the measurement")
    ax[1].plot(*S["measured"], marker="o", **DOT, label="measured (stress: by milling layers off)")
    ax[1].set(title="Plate: residual stress", xlabel="height above the middle plane / half thickness", ylabel="MPa", xlim=(0, 1.01))
    for name, c in (("no relaxation below the transition", ORANGE), ("base", BLUE)):
        ax[2].plot(quench[name]["z"], quench[name]["stress_MPa"], color=c, lw=2)
    ax[2].plot(*disc["author"], **DASH)
    ax[2].plot(*disc["layer removal"], marker="o", **DOT)
    ax[2].plot(*disc["sectioning"], marker="D", **DOT | {"ms": 4}, label="measured on sections, by birefringence")
    ax[2].set(title="Disc dipped in water, no mould: residual stress", xlabel="height above the middle plane / half thickness", ylabel="MPa", xlim=(0, 1.01))
    for x in ax:
        x.grid(axis="y", color="#eeeeee", lw=0.7)
        x.set_axisbelow(True)
    for x in ax[1:]:
        x.axhline(0, color="#dddddd", lw=0.8, zorder=0)
    (h, l), (h2, l2) = (x.get_legend_handles_labels() for x in ax[1:])
    fig.legend(h + h2, l + l2, loc="outside lower center", ncols=3, labelcolor=INK2)
    fig.savefig(ROOT / "docs/figures/pc_quench.png", dpi=170)


if __name__ == "__main__":
    main()

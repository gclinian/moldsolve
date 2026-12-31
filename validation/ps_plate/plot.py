"""Figure for docs/validation.md from the result files in this directory.   python validation/ps_plate/plot.py [--fine TAG]"""
import argparse
import json

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from run import HERE, ROOT, literature  # noqa: E402

INK, INK2, BLUE, ORANGE, AQUA = "#191919", "#666666", "#257de0", "#f47230", "#00b894"
plt.rcParams.update({"font.size": 8, "axes.edgecolor": "#cccccc", "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titlesize": 9, "axes.titlecolor": INK, "axes.titlelocation": "left", "legend.frameon": False, "figure.facecolor": "white"})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nz", type=int, default=24)
    a = ap.parse_args()
    read = lambda tag: json.loads((HERE / f"results_{tag}.json").read_text())
    base = f"dx5_nz{a.nz}_dt0.1"
    main_, low, high = (read(f"{base}_beta{b}_mould2") for b in ("43.45", "31.35", "55.55"))
    printed, viscosity = read(base), read(f"{base}_beta43.45")
    P, S = literature("zoetelief1996_ps_pressure.csv"), literature("zoetelief1996_ps_stress.csv")
    fig, ax = plt.subplots(1, 3, figsize=(10.5, 3.5), constrained_layout=True)
    runs = ((printed, ORANGE, "all data as printed in the paper"), (viscosity, AQUA, "independent pressure coefficient of the viscosity"), (main_, BLUE, "the same, and mould compliance over the half gap"))
    for i, (n, where) in enumerate((("P3", "41 mm from the entrance"), ("P4", "110 mm from the entrance"))):
        t = np.linspace(1.3, 26, 400)
        at = lambda r: np.interp(t, r["time_s"], r["pressure_MPa"][n])
        ax[i].fill_between(t, at(low), at(high), color=BLUE, alpha=0.15, lw=0, label="range of the pressure coefficient, ±12.1 GPa⁻¹")
        for r, c, s in runs:
            ax[i].plot(t, at(r), color=c, lw=2, label=s)
        ax[i].plot(*P[n + " authors"], color=INK2, lw=1.2, ls=(0, (4, 3)), label="calculated by the authors")
        ax[i].plot(*P[n], "o", ms=4.5, mfc="white", mec=INK, mew=1.1, label="measured", zorder=5)
        ax[i].set(title=f"Cavity pressure {n}, {where}", xlabel="time from the start of injection (s)", ylabel="MPa" if i == 0 else None, xlim=(0, 26.5), ylim=(-1, 55))
    for r, c, _ in runs:
        ax[2].plot(r["stress_MPa"]["z"], r["stress_MPa"]["x57_xx"], color=c, lw=2)
    ax[2].plot(*S["authors"], color=INK2, lw=1.2, ls=(0, (4, 3)))
    ax[2].plot(*S["measured"], "o", ms=4.5, mfc="white", mec=INK, mew=1.1, zorder=5)
    ax[2].axhline(0, color="#dddddd", lw=0.8, zorder=0)
    ax[2].set(title="In-plane residual stress, 57 mm", xlabel="height above the middle plane / half thickness", ylabel="MPa", xlim=(0, 1.01))
    for x in ax:
        x.grid(axis="y", color="#eeeeee", lw=0.7)
        x.set_axisbelow(True)
    fig.legend(*ax[0].get_legend_handles_labels(), loc="outside lower center", ncols=3, labelcolor=INK2)
    fig.savefig(ROOT / "docs/figures/ps_plate.png", dpi=170)


if __name__ == "__main__":
    main()

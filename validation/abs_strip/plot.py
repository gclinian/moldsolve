"""Figure for docs/validation.md from the result files in this directory.   python validation/abs_strip/plot.py"""
import json

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from run import HERE, MIDDLE, ROOT, literature  # noqa: E402

INK, INK2, BLUE, ORANGE = "#191919", "#666666", "#257de0", "#f47230"
plt.rcParams.update({"font.size": 8, "axes.edgecolor": "#cccccc", "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titlesize": 9, "axes.titlecolor": INK, "axes.titlelocation": "left", "legend.frameon": False, "figure.facecolor": "white"})
DOT = dict(marker="o", ls="none", ms=4, mfc="white", mec=INK, mew=1)


def main():
    read = lambda tag: json.loads((HERE / f"results_{tag}.json").read_text())
    main_, printed = read("dx5_nz50_dt0.1_mould2"), read("dx5_nz50_dt0.1_mould1")
    P, S, K = literature("pressure"), literature("stress"), literature("curvature")
    fig, ax = plt.subplots(1, 3, figsize=(10.5, 3.7), constrained_layout=True)
    runs = ((printed, ORANGE, "mould compliance as printed"), (main_, BLUE, "mould compliance over the half gap, as found for the PS plate"))
    for r, c, s in runs:
        for n in ("P2", "P3"):
            ax[0].plot(r["time_s"], r["pressure_MPa"][n], color=c, lw=2, label=s if n == "P2" else None)
    for n in ("P2", "P3"):
        ax[0].plot(*P[n + " authors"], color=INK2, lw=1.2, ls=(0, (4, 3)), label="calculated by the authors" if n == "P2" else None)
        ax[0].plot(*P[n], **DOT, label="measured" if n == "P2" else None, zorder=5)
    ax[0].text(13.2, 16.5, "P2, 50 mm", color=INK2)
    ax[0].text(1.5, 5, "P3, 255 mm", color=INK2)
    ax[0].set(title="Cavity pressure", xlabel="time from the start of injection (s)", ylabel="MPa", xlim=(0, 27), ylim=(-1, 55))
    key = f"x{1e3 * MIDDLE:.0f}_xx"
    ax[1].plot(main_["stress_MPa"]["z"], main_["stress_MPa"][key], color=BLUE, lw=2)
    ax[1].plot(*S["authors"], color=INK2, lw=1.2, ls=(0, (4, 3)))
    ax[1].plot(*S["measured x"], **DOT, zorder=5)
    ax[1].axhline(0, color="#dddddd", lw=0.8, zorder=0)
    ax[1].set(title="Residual stress along the flow", xlabel="height / half thickness", ylabel="MPa", xlim=(-1.01, 1.01))
    m = main_["milled_curvature_per_m"]
    z = np.array(m["z"])
    for side, keep in (("low", z < 0.3), ("high", z > -0.3)):
        ax[2].plot(z[keep], np.array(m[f"{side} side milled"], float)[keep], color=BLUE, lw=2)
        ax[2].plot(*K[f"x {side}"], **DOT, zorder=5)
        ax[2].plot(*K[f"y {side}"], marker="x", ls="none", ms=4, mec=INK2, mew=1, label="measured, bars cut across the flow" if side == "low" else None)
    ax[2].axhline(0, color="#dddddd", lw=0.8, zorder=0)
    ax[2].set(title="Curvature after milling down to this height", xlabel="height / half thickness", ylabel="1/m", xlim=(-1.01, 1.01), ylim=(-0.4, 4))
    for x in ax:
        x.grid(axis="y", color="#eeeeee", lw=0.7)
        x.set_axisbelow(True)
    h, l = ax[0].get_legend_handles_labels()
    h2, l2 = ax[2].get_legend_handles_labels()
    fig.legend(h + h2, l + l2, loc="outside lower center", ncols=3, labelcolor=INK2)
    fig.savefig(ROOT / "docs/figures/abs_strip.png", dpi=170)


if __name__ == "__main__":
    main()

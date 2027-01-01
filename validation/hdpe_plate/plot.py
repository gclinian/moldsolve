"""Figure from the result files in this directory.   python validation/hdpe_plate/plot.py"""
import json

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from run import HERE, SENSORS, measured  # noqa: E402

INK, INK2, BLUE, ORANGE = "#191919", "#666666", "#257de0", "#f47230"
plt.rcParams.update({"font.size": 8, "axes.edgecolor": "#cccccc", "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titlesize": 9, "axes.titlecolor": INK, "axes.titlelocation": "left", "legend.frameon": False, "figure.facecolor": "white"})


def main():
    read = lambda tag: json.loads((HERE / "results" / f"{tag}.json").read_text())
    runs = ((read("nz24_no_crystals"), ORANGE, "calculated without kinetics and their heat"), (read("nz48"), BLUE, "calculated with crystallisation"))
    t, p = measured()
    fig, ax = plt.subplots(1, 2, figsize=(8.4, 3.3), constrained_layout=True, sharey=True)
    for x, n in zip(ax, SENSORS):
        x.plot(t, p["P1"] / 1e6, color="#bbbbbb", lw=1.2, label="measured at P1, imposed")
        for r, c, s in runs:
            x.plot([0, r["fill_time_s"], *r["t"]], [0, 0, *np.array(r[n]) / 1e6], color=c, lw=2, label=s)
        at = np.arange(0.1, 6, 0.15)
        x.plot(at, np.interp(at, t, p[n]) / 1e6, marker="o", ls="none", ms=4, mfc="white", mec=INK, mew=1, label="measured", zorder=5)
        x.set(title=f"{n}, {1e3 * SENSORS[n]:.0f} mm from the gate", xlabel="time (s)", xlim=(0, 6), ylim=(-1, 68))
        x.grid(axis="y", color="#eeeeee", lw=0.7)
        x.set_axisbelow(True)
    ax[0].set_ylabel("cavity pressure (MPa)")
    fig.legend(*ax[0].get_legend_handles_labels(), loc="outside lower center", ncols=4, labelcolor=INK2)
    fig.savefig(HERE.parents[1] / "docs/figures/hdpe_plate.png", dpi=170)


if __name__ == "__main__":
    main()

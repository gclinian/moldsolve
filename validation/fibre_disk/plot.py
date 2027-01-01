"""Figure from the result files in this directory.   python validation/fibre_disk/plot.py"""
import json

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from run import HERE, NAMES, measured  # noqa: E402

INK, INK2, BLUE, ORANGE = "#191919", "#666666", "#257de0", "#f47230"
plt.rcParams.update({"font.size": 8, "axes.edgecolor": "#cccccc", "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titlesize": 9, "axes.titlecolor": INK, "axes.titlelocation": "left", "legend.frameon": False, "figure.facecolor": "white"})


def main():
    r = json.loads((HERE / "results_measured_kappa0.4_CI0.0112_dx0.75_nz24.json").read_text())
    z, seen = np.array(r["z_H"]), measured()
    fig, ax = plt.subplots(1, 3, figsize=(8.4, 3.4), constrained_layout=True, sharey=True)
    for x, (rH, where) in zip(ax, ((11.0, " from the centre"), (32.0, " from the centre"), (68.0, ", near the front"))):
        zm, d = seen[rH]
        calc = np.array(r["places"][str(rH)]["calculated"])
        for n, c, name in (("rr", BLUE, "along the flow"), ("tt", ORANGE, "around the gate")):
            i = NAMES.index(n)
            x.plot(z, calc[:, i], color=c, lw=2, label=f"calculated, {name}")
            for k, mark in enumerate(("o", "s")):
                x.plot(zm, d[k, :, i], mark, ls="none", ms=4, mfc="white", mec=c, mew=1.2, label=f"measured, {name}" if k == 0 else None, zorder=5)
        x.set(title=f"{1e3 * rH * 0.69e-3:.1f} mm{where}", xlabel="height / half thickness", xlim=(-1, 1), ylim=(0, 1))
        x.grid(axis="y", color="#eeeeee", lw=0.7)
        x.set_axisbelow(True)
    ax[0].set_ylabel("share of the orientation")
    fig.legend(*ax[0].get_legend_handles_labels(), loc="outside lower center", ncols=4, labelcolor=INK2)
    fig.savefig(HERE.parents[1] / "docs/figures/fibre_disk.png", dpi=170)


if __name__ == "__main__":
    main()

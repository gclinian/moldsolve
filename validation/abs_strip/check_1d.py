"""Is the residual stress of the 3-D solver right for its own cavity pressure? The separate one-dimensional model (_stress1d.py) with the pressure of the 3-D run at the same place.

    python validation/abs_strip/run.py --nz 50 --mould 2      # first: it leaves the .npz file that is read here
    python validation/abs_strip/check_1d.py                   # a few seconds

Also: the same with the measured pressure (as in ps_plate/stress_cause.py), and with the transition of the p-v-T data moved to where the relaxation data put it. The p-v-T data belong to
another grade of ABS, and the two temperatures cannot differ by 12 K in one material.
"""
import json
import sys

import numpy as np

from run import HERE, MIDDLE, T_EJECT, T_FILLED, T_MELT, THICKNESS, WALLS

sys.path.insert(0, str(HERE.parent / "ps_plate"))
from stress_cause import Specimen  # noqa: E402
from _common import provenance, write_json  # noqa: E402

CONTACT = 0.6                                                       # s, when the melt reaches the middle


def main(tag="dx5_nz50_dt0.1_mould2"):
    s = Specimen("abs_novodur_p2x.yaml", "zoetelief1996_abs_pressure.csv", (("P2", 50), ("P3", 255)), 1e3 * MIDDLE, CONTACT, h=THICKNESS, T_melt=T_MELT, T_wall=WALLS, t_eject=T_EJECT)
    r, d = json.loads((HERE / f"results_{tag}.json").read_text())["stress_MPa"], np.load(HERE / f"{tag}.npz")
    i = round(MIDDLE / 0.3 * d["T"].shape[0] - 0.5)
    t, p = d["t_freeze"][i, 0] + T_FILLED, d["p_freeze"][i, 0]      # every layer keeps the pressure at the moment when it became solid: together the history of the pressure
    order = np.argsort(t)[2:]                                       # not the outermost layers, which are solid before the pressure is up
    t, p = t[order], p[order]
    measured = s.pressure
    local = lambda x: float(np.interp(x + CONTACT, t, p))
    shift = float(s.m.glass.T_set()) - s.m.eos.b5
    runs = {"3-D": (np.array(r["z"]), np.array(r[f"x{1e3 * MIDDLE:.0f}_xx"]))}
    for name, pressure, eos in (("1-D, pressure of the 3-D run", local, {}), ("1-D, measured pressure", measured, {}), (f"1-D, pressure of the 3-D run, p-v-T transition {shift:.1f} K higher", local, {"b5": s.m.eos.b5 + shift})):
        s.pressure = pressure
        q = s.run(eos=eos)
        runs[name] = q["z"], q["stress_MPa"]
    out = {n: {"min_low_MPa": float(q[z < 0].min()), "min_high_MPa": float(q[z > 0].min()), "core_MPa": float(np.interp(0, z, q))} for n, (z, q) in runs.items()}
    z = np.linspace(-0.95, 0.95, 39)
    out["largest_difference_MPa"] = float(np.abs(np.interp(z, *runs["3-D"]) - np.interp(z, *runs["1-D, pressure of the 3-D run"])).max())
    for n, v in out.items():
        print(n, v)
    write_json(HERE / "check_1d.json", {"provenance": provenance(seed=None, source="simulation"), **out})


if __name__ == "__main__":
    main()

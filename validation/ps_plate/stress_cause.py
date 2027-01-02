"""Why is the measured residual stress of the plates of Zoetelief et al. (1996) smaller than calculated? One-dimensional checks with the MEASURED cavity pressure as input.

    python validation/ps_plate/stress_cause.py          # a minute, writes stress_cause.json

Compared is the curvature of a milled bar, not the stress: the stress is a derivative of the curvature after a polynomial fit, the curvature is what was measured. For specimen A only the
stress is printed, so its curvature is put together from that.
"""
import csv
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from _common import ROOT, provenance, write_json  # noqa: E402
from _plate import Polymer  # noqa: E402
from _stress1d import elastic, layer_removal, stress  # noqa: E402

T_ROOM = 296.0
DEPTHS = (0.8, 0.6, 0.4, 0.2, 0.0)


def table(name):
    out = {}
    for r in csv.DictReader(line for line in (ROOT / "data/literature" / name).read_text().splitlines() if not line.startswith("#")):
        k, x, y = r.values()
        out.setdefault(k, []).append((float(x), float(y)))
    return {k: np.array(sorted(v)).T for k, v in out.items()}


class Specimen:
    def __init__(self, material, pressures, sensors, x, contact, **cond):
        self.m, self.cond, self.contact = Polymer(material), cond, contact
        lit, (a, b) = table(pressures), sensors
        share = (x - a[1]) / (b[1] - a[1])
        ends = lambda k: (np.r_[0, 0.99, 1.2, lit[k][0], 99], np.r_[0, 5, lit[k][1][0], lit[k][1], lit[k][1][-1] if lit[k][0][-1] > 25 else 0])
        ta, tb = ends(a[0]), ends(b[0])
        self.pressure = lambda t: 1e6 * float((1 - share) * np.interp(t + contact, *ta) + share * np.interp(t + contact, *tb))

    def run(self, glass=None, eos=None, scale=1.0, **kw):
        m, c = self.m, self.cond | kw
        g, e = m.glass._replace(**(glass or {})), m.eos._replace(**(eos or {}))
        c["t_eject"] -= self.contact
        r = stress(e, g, lambda t: scale * self.pressure(t), k=m.k, cp_melt=m.cp_melt, cp_glass=m.cp_glass, T_room=T_ROOM, **c)
        E, nu = elastic(e, g, T_ROOM)
        x, low, high = layer_removal(r["z"], r["stress_MPa"], c["h"], E, nu, r["curvature_per_m"])
        r["milled"] = [float((np.interp(-d, x, low) + np.interp(d, x, high)) / 2) for d in DEPTHS]           # mean of both sides: the bow of the bar drops out
        return r


def main():
    ps = Specimen("ps_678e.yaml", "zoetelief1996_ps_pressure.csv", (("P3", 41), ("P4", 110)), 57.5, 0.6, h=2e-3, T_melt=473.0, T_wall=328.0, t_eject=26.1)
    abs_ = Specimen("abs_novodur_p2x.yaml", "zoetelief1996_abs_pressure.csv", (("P2", 50), ("P3", 255)), 152.5, 0.6, h=2.5e-3, T_melt=513.0, T_wall=(325.0, 321.0), t_eject=27.4)
    seen, k = table("zoetelief1996_ps_stress.csv"), table("zoetelief1996_abs_curvature.csv")
    E, nu = elastic(ps.m.eos, ps.m.glass, T_ROOM)
    x, _, high = layer_removal(*seen["measured"], 2e-3, E, nu)
    measured = {"PS": [float(np.interp(d, x, high)) for d in DEPTHS],
                "ABS": [float(np.mean([np.interp(-d, *k[f"{c} low"]) for c in "xy"] + [np.interp(d, *k[f"{c} high"]) for c in "xy"])) for d in DEPTHS]}
    trials = {"base": {}, "as the authors: pressure does not shift the relaxation, none below the transition": {"glass": {"s": 0.0, "ageing": None}}, "relaxation 10 K lower": None, "relaxation 10 K higher": None,
              "no relaxation below the transition (as up to version 0.2.0)": {"glass": {"ageing": None}}, "stored for 1 hour": {"storage": 3600.0}, "stored for 12 days": {"storage": 1e6}, "wall film 1000 W/m2/K": {"h_wall": 1000.0}, "pressure x 0.5": {"scale": 0.5}, "finer (200 layers, half the step)": {"n": 200, "dt": 0.01}}
    out = {"provenance": provenance(seed=None, source="simulation, compared with published measurements"), "depths_z_over_half_thickness": DEPTHS, "measured_curvature_per_m": measured, "runs": {}}
    for name, s in (("PS", ps), ("ABS", abs_)):
        print(name, "measured curvature", np.round(measured[name], 3))
        for t, kw in trials.items():
            kw = {"glass": {"Tr": s.m.glass.Tr + (10 if "higher" in t else -10)}} if kw is None else kw
            r = s.run(**kw)
            q, z = r["stress_MPa"], r["z"]
            ratio = [a / b for a, b in zip(r["milled"], measured[name])]
            out["runs"][f"{name}: {t}"] = {"stress_min_MPa": float(q.min()), "at_z": float(abs(z[q.argmin()])), "core_MPa": float(np.interp(0, z, q)), "surface_MPa": float(q[-1]), "bow_per_m": r["curvature_per_m"],
                                          "milled_curvature_per_m": r["milled"], "calculated_over_measured": ratio}
            print(f"  {t:81s} min {q.min():6.2f} at {abs(z[q.argmin()]):.2f}  core {np.interp(0, z, q):5.2f}  calculated/measured curvature", np.round(ratio, 2), flush=True)
    write_json(HERE / "stress_cause.json", out)


if __name__ == "__main__":
    main()

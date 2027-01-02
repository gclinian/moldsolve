"""Third comparison with an injection-moulding EXPERIMENT: shrinkage of a polystyrene plate under eleven moulding conditions.

Jansen, van Dijk, Husselman, Polym. Eng. Sci. 38, 838 (1998), plate 300 x 120 x 2.4 mm with a film gate, PS 678E: the grade of moldsolve/data/ps_678e.yaml, whose data come from
another laboratory paper (Zoetelief et al. 1996) and are not touched here. Measured: the distance of grid points 50 mm apart around the middle, two days after moulding.

    python validation/ps_shrinkage/run.py --vary packing_MPa --value 70 [--gate 1.2 --mould 1.2e-12]

Not given in the paper, so the comparison is made for a range: thickness of the film gate, stiffness of the mould, pressure lost between the screw and the plate (taken as zero).
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from _common import ROOT, provenance, write_json  # noqa: E402
from _plate import Polymer, cycle, free  # noqa: E402
from moldsolve.grid import Spacing  # noqa: E402

LENGTH, WIDTH, THICKNESS = 0.300, 0.120, 0.0024                     # m
STANDARD = {"packing_MPa": 35.0, "velocity_mm_s": 50.0, "melt_C": 230.0, "mould_C": 50.0}
STORED = 2 * 86400.0                                                 # s, from moulding to measuring
HOLD, COOL, T_ROOM, H_WALL = 15.0, 20.0, 296.0, 3000.0              # s, s (Table 2), K, W/m^2/K (as for the plate of Zoetelief; not given here)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vary", choices=list(STANDARD), default="packing_MPa")
    ap.add_argument("--value", type=float)
    ap.add_argument("--gate", type=float, default=1.2, help="mm, thickness of the film gate; 2.4 = the full wall")
    ap.add_argument("--mould", type=float, default=1.2e-12, help="m/Pa, opening of the mould; 1.2e-12 is that of the ABS strip of Zoetelief with the reading of the polystyrene plate, 0 = rigid")
    ap.add_argument("--dx", type=float, default=5.0)
    ap.add_argument("--nz", type=int, default=24, help="cells over half the thickness")
    ap.add_argument("--dt-max", type=float, default=0.1)
    ap.add_argument("--h-wall", type=float, default=H_WALL)
    ap.add_argument("--solver", choices=("warp", "jax"), default="warp", help="jax: the older solver, for comparison")
    ap.add_argument("--held", action="store_true", help="the mould holds the plate in its plane until ejection")
    ap.add_argument("--stored", type=float, default=STORED, help="s, from moulding to measuring")
    ap.add_argument("--no-ageing", action="store_true", help="leave out the relaxation below the transition")
    ap.add_argument("--friction", type=float, help="coefficient between plate and mould, by default that of the material file")
    ap.add_argument("--device", help="of the Warp solver: cpu, cuda:0")
    a = ap.parse_args()
    c = STANDARD | ({} if a.value is None else {a.vary: a.value})
    T_melt, T_wall = c["melt_C"] + 273.15, c["mould_C"] + 273.15
    m = Polymer("ps_678e", beta=43.45, T_melt=473.0, ageing=not a.no_ageing)      # pressure coefficient of the viscosity: the choice made for the polystyrene plate
    nx, ny = round(LENGTH / a.dx * 1e3), round(WIDTH / 2 / a.dx * 1e3)
    g = Spacing(LENGTH / nx, WIDTH / 2 / ny, THICKNESS / 2 / a.nz, (False, False, True, False, True, False))      # half the width, half the thickness
    cavity = np.ones((nx + 1, ny, a.nz), bool)
    cavity[0, :, round(a.nz * a.gate / 2.4):] = False                                # one column of cells in front of the plate is the film gate
    gate = cavity & (np.arange(nx + 1)[:, None, None] == 0)
    x = (np.arange(nx + 1) - 0.5) * g.dx
    flow = 6.818e-3 * c["velocity_mm_s"] * WIDTH * THICKNESS / 4                     # front velocity from Table 2
    hold = lambda t_fill, p_end: lambda t: c["packing_MPa"] * 1e6 if t < HOLD else None
    give = a.mould / THICKNESS
    probes = [cavity & (np.abs(x - s) < 0.51 * g.dx)[:, None, None] & (np.arange(a.nz) == a.nz - 1) for s in (0.014, 0.150, 0.286)]
    t_fill = LENGTH / (6.818e-3 * c["velocity_mm_s"])
    r, t_fill, info = cycle(m, cavity, gate, g, flow=flow, T_melt=T_melt, T_wall=T_wall, h_wall=a.h_wall, hold=hold, t_eject=t_fill + HOLD + COOL, give=give, probes=probes, dt_max=a.dt_max, solver=a.solver, device=a.device, held=a.held, friction=a.friction, store=(a.stored, T_ROOM), log=lambda *s: print(*s, flush=True))
    w = free(m, r, cavity, g, T_ROOM, give)
    n, u = w.nodes, w.displacement
    spot = (np.abs(n[:, 0] - g.dx - 0.150) < 0.0251) & (n[:, 1] < 0.0251) & (n[:, 2] > THICKNESS / 2 - 1e-9)      # the outer face, where the grid is engraved
    s = {k: float(-100 * np.polyfit(n[spot, i], u[spot, i], 1)[0]) for i, k in enumerate(("length", "width"))}
    lit = [q for q in csv.DictReader(line for line in (ROOT / "data/literature/jansen1998_ps_shrinkage.csv").read_text().splitlines() if not line.startswith("#")) if q["varied"] == a.vary and float(q["value"]) == c[a.vary]]
    seen = {k: float(lit[0][f"{k}_percent"]) for k in s} if lit else None
    out = {"provenance": provenance(seed=None, source="simulation, compared with published measurements"), **info, "condition": c, "varied": a.vary, "gate_mm": a.gate, "mould_m_per_Pa": a.mould, "held": a.held, "ageing": not a.no_ageing, "stored_s": a.stored, "friction": m.friction if a.friction is None else a.friction,
           "h_wall": a.h_wall, "dx_mm": a.dx, "nz": a.nz, "dt_max": a.dt_max, "shrinkage_percent": s, "measured_percent": seen, "time_s": t_fill + r.history["t"], "pressure_MPa": {n: r.probes[:, i] / 1e6 for i, n in enumerate(("P1", "P2", "P3"))}}
    half = r.p_freeze[int(np.abs(x - 0.150).argmin()), 0] / 1e6
    out["pressure_when_solidified_MPa"] = {"layers": half, "mean": float(half.mean())}
    tag = f"{a.vary}{c[a.vary]:g}_gate{a.gate:g}_mould{a.mould:g}_dx{a.dx:g}_nz{a.nz}" + (f"_dt{a.dt_max:g}" if a.dt_max != 0.1 else "") + (f"_h{a.h_wall:g}" if a.h_wall != H_WALL else "") + ("_held" if a.held else "") + ("_noageing" if a.no_ageing else "") + ("" if a.stored == STORED else f"_stored{a.stored:g}") + ("" if a.friction is None else f"_friction{a.friction:g}") + ("_jax" if a.solver == "jax" else "")
    write_json(HERE / f"results_{tag}.json", out)
    print(json.dumps({k: v for k, v in out.items() if k not in ("provenance", "time_s", "pressure_MPa", "pressure_when_solidified_MPa")}, default=float))
    print("RESULT", tag, "calculated", s, "measured", seen, "mean pressure when solidified", round(out["pressure_when_solidified_MPa"]["mean"], 2))


if __name__ == "__main__":
    main()

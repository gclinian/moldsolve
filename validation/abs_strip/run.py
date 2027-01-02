"""Second comparison with an injection-moulding EXPERIMENT: cavity pressure, residual stress and bow of an ABS strip cooled unevenly.

Zoetelief, Douven, Ingen Housz, Polym. Eng. Sci. 36, 1886 (1996), specimen B: strip 300 x 75 x 2.5 mm, Novodur P2X, melt 513 K, walls 325 K and 321 K with 3000 W/m^2/K.
All material data come from the same paper (moldsolve/data/abs_novodur_p2x.yaml); nothing is fitted. Input: the pressure P1 measured near the entrance.
Compared: the pressures P2 and P3, the in-plane stress across the thickness, the curvature after milling (raw data of the stress), and the curvature of the whole bar.

    python validation/abs_strip/run.py [--dx 5 --nz 50] [--mould 2]

The printed flow rate, 1.2e-5 m^3/s, would need 4.7 s to fill the strip, but P3 rises after 1.0 s and the filling peak of P1 is at 1.17 s. Four times as much fits both, so the
printed value probably belongs to a quarter of the strip. --mould 2 is the reading of the mould compliance found for specimen A, taken over unchanged.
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
from _stress1d import elastic, layer_removal  # noqa: E402
from moldsolve.grid import Spacing  # noqa: E402

LENGTH, WIDTH, THICKNESS = 0.300, 0.075, 0.0025                    # m
FLOW, T_MELT, WALLS, H_WALL = 4.8e-5, 513.0, (325.0, 321.0), 3000.0  # m^3/s, K, K (low side, high side), W/m^2/K
MOULD = 6.0e-13 / THICKNESS                                        # 1/Pa, opening of the mould relative to the thickness, p. 1896
T_FILLED, T_EJECT, T_ROOM = 1.17, 27.4, 296.0                      # s (Fig. 13), s (Fig. 13), K (assumed)
SENSORS = {"P2": 0.050, "P3": 0.255}                               # m from the entrance, Fig. 4
MIDDLE = 0.1525                                                    # m, "between P2 and P3"


def literature(kind):
    out = {}
    for r in csv.DictReader(line for line in (ROOT / f"data/literature/zoetelief1996_abs_{kind}.csv").read_text().splitlines() if not line.startswith("#")):
        k, x, y = r.values()
        out.setdefault(k, []).append((float(x), float(y)))
    return {k: np.array(sorted(v)).T for k, v in out.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dx", type=float, default=5.0, help="mm, cell size in the plane")
    ap.add_argument("--nz", type=int, default=50, help="cells over the whole thickness")
    ap.add_argument("--dt-max", type=float, default=0.1)
    ap.add_argument("--mould", type=float, default=2.0, help="factor on the opening of the mould: 1 = as printed")
    ap.add_argument("--flow", type=float, default=FLOW)
    ap.add_argument("--no-ageing", action="store_true", help="leave out the relaxation below the transition")
    ap.add_argument("--solver", choices=("warp", "jax"), default="warp", help="jax: the older solver, for comparison")
    ap.add_argument("--device", help="of the Warp solver: cpu, cuda:0")
    a = ap.parse_args()
    m = Polymer("abs_novodur_p2x", ageing=not a.no_ageing)
    nx, ny = round(LENGTH / a.dx * 1e3), round(WIDTH / 2 / a.dx * 1e3)
    g = Spacing(LENGTH / nx, WIDTH / 2 / ny, THICKNESS / a.nz, (False, False, True, False, False, False))       # half the width
    cavity, gate = np.ones((nx, ny, a.nz), bool), np.zeros((nx, ny, a.nz), bool)
    gate[0] = True
    x, z = (np.arange(nx) + 0.5) * g.dx, (np.arange(a.nz) + 0.5) / a.nz * 2 - 1
    lit = literature("pressure")
    P1 = lit["P1"]
    near = lambda v: np.abs(x - v) < 0.51 * g.dx if (np.abs(x - v) < 0.49 * g.dx).sum() == 0 else np.abs(x - v) == np.abs(x - v).min()
    probes = [cavity & near(s)[:, None, None] & (np.arange(a.nz) == a.nz - 1) for s in SENSORS.values()]
    shift = lambda t_fill, p_end: lambda t: float(np.interp(T_FILLED + t, np.r_[T_FILLED, P1[0]], np.r_[p_end, P1[1] * 1e6]))    # time counts from the measured end of filling
    give = a.mould * MOULD
    r, t_fill, info = cycle(m, cavity, gate, g, flow=a.flow / 2, T_melt=T_MELT, T_wall=np.where(np.arange(a.nz) < a.nz / 2, *WALLS)[None, None], h_wall=H_WALL, hold=shift,
                            t_eject=T_EJECT, give=give, probes=probes, dt_max=a.dt_max, solver=a.solver, device=a.device, log=lambda *s: print(*s, flush=True))
    time_s = r.history["t"] + T_FILLED
    out = {"provenance": provenance(seed=None, source="simulation, compared with published measurements"), **info, "dx_mm": a.dx, "nz": a.nz, "dt_max": a.dt_max,
           "mould_factor": a.mould, "flow_m3_s": a.flow, "time_s": time_s, "pressure_MPa": {n: r.probes[:, i] / 1e6 for i, n in enumerate(SENSORS)}, "pressure_error_MPa": {}}
    for n in (*SENSORS, "P2 authors", "P3 authors"):
        d = np.interp(lit[n][0], time_s, out["pressure_MPa"][n[:2]]) - lit[n][1]
        out["pressure_error_MPa"][n] = {"rms": float(np.sqrt((d**2).mean())), "mean": float(d.mean()), "max": float(np.abs(d).max())}
    w = free(m, r, cavity, g, T_ROOM, give)
    s = np.full((*cavity.shape, 3, 3), np.nan)
    s[cavity] = w.stress
    E, nu = elastic(m.eos, m.glass, T_ROOM)
    mid = slice(0, max(1, round(0.01 / g.dy)))
    out["stress_MPa"] = {"z": z}
    for v in (MIDDLE - 0.025, MIDDLE, MIDDLE + 0.025):
        for i, c in ((0, "xx"), (1, "yy")):
            out["stress_MPa"][f"x{1e3 * v:.0f}_{c}"] = s[near(v)][:, mid, :, i, i].mean((0, 1)) / 1e6
    n, u = w.nodes, w.displacement
    plane = np.abs(n[:, 2] - THICKNESS / 2) < 1e-9 if a.nz % 2 == 0 else np.abs(n[:, 2]) < 1e-9
    near_middle = np.abs(n[:, 0] - MIDDLE) < 0.0501
    along, across = plane & (n[:, 1] < 1e-9) & near_middle, plane & (np.abs(n[:, 0] - MIDDLE) < 0.6 * g.dx)
    curve = lambda x, uz: float(2 * np.polyfit(x, uz, 2)[0])                        # u_z = c x^2 / 2
    out["curvature_per_m"] = {"along": -curve(n[along, 0], u[along, 2]), "across": -curve(np.r_[n[across, 1], -n[across, 1]], np.r_[u[across, 2], u[across, 2]])}      # positive: hollow on the low, warmer side
    out["elastic"] = {"E_GPa": E / 1e9, "nu": nu}
    grid, low, high = layer_removal(z, out["stress_MPa"][f"x{1e3 * MIDDLE:.0f}_xx"], THICKNESS, E, nu, out["curvature_per_m"]["along"])
    keep = (np.abs(grid) < 0.9999) & (np.arange(len(grid)) % 20 == 0)
    out["milled_curvature_per_m"] = {"z": grid[keep], "low side milled": low[keep], "high side milled": high[keep]}
    wide = near_middle
    out["shrinkage_percent"] = {"length": float(-100 * np.polyfit(n[wide, 0], u[wide, 0], 1)[0]), "width": float(-100 * np.polyfit(n[wide, 1], u[wide, 1], 1)[0])}
    tag = f"dx{a.dx:g}_nz{a.nz}_dt{a.dt_max:g}_mould{a.mould:g}" + (f"_flow{a.flow:g}" if a.flow != FLOW else "") + ("_noageing" if a.no_ageing else "") + ("_jax" if a.solver == "jax" else "")
    np.savez_compressed(HERE / f"{tag}.npz", T=r.T, p=r.p, stress=s, t_freeze=r.t_freeze, p_freeze=r.p_freeze)
    write_json(HERE / f"results_{tag}.json", out)
    show = {k: v for k, v in out.items() if k not in ("provenance", "time_s", "pressure_MPa", "stress_MPa", "milled_curvature_per_m")}
    print(json.dumps(show, default=float))
    c = out["stress_MPa"][f"x{1e3 * MIDDLE:.0f}_xx"]
    print("stress min", c.min().round(2), "at", z[c.argmin()].round(3), "core", np.interp(0, z, c).round(2))


if __name__ == "__main__":
    main()

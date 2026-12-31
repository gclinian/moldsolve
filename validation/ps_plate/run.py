"""Comparison with an injection-moulding EXPERIMENT: cavity pressure and residual stress of a polystyrene plate.

Zoetelief, Douven, Ingen Housz, Polym. Eng. Sci. 36, 1886 (1996), specimen A: fan gate 35 mm long, plate 80 x 35 x 2 mm, Styron 678E, melt 473 K,
wall 328 K with 3000 W/m^2/K, 7.6e-6 m^3/s. All material data come from the same paper (data/materials/ps_678e.yaml); nothing is fitted here.
Input: the pressure P1 measured at the entrance. Compared: the pressures P3 and P4, and the in-plane stress across the thickness after ejection.

    python validation/ps_plate/run.py [--dx 5 --nz 8] [--beta 43.45] [--no-warp]

Not given in the paper and chosen here: width of the fan at its entrance (read from the perspective drawing), room temperature.
--beta 43.45: the zero-shear viscosity of the paper grows with 81 per GPa at 473 K, about twice what was measured for polystyrene by Sedlacek et al. (2004):
43.45 +- 12.1 per GPa at 162-242 C, zero shear, as cited by Reynolds, Thompson, McLeish, J. Rheol. (2018), https://eprints.whiterose.ac.uk/172392/
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from _common import ROOT, provenance, write_json  # noqa: E402
from moldsolve.fill3d import fill  # noqa: E402
from moldsolve.flow3d import Spacing  # noqa: E402
from moldsolve.materials import load_yaml, value  # noqa: E402
from moldsolve.pack3d import PackResult, pack  # noqa: E402
from moldsolve.pvt import Tait, tait_from_yaml  # noqa: E402
from moldsolve.rheology import cross_7  # noqa: E402
from moldsolve.viscoelastic import glass_from_yaml  # noqa: E402

FAN, PLATE, WIDTH, THICKNESS = 0.035, 0.080, 0.035, 0.002       # m
FLOW, T_MELT, T_WALL, H_WALL = 7.6e-6, 473.0, 328.0, 3000.0     # m^3/s, K, K, W/m^2/K; Table 1 and p. 1896
MOULD = 2.3e-13 / THICKNESS                                     # 1/Pa, opening of the mould relative to the thickness, p. 1896
T_FILLED, T_EJECT, T_ROOM = 1.19, 26.1, 296.0                   # s, s (Fig. 6), K (assumed)
SENSORS = {"P3": 0.041, "P4": 0.110}                            # m from the entrance, Fig. 3


class AsPrinted(Tait):
    """Eq B.8 to the letter: the volume follows T - Tg(p) instead of T - Tg(0). That adds a1 s/a0 = 1.2e-10 (glass) or 2.9e-10 1/Pa (melt) to the
    compressibility, and the polymer would swell when it solidifies under pressure. Only to see what the authors calculated with."""

    def _branches(self, p, T):
        out = []
        for b1, b2, b3, b4 in ((self.b1L, self.b2L, self.b3L, self.b4L), (self.b1S, self.b2S, self.b3S, self.b4S)):
            v0, B = b1 + b2 * (T - self.T_t(p)), b3 * jnp.exp(-b4 * (T - self.b5))
            tait = 1 - self.C * jnp.log1p(p / B)
            out.append((v0 * tait, v0 * self.C / (B + p) + b2 * self.b6 * tait))
        return out


def literature(name):
    rows = csv.DictReader(line for line in (ROOT / "data/literature" / name).read_text().splitlines() if not line.startswith("#"))
    out = {}
    for r in rows:
        k, x, y = r.values()
        out.setdefault(k, []).append((float(x), float(y)))
    return {k: np.array(v).T for k, v in out.items()}


def geometry(dx, nz, entrance):
    """Quarter model: half the width, half the thickness (z = 0 is the middle plane)."""
    nx, ny = round((FAN + PLATE) / dx), round(WIDTH / 2 / dx)
    g = Spacing((FAN + PLATE) / nx, WIDTH / 2 / ny, THICKNESS / 2 / nz, (False, False, True, False, True, False))
    x, y = (np.arange(nx) + 0.5) * g.dx, (np.arange(ny) + 0.5) * g.dy
    half = np.where(x < FAN, 0.5 * (entrance + (WIDTH - entrance) * x / FAN), WIDTH / 2)
    cavity = np.repeat((y[None] < np.maximum(half, g.dy)[:, None])[..., None], nz, 2)
    gate = cavity & (np.arange(nx)[:, None, None] == 0)
    return g, cavity, gate, x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dx", type=float, default=5.0, help="mm, cell size in the plane")
    ap.add_argument("--nz", type=int, default=8, help="cells over half the thickness")
    ap.add_argument("--dt-max", type=float, default=0.1)
    ap.add_argument("--eta-max", type=float, default=1e8)
    ap.add_argument("--entrance", type=float, default=6.0, help="mm, width of the fan at the entrance")
    ap.add_argument("--beta", type=float, help="1/GPa, pressure coefficient of the zero-shear viscosity at the melt temperature; default: as printed in the paper (81)")
    ap.add_argument("--mould", type=float, default=1.0, help="factor on the opening of the mould: 0 = rigid; 2 = twice the printed compliance, as if the paper's gap width h were half the thickness")
    ap.add_argument("--eos-as-printed", action="store_true", help="equation of state B.8 to the letter, see AsPrinted")
    ap.add_argument("--no-warp", action="store_true", help="skip the elastic step (needs jax-fem)")
    ap.add_argument("--warp-from", metavar="TAG", help="only the elastic step, for the files nowarp_TAG.* of --no-warp")
    a = ap.parse_args()
    doc = load_yaml(ROOT / "data/materials/ps_678e.yaml")
    eos, glass = tait_from_yaml(doc), glass_from_yaml(doc)
    if a.eos_as_printed or "_printed" in (a.warp_from or ""):
        eos = AsPrinted(*eos)
    if a.warp_from:
        out, d = json.loads((HERE / f"nowarp_{a.warp_from}.json").read_text()), dict(np.load(HERE / f"nowarp_{a.warp_from}.npz"))
        g = Spacing(*(float(h) for h in d["spacing"]), tuple(bool(s) for s in d["sym"]))
        return finish(a.warp_from, out, d, g, eos, glass)
    g, cavity, gate, x = geometry(a.dx * 1e-3, a.nz, a.entrance * 1e-3)
    give = a.mould * MOULD
    v = [value(doc, "cross_" + k) for k in ("n", "tau", "H", "T0", "c1", "c2", "s")]
    per_beta = 1e-9 * (v[5] + T_MELT - v[3]) / v[4]                  # d ln(eta0)/dp = c1 s / (c2 + T - T0)
    beta = v[6] / per_beta if a.beta is None else a.beta
    law = lambda cap: cross_7(*v[:6], beta * per_beta, eta_max=cap)
    k, cp_m, cp_s = (value(doc, n) for n in ("k", "cp_melt", "cp_glass"))
    show = lambda *n: (lambda s, d: print(s, *(f"{q} {d[q]:.4g}" for q in n), flush=True))
    t0 = time.time()
    fr = fill(cavity, gate, FLOW / 4, g, law(1e6), T_melt=T_MELT, T_wall=T_WALL, h_wall=H_WALL, k=k, rhocp=cp_m / float(eos.v(2e7, T_MELT)), stop_fraction=0.999, progress=show("fraction", "p_gate", "krylov"))
    t1 = time.time()
    lit = literature("zoetelief1996_ps_pressure.csv")
    P1, p0 = lit["P1"], float(fr.p[gate].mean())
    times, values = np.concatenate([[T_FILLED], P1[0]]), np.concatenate([[p0], P1[1] * 1e6])
    hold = lambda t: float(np.interp(T_FILLED + t, times, values))
    probes = [cavity & (np.abs(x - s) == np.abs(x - s).min())[:, None, None] & (np.arange(a.nz) == a.nz - 1) for s in SENSORS.values()]
    r = pack(cavity, gate, fr.f, fr.T, fr.p, g, law(a.eta_max), eos, hold, T_melt=T_MELT, T_wall=T_WALL, h_wall=H_WALL, k=k, cp=lambda T: jnp.where(T > eos.b5, cp_m, cp_s), glass=glass, give=give,
             probes=probes, t_end=T_EJECT - T_FILLED, dt_max=a.dt_max, progress=show("t", "p_gate", "p_max", "solid", "krylov", "residual", "eos_mismatch", "T_max"))
    t2, h = time.time(), r.history
    out = {"provenance": provenance(seed=None, source="simulation, compared with published measurements"), "platform": jax.devices()[0].device_kind, "status": [fr.status, r.status], "grid": list(cavity.shape), "cells": int(cavity.sum()),
           "dx_mm": a.dx, "nz": a.nz, "dt_max": a.dt_max, "eta_max": a.eta_max, "entrance_mm": a.entrance, "beta_per_GPa": beta, "mould_factor": a.mould, "eos_as_printed": a.eos_as_printed, "give": give, "wall_s": {"fill": t1 - t0, "pack": t2 - t1},
           "fill_time_s": float(fr.history["t"][-1]), "fill_pressure_end_MPa": p0 / 1e6, "gate_solid_after_s": float(T_FILLED + np.nanmax(r.t_freeze[gate])), "all_solid_after_s": float(T_FILLED + np.nanmax(np.where(cavity, r.t_freeze, 0))),
           "fill_worst_residual": float(fr.history["residual"].max()), "fill_steps": len(fr.history["t"]), "worst_residual": float(h["residual"].max()), "unconverged_steps": int((h["residual"] > 1e-4).sum()), "steps": len(h["t"]), "worst_eos_mismatch": float(h["eos_mismatch"].max()),
           "time_s": T_FILLED + h["t"], "pressure_MPa": {n: r.probes[:, i] / 1e6 for i, n in enumerate(SENSORS)}, "pressure_error_MPa": {}, "history": h}
    for n in (*SENSORS, "P3 authors", "P4 authors"):                                # measured, and the calculation of the authors
        d = np.interp(lit[n][0], out["time_s"], out["pressure_MPa"][n[:2]]) - lit[n][1]
        out["pressure_error_MPa"][n] = {"rms": float(np.sqrt((d**2).mean())), "max": float(np.abs(d).max()), "mean": float(d.mean()), "rms_first_5s": float(np.sqrt((d[lit[n][0] <= 5] ** 2).mean()))}
    tag = f"dx{a.dx:g}_nz{a.nz}_dt{a.dt_max:g}" + ("" if a.beta is None else f"_beta{a.beta:g}") + (f"_mould{a.mould:g}" if a.mould != 1 else "") + (f"_max{a.eta_max:.0e}" if a.eta_max != 1e8 else "") + (f"_w{a.entrance:g}" if a.entrance != 6 else "") + ("_printed" if a.eos_as_printed else "")
    fields = dict(cavity=cavity, x=x, spacing=g[:3], sym=g.sym, T=r.T, p=r.p, mass=r.mass, void=r.void, stress_in_mould=r.stress, slack=r.slack, p_freeze=r.p_freeze, t_freeze=r.t_freeze)
    if a.no_warp or r.status != "ok":
        save("nowarp_" + tag, out, fields)
    else:
        finish(tag, out, fields, g, eos, glass)


def finish(tag, out, d, g, eos, glass):
    from moldsolve.elastic_backend import release
    t0, cavity = time.time(), d["cavity"]
    w = release(cavity, g, PackResult(d["T"], d["p"], d["mass"], d["p_freeze"], d["t_freeze"], void=d["void"], stress=d["stress_in_mould"], slack=d["slack"] if "slack" in d else None), eos, glass, T_ROOM, give=out["give"])
    s = np.full((*cavity.shape, 3, 3), np.nan)
    s[cavity] = w.stress
    x, z = d["x"], (np.arange(cavity.shape[2]) + 0.5) / cavity.shape[2]
    near = lambda v: int(np.abs(x - v).argmin())
    mid = slice(0, max(1, round(0.005 / g.dy)))                                     # the middle 10 mm of the width
    out["wall_s"]["warp"] = time.time() - t0
    out["stress_MPa"] = {"z": z, **{f"{n}_{c}": np.nanmean(s[near(v), mid, :, i, i], 0) / 1e6 for n, v in (("x41", 0.041), ("x57", 0.0575), ("x75", 0.075), ("x110", 0.110)) for i, c in ((0, "xx"), (1, "yy"))}}
    m = literature("zoetelief1996_ps_stress.csv")["measured"][:, ::-1]
    e = np.interp(m[0], z, out["stress_MPa"]["x57_xx"]) - m[1]
    out["stress_error_MPa"] = {"rms": float(np.sqrt((e**2).mean())), "rms_inside_0.95": float(np.sqrt((e[m[0] < 0.95] ** 2).mean()))}
    plate = (w.nodes[:, 2] < 1e-9) & (w.nodes[:, 0] > 0.04)
    fit = lambda ax: float(-100 * np.polyfit(w.nodes[plate, ax], w.displacement[plate, ax], 1)[0])
    out["shrinkage_percent"] = {"length": fit(0), "width": fit(1)}
    save(tag, out, d | dict(stress=s))


def save(tag, out, fields):
    np.savez_compressed(HERE / f"{tag}.npz", **fields)
    write_json(HERE / f"{tag if tag.startswith('nowarp_') else 'results_' + tag}.json", out)
    print({q: v for q, v in out.items() if q not in ("provenance", "history", "time_s", "pressure_MPa", "stress_MPa")})
    for n, p in out["pressure_MPa"].items():
        print(n, *(f"{t}s:{np.interp(t, out['time_s'], p):.1f}" for t in (2, 3, 5, 7, 9, 12, 16, 20, 26)))
    if "stress_MPa" in out:
        print("stress", {k: np.round(v, 2).tolist() for k, v in out["stress_MPa"].items() if k in ("z", "x57_xx", "x110_xx")})


if __name__ == "__main__":
    main()

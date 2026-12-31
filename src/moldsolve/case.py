"""One injection-moulding run from a YAML file: STL geometry, mould temperature, filling, packing, ejection and warpage; results as JSON and VTK.

    python -m moldsolve case.yaml [--cell 0.5] [--output DIR] [--no-warp | --warp-only]

See examples/ for a commented file. Lengths in the file are millimetres, temperatures degrees Celsius, pressures MPa.
"""
from __future__ import annotations

import json
import time
from functools import partial
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import yaml

from . import shape, vtk
from .fill3d import fill
from .flow3d import Spacing
from .materials import load_yaml, table_value, value
from .mold3d import Channel, build, pipe_film, run_cycles
from .pack3d import PackResult, pack
from .pvt import frozen_strain, tait_from_yaml
from .rheology import viscosity_from_yaml
from .viscoelastic import glass_from_yaml

REQUIRED = object()
KEYS = {        # name: default
    "name": None, "stl": REQUIRED, "stl_unit_mm": 1.0, "cell_mm": REQUIRED, "symmetry_mm": {}, "gate": REQUIRED, "cut_off": None, "material": REQUIRED,
    "melt_C": REQUIRED, "wall_C": None, "cooling": None, "h_wall": REQUIRED, "room_C": 23.0, "flow_cm3_s": None, "fill_time_s": None, "pack_MPa": REQUIRED, "eject_s": REQUIRED,
    "mould_compliance_um_per_MPa": 0.0, "numerics": {}, "output": "results",
}
COOLING = {"block_mm": REQUIRED, "steel": REQUIRED, "coolant": None, "channels": REQUIRED, "open_s": REQUIRED, "h_air": 10.0, "air_C": 23.0, "largest_cell_mm": 2.0}
CHANNEL = {"along": REQUIRED, "at_mm": REQUIRED, "diameter_mm": REQUIRED, "coolant_C": REQUIRED, "flow_l_min": None, "h_film": None}
NUMERICS = {"dt_max": 0.1, "eta_max": 1e8, "eta_solid": 1e9, "ramp_s": 0.05}


def _fill_in(given, defaults, where):
    unknown = set(given) - set(defaults)
    if unknown:
        raise ValueError(f"{where}: unknown entries {sorted(unknown)}; known are {sorted(defaults)}")
    missing = [k for k, d in defaults.items() if d is REQUIRED and k not in given]
    if missing:
        raise ValueError(f"{where}: missing {missing}")
    return {k: given.get(k, d) for k, d in defaults.items()}


def load_case(path, output=None) -> dict:
    """Read and check a case. output: directory for the results instead of the one in the file."""
    path = Path(path)
    c = _fill_in(yaml.safe_load(path.read_text()), KEYS, str(path))
    c["numerics"] = _fill_in(c["numerics"], NUMERICS, f"{path}: numerics")
    if (c["flow_cm3_s"] is None) == (c["fill_time_s"] is None):
        raise ValueError(f"{path}: give either flow_cm3_s or fill_time_s")
    if (c["wall_C"] is None) == (c["cooling"] is None):
        raise ValueError(f"{path}: give either wall_C (mould wall at a fixed temperature) or cooling (mould with channels)")
    if c["cooling"]:
        q = c["cooling"] = _fill_in(c["cooling"], COOLING, f"{path}: cooling")
        q["channels"] = [_fill_in(x, CHANNEL, f"{path}: cooling: channel {i + 1}") for i, x in enumerate(q["channels"])]
        for i, x in enumerate(q["channels"]):
            if (x["flow_l_min"] is None) == (x["h_film"] is None) or (x["flow_l_min"] and not q["coolant"]):
                raise ValueError(f"{path}: cooling: channel {i + 1}: give either flow_l_min (and the coolant's material file) or h_film")
        for k in ("steel", "coolant"):
            q[k] = q[k] and path.parent / q[k]
    t = [row[0] for row in c["pack_MPa"]]
    if t != sorted(t) or t[0] != 0:
        raise ValueError(f"{path}: pack_MPa needs rows [seconds after filling, MPa] in order of time, starting at 0")
    c["name"] = c["name"] or path.stem
    for k in ("stl", "material", "output"):
        c[k] = path.parent / c[k]
    if output is not None:
        c["output"] = Path(output)
    return c


def _region(v: shape.Voxels, r: dict, what: str):
    if set(r) == {"box"}:
        m = v.select(box=np.array(r["box"], float) * 1e-3)
    elif set(r) == {"centre", "radius"}:
        m = v.select(sphere=(np.array(r["centre"], float) * 1e-3, float(r["radius"]) * 1e-3))
    else:
        raise ValueError(f"{what}: give either `box: [[x, y, z], [x, y, z]]` or `centre` and `radius`, in mm")
    m = m & v.part
    if not m.any():
        raise ValueError(f"{what}: no cell of the part lies there")
    return m


def mesh(c: dict):
    """Voxels of a case, its gate cells, the cells that remain after the gate is cut off, and remarks on the resolution."""
    from scipy import ndimage
    v = shape.voxelise(shape.read_stl(c["stl"], c["stl_unit_mm"] * 1e-3), np.array(c["cell_mm"], float) * 1e-3, {"xyz".index(k): float(x) * 1e-3 for k, x in c["symmetry_mm"].items()})
    remarks, (label, n) = [], ndimage.label(v.part)
    gate = _region(v, c["gate"], "gate")
    if n > 1:                                                       # cells that touch only along an edge do not exchange melt
        size, home = np.bincount(label.ravel())[1:], np.unique(label[gate])
        lost = 1 - size[home - 1].sum() / size.sum()
        if len(home) > 1 or lost > 0.01:
            raise ValueError(f"on this grid the part falls into {n} separate pieces ({lost:.1%} of it cannot be reached from the gate): use smaller cells")
        v, remarks = v._replace(part=label == home[0]), [f"{lost:.2%} of the volume was cut off by the grid and left out"]
    part = v.part & ~_region(v, c["cut_off"], "cut_off") if c["cut_off"] else v.part
    across = shape.cells_across(v.part, v.g)
    thin, at_gate = int(np.percentile(across[v.part], 5)), int(across[gate].min())
    if thin < 8:
        remarks.append(f"only {thin} cells across the thinnest 5 % of the part: expect pressure errors of about {194 / thin**2:.0f} % there (3 % with 8 cells)")
    if at_gate < 16:
        remarks.append(f"only {at_gate} cells across the gate: it will freeze too early, so packing and shrinkage are uncertain; 16 resolve it")
    if abs(v.fit - 1) > 0.02:
        remarks.append(f"the voxels have {v.fit - 1:+.1%} more volume than the STL surface")
    return v, gate, part, remarks


def _walls(part, g):
    """Cells of the part with at least one face on the mould."""
    inner = np.ones(part.shape, bool)
    for ax in range(3):
        p = np.moveaxis(part, ax, 0)
        ends = [p[[e]] if g.sym[2 * ax + i] else np.zeros_like(p[[e]]) for i, e in enumerate((0, -1))]
        p = np.concatenate([ends[0], p, ends[1]])
        inner &= np.moveaxis(p[:-2] & p[2:], 0, ax)
    return part & ~inner


def mould(c: dict, v: shape.Voxels, doc, eos, log=print):
    """Periodic temperature of the mould of a case: the mould, its cycle, a summary and remarks."""
    q, C0, remarks = c["cooling"], 273.15, []
    steel, water = load_yaml(q["steel"]), load_yaml(q["coolant"]) if q["coolant"] else None
    channels, lines = [], []
    for x in q["channels"]:
        T, d = x["coolant_C"] + C0, x["diameter_mm"] * 1e-3
        h = x["h_film"] or pipe_film(x["flow_l_min"] / 6e4, d, k=table_value(water, "k", T), nu=table_value(water, "viscosity", T) / table_value(water, "density", T), Pr=table_value(water, "Pr", T))
        for at in np.atleast_2d(np.array(x["at_mm"], float)) * 1e-3:
            channels.append(Channel("xyz".index(x["along"]), tuple(float(a) for a in at), d, float(h), T))
        if q["largest_cell_mm"] > x["diameter_mm"] / 4:
            remarks.append(f"the mould cells may be as large as {q['largest_cell_mm']:g} mm, more than a quarter of the channel diameter of {x['diameter_mm']:g} mm: the wall temperature is less certain")
    T_cool, T_melt = float(np.mean([x.T for x in channels])), c["melt_C"] + C0
    if not max(x.T for x in channels) < eos.b5 < T_melt:
        raise ValueError(f"the melt must be above and the coolant below the solidification temperature, {eos.b5 - C0:.0f} C")
    m = build(v.part, v.g, v.origin, np.array(q["block_mm"], float).T.ravel() * 1e-3, channels, k=table_value(steel, "k", T_cool), rhocp=table_value(steel, "density", T_cool) * table_value(steel, "cp", T_cool),
              h_air=q["h_air"], T_air=q["air_C"] + C0, largest=q["largest_cell_mm"] * 1e-3)
    # The mould sees a part with constant heat capacity, chosen so that the heat from melt to coolant temperature is right.
    cp_melt, cp_glass = _heat_capacities(doc)
    cp = (cp_melt * (T_melt - eos.b5) + cp_glass * (eos.b5 - T_cool)) / (T_melt - T_cool)
    rho = 1 / float(eos.v(1e6 * max(row[1] for row in c["pack_MPa"]), eos.b5))
    y = run_cycles(m, T_part=T_melt, k_part=value(doc, "k"), rhocp_part=rho * cp, h_contact=c["h_wall"], t_closed=c["eject_s"], t_open=q["open_s"], progress=lambda i, d: log(f"  cycle {i + 1}: change {d:.3g} K"))
    share, seen = 2 ** sum(v.g.sym), y.wall[:, _walls(v.part, v.g)] - C0
    if abs(y.heat_out / y.heat_in - 1) > 0.03:
        remarks.append(f"the mould gives off {y.heat_out / y.heat_in:.3f} times the heat it takes up per cycle: not quite periodic")
    peak = int(seen.mean(1).argmax())
    at = lambda i: {"min": float(seen[i].min()), "mean": float(seen[i].mean()), "max": float(seen[i].max())}
    info = {"grid": list(m.kind.shape), "film_W_m2K": sorted({x.h for x in channels}), "cycles": len(y.drift), "drift_K": y.drift[-1], "heat_per_cycle_J": share * y.heat_in, "heat_out_J": share * y.heat_out,
            "surface_peak_C": at(peak), "surface_at_ejection_C": at(-1), "steel_at_start_C": [float(np.nanmin(y.T_start) - C0), float(np.nanmax(y.T_start) - C0)]}
    log(f"  {info['heat_per_cycle_J']:.4g} J per cycle; surface: mean {info['surface_peak_C']['mean']:.1f} C and hottest spot {info['surface_peak_C']['max']:.1f} C at its peak, "
        f"{info['surface_at_ejection_C']['mean']:.1f} C and {info['surface_at_ejection_C']['max']:.1f} C at ejection")
    return m, y, info, remarks


def _heat_capacities(doc):
    return tuple(value(doc, n if n in doc["params"] else "cp") for n in ("cp_melt", "cp_glass"))


def run(path, *, cell=None, warp=True, output=None, log=partial(print, flush=True)) -> dict:
    c = load_case(path, output)
    if cell is not None:
        c["cell_mm"] = cell
    v, gate, part, remarks = mesh(c)
    cavity, g, num, C0 = v.part, v.g, c["numerics"], 273.15
    share = 2 ** sum(g.sym)                                         # the model is one part in `share`
    log(f"{c['name']}: {cavity.sum()} cells in a grid of {' x '.join(map(str, cavity.shape))}, {g.dx * 1e3:.3g} x {g.dy * 1e3:.3g} x {g.dz * 1e3:.3g} mm, volume {share * cavity.sum() * g.vol * 1e6:.4g} cm3")
    for r in remarks:
        log("  note:", r)
    doc = load_yaml(c["material"])
    eos, glass = tait_from_yaml(doc), glass_from_yaml(doc) if "glass" in doc else None
    if glass is None:
        remarks.append("the material file has no relaxation data: solidified plastic is a very viscous fluid in the mould, and the stress it freezes in is left out")
        log("  note:", remarks[-1])
    k = value(doc, "k")
    cp_melt, cp_glass = _heat_capacities(doc)
    T_melt, T_room = c["melt_C"] + C0, c["room_C"] + C0
    t0, tool = time.time(), None
    c["output"].mkdir(parents=True, exist_ok=True)
    base = c["output"] / c["name"]
    if c["cooling"]:
        log("mould temperature over repeated cycles")
        m, cycle, tool, more = mould(c, v, doc, eos, log)
        for r in more:
            log("  note:", r)
        remarks += more
        wall, coolant = cycle.wall_at, np.array([np.nan, np.nan] + [x.T for x in m.channels])
        fields = {"start_C": cycle.T_start, "mean_C": cycle.T_mean}
        vtk.write_vtr(f"{base}_tool.vtr", [1e3 * e for e in m.edges], {n: np.where(np.isnan(a), coolant[m.kind], a) - C0 for n, a in fields.items()} | {"kind": m.kind})
    else:
        T_wall = c["wall_C"] + C0
        wall = lambda t: T_wall
        if not T_melt > eos.b5 > T_wall:
            raise ValueError(f"the melt must be above and the wall below the solidification temperature, {eos.b5 - C0:.0f} C")
    law = lambda cap: viscosity_from_yaml(doc, eta_max=cap)
    flow = c["flow_cm3_s"] * 1e-6 / share if c["flow_cm3_s"] else float(cavity.sum() * g.vol / c["fill_time_s"])
    show = lambda *n: (lambda s, d: log(f"  {s:5d}  " + "  ".join(f"{q} {d[q]:.4g}" for q in n)))
    t_mould = time.time()
    log("filling")
    fr = fill(cavity, gate, flow, g, law(1e6), T_melt=T_melt, T_wall=wall, h_wall=c["h_wall"], k=k, rhocp=cp_melt / float(eos.v(2e7, T_melt)), stop_fraction=0.999, progress=show("fraction", "p_gate", "krylov", "residual"))
    if fr.status != "ok":
        raise RuntimeError(f"filling ended with status {fr.status!r}")
    t1, t_fill, p0 = time.time(), float(fr.history["t"][-1]), float(fr.p[gate].mean())
    ts, ps = np.array(c["pack_MPa"], float).T
    hold = lambda t: float(p0 + (np.interp(t, ts, ps) * 1e6 - p0) * min(1.0, t / num["ramp_s"]))
    log("packing and cooling")
    # The mould opens in z by a length per pascal; relative to the wall thickness, which is taken as the thickness at the thin places.
    give = c["mould_compliance_um_per_MPa"] * 1e-12 / (np.percentile(shape.cells_across(cavity, g)[cavity], 5) * g.dz)
    pr = pack(cavity, gate, fr.f, fr.T, fr.p, g, law(num["eta_max"]), eos, hold, T_melt=T_melt, T_wall=lambda t: wall(t_fill + t), h_wall=c["h_wall"], k=k, cp=lambda T: jnp.where(T > eos.b5, cp_melt, cp_glass),
              glass=glass, give=float(give), eta_solid=num["eta_solid"], t_end=c["eject_s"] - t_fill, dt_max=num["dt_max"], progress=show("t", "p_gate", "p_max", "solid", "krylov", "residual"))
    t2, h, hf = time.time(), pr.history, fr.history
    if pr.status != "ok":
        raise RuntimeError(f"packing ended with status {pr.status!r}")
    soft = float((part & ~np.isfinite(pr.p_freeze)).sum() / part.sum())
    if soft:
        remarks.append(f"{soft:.1%} of the part is still melt at ejection: the warpage below assumes that it has solidified without pressure")
    bad = int((hf["residual"] > 1e-4).sum()), int((h["residual"] > 1e-4).sum())
    if max(bad):
        remarks.append(f"{bad[0]} filling and {bad[1]} packing steps did not reach the tolerance; worst residual {max(hf['residual'].max(), h['residual'].max()):.1e}")
    out = {"name": c["name"], "device": jax.devices()[0].device_kind, "grid": list(cavity.shape), "cell_mm": [1e3 * float(a) for a in g[:3]], "cells": int(cavity.sum()), "modelled_fraction": 1 / share, "voxel_volume_ratio": None if np.isnan(v.fit) else v.fit,
           "fill_time_s": t_fill, "pressure_at_95pct_filled_MPa": float(np.interp(0.95, hf["fraction"], hf["p_gate"]) / 1e6), "coldest_during_filling_C": float(hf["T_min"].min() - C0), "hottest_C": float(max(hf["T_max"].max(), h["T_max"].max()) - C0),
           "gate_frozen_s": float(t_fill + np.nanmax(np.where(gate, pr.t_freeze, np.nan))) if np.isfinite(pr.t_freeze[gate]).all() else None, "solid_at_ejection": 1 - soft,
           "part_mass_g": 1e3 * share * float(pr.mass[part].sum()), "history": {"fill": {q: hf[q] for q in ("t", "fraction", "p_gate")}, "pack": {q: h[q] for q in ("t", "p_gate", "p_max", "mass", "solid")}}}
    cells = {"fill_time_s": fr.fill_time, "solid_after_s": t_fill + pr.t_freeze, "pressure_at_solidification_MPa": pr.p_freeze / 1e6, "temperature_at_ejection_C": pr.T - C0,
             "volumetric_shrinkage_percent": 100 * (1 - np.where(cavity, pr.mass, 1) * float(eos.v(0.0, T_room)) / g.vol)}
    from .elastic_backend import voxel_mesh
    nodes, hexes, ijk = voxel_mesh(cavity, g)
    vtk.write_vtu(f"{base}_mould.vtu", 1e3 * (nodes + v.origin), hexes, cell_data={n: a[tuple(ijk.T)] for n, a in cells.items()})
    if tool:
        out["mould"] = tool
    out |= {"wall_time_s": {"mould": t_mould - t0, "fill": t1 - t_mould, "pack": t2 - t1}, "remarks": remarks}
    state = dict(part=part, origin=v.origin, spacing=g[:3], sym=g.sym, T=pr.T, p=pr.p, mass=pr.mass, p_freeze=pr.p_freeze, give=float(give)) | ({} if glass is None else dict(void=pr.void, stress=pr.stress, slack=pr.slack))
    if warp:
        _eject(c, doc, state, out, log)
    else:
        np.savez_compressed(f"{base}_state.npz", **state)
    return _report(c, out, log)


def finish(path, *, output=None, log=partial(print, flush=True)) -> dict:
    """The elastic step for a run that was made with warp=False, e.g. on a GPU server without jax-fem."""
    c = load_case(path, output)
    base = c["output"] / c["name"]
    out = json.loads(Path(f"{base}.json").read_text())
    with np.load(f"{base}_state.npz") as f:
        _eject(c, load_yaml(c["material"]), dict(f), out, log)
    return _report(c, out, log)


def _eject(c, doc, state, out, log):
    """Free shrinkage and warpage after ejection; adds its numbers to `out` and writes the part."""
    from .elastic_backend import form_error, release, warp as elastic
    log("ejection and warpage")
    t0, g, part, T_room, eos = time.time(), Spacing(*(float(h) for h in state["spacing"]), tuple(bool(b) for b in state["sym"])), state["part"], c["room_C"] + 273.15, tait_from_yaml(doc)
    if "stress" in state:
        w = release(part, g, PackResult(state["T"], state["p"], state["mass"], state["p_freeze"], None, void=state["void"], stress=state["stress"], slack=state.get("slack")), eos, glass_from_yaml(doc), T_room, give=float(state["give"]))
    else:
        w = elastic(part, g, np.where(part, np.asarray(frozen_strain(eos, np.nan_to_num(state["p_freeze"]), T_room)), 0.0), E=value(doc, "E_glass"), nu=value(doc, "nu_glass"))
    s, left, weight = form_error(w, g)
    size = np.linalg.norm(left, axis=1)
    dev = w.stress - np.trace(w.stress, axis1=1, axis2=2)[:, None, None] / 3 * np.eye(3)
    mises = np.sqrt(1.5 * (dev**2).sum((1, 2)))
    out |= {"mean_linear_shrinkage_percent": -100 * float(s), "warpage_max_um": float(1e6 * size.max()), "warpage_rms_um": float(1e6 * np.sqrt((weight * size**2).sum() / weight.sum())), "residual_stress_mises_max_MPa": float(mises.max() / 1e6)}
    vtk.write_vtu(f"{c['output'] / c['name']}_part.vtu", 1e3 * (w.nodes + state["origin"]), w.cells, point_data={"displacement_mm": 1e3 * w.displacement, "warpage_mm": 1e3 * left},
                  cell_data={"stress_MPa": w.stress / 1e6, "von_mises_MPa": mises / 1e6})
    out["wall_time_s"]["warp"] = time.time() - t0


def _report(c, out, log):
    base = c["output"] / c["name"]
    Path(f"{base}.json").write_text(json.dumps(out, indent=1, default=lambda o: np.round(np.asarray(o, float), 9).tolist()))
    for n, x in out.items():
        if n not in ("history", "remarks", "name", "mould"):
            log(f"  {n}: {x if not isinstance(x, float) else format(x, '.5g')}")
    for r in out["remarks"]:
        log("  note:", r)
    log("  written:", ", ".join(f"{base}{e}" for e in [".json", "_mould.vtu"] + ["_part.vtu" if "warp" in out["wall_time_s"] else "_state.npz"] + ["_tool.vtr"] * ("mould" in out)))
    return out

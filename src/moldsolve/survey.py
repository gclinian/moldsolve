"""Before a run: what an STL file contains, a draft of its case file, and whether a case is ready. Everything a person would look up in a viewer, as numbers."""
from __future__ import annotations

from pathlib import Path
from typing import NamedTuple

import numpy as np
import yaml
from scipy import ndimage

from . import case, crystal, findings, results, runner, shape
from .cad import SUFFIXES
from .materials import load_yaml, overview, thermal
from .mould import merge
from .pvt import tait_from_yaml
from .viscoelastic import sets_at, solid_from_yaml

AXES = "xyz"
TRAY = np.array([4740, 37920, 133414, 303360, 595200])              # cells; and s for filling and warpage, s for packing on 8 cores of a Ryzen 7 8700G and on an RTX 4090: docs/performance.md
TIMES = {"cpu_8_cores": ([1.0, 4.9, 25, 74], [3.4, 12, 40, 93]), "rtx_4090": ([1.3, 2.4, 5.9, 9.3, 18.5], [3.7, 4.7, 7.9, 13, 23])}
# Cells of the mould after far ones were put together, and s for its steady cycle: the tray and the fan rotor in docs/performance.md.
MOULD = {"cpu_8_cores": ([60155, 190383, 437164, 807590], [1.0, 4.7, 12, 26]), "rtx_4090": ([60155, 190383, 437164, 807590, 1969807], [2.4, 3.6, 4.8, 9.7, 24])}
STEPS = 202         # of packing and cooling in those runs


def seconds(cells: int, steps: float = STEPS, mould: int = 0) -> dict:
    """Computing time of the whole cycle, from the runs of the examples. steps: of packing and cooling. mould: cells of the mould, if its temperature is calculated."""
    def at(x, n, t):
        x, n, t = np.log(max(x, 1)), np.log(n), np.log(t)
        return np.exp(np.interp(x, n, t) + max(0.0, x - n[-1]) * (t[-1] - t[-2]) / (n[-1] - n[-2]))
    return {name: float(f"{at(cells, TRAY[:len(rest)], rest) + at(cells, TRAY[:len(pack)], pack) * steps / STEPS + (at(mould, *MOULD[name]) if mould else 0):.2g}") for name, (rest, pack) in TIMES.items()}


def packing_steps(solid: float, end: float, dt_max: float = 0.1) -> float:
    """Number of time steps until `end`, if everything is solid after `solid` (s after filling): they grow to dt_max, and to three times that in solid plastic."""
    solid = min(max(solid, 0.0), end)
    return 35 + solid / dt_max + (end - solid) / (3 * dt_max)


def _solid_after(s, a, k, h, T_melt, T_wall, T_solid) -> float | None:
    """s until the middle of a plate of thickness s (m) has cooled to T_solid, with the resistance 1/h between plastic and mould. None: never."""
    if T_wall >= T_solid or T_melt <= T_solid:
        return None if T_wall >= T_solid else 0.0
    slow = 1 + 2 * k / (h * s)                                      # the temperature goes on falling as if the walls were this much further apart
    return float(f"{(s * slow) ** 2 / (np.pi**2 * a) * np.log(4 / np.pi * (T_melt - T_wall) / (T_solid - T_wall)):.3g}")


def _rod_solid_after(d, a, k, h, T_melt, T_wall, T_solid) -> float | None:
    """The same for the middle of a round bar of diameter d."""
    if T_wall >= T_solid or T_melt <= T_solid:
        return None if T_wall >= T_solid else 0.0
    return float(f"{(d / 2 + k / h) ** 2 / (5.783 * a) * np.log(1.602 * (T_melt - T_wall) / (T_solid - T_wall)):.3g}")


def _about_runners(c, v, doc, eos, flow, solid, rod) -> tuple[dict, list[float | None], list[str]]:
    """What can be said of the runners before a run: volumes, the pressure that they need at melt temperature, how it is split, and when they are solid. Also returns for every gate when the
    thinnest place on the way to it is solid, and remarks. solid, rod: time for a wall and for a bar."""
    from .core import law
    from .core.device import Device
    channels, share, q = case.network(c, v), 2 ** sum(v.g.sym), c["runners"]
    k, cp = thermal(doc, eos.b5)
    T_wall = case._runner_wall(c, channels)[0]
    net = runner.Network(channels, runner.plastic(law.from_yaml(Device("cpu", 1), doc), eos, k, cp, crystal.from_yaml(doc)), T_melt=c["melt_C"] + 273.15, T_wall=T_wall, film=1e3, rho=1 / float(eos.v(2e7, c["melt_C"] + 273.15)), per=share * q["cavities"])
    net.f[:] = 1.0
    net.open = set(net.end_of)
    net.solve(Q=1e-6 * (float(np.array(flow, float)[:, 1].max()) if np.ndim(flow) else flow))
    takes = np.array([net.q[net.end_of[g]] for g in range(len(c["gates"]))])
    time = lambda x: None if x.heated is not None else {"thick": None, "thin": None} | {n: (rod if s.m else solid)(2 * s.half) for n, s in (("thick", max(x.section, key=lambda s: s.half)), ("thin", min(x.section, key=lambda s: s.half)))}
    times, rows = [time(x) for x in channels], []
    for n in range(len(q["channels"])):
        mine = [i for i, x in enumerate(channels) if x.given == n]
        pieces = np.flatnonzero(np.isin(net.of, mine))
        above = net.up[pieces[0]]
        late = [times[i] and times[i]["thick"] for i in mine]
        rows.append({"channel": n, "pressure_drop_without_cold_layer_MPa": float(f"{((net.P if above < 0 else net.p[above]) - net.p[pieces].min()) / 1e6:.3g}"), "solid_after_about_s": None if None in late else max(late)})
    cold, hot = (float(net.V[a].sum()) for a in (~net.hot, net.hot))
    seals, said = [], []
    for g in range(len(c["gates"])):
        way = [times[i]["thin"] for i in dict.fromkeys(net.of[net.way(g)]) if times[i] and times[i]["thin"] is not None]
        seals.append(min(way) if way else None)
    out = {"volume_cm3": float(f"{1e6 * cold:.4g}"), **({"hot_volume_cm3": float(f"{1e6 * hot:.4g}")} if hot else {}), "cavities": int(q["cavities"]), "pressure_without_cold_layer_MPa": float(f"{net.P / 1e6:.3g}"), "channels": rows}
    if len(takes) > 1:
        out["first_split_between_gates"] = [float(f"{x:.3g}") for x in takes / takes.sum()]
    slow = max((x for x in rows if x["solid_after_about_s"]), key=lambda x: x["solid_after_about_s"], default=None)
    if slow and slow["solid_after_about_s"] > c["eject_s"]:
        said.append(f"runners.channels[{slow['channel']}] needs about {slow['solid_after_about_s']:g} s until its middle is solid, and the mould opens after {c['eject_s']:g} s")
    return out, seals, said


def _exact(t, wall, axis, part, g, origin, each=12):
    """The thicknesses that the grid found in whole cells, measured on the surface: along a line across the wall through some cells of every thickness."""
    wall, rng = wall.copy(), np.random.default_rng(0)
    for ax in range(3):
        u, v = (i for i in range(3) if i != ax)
        lo, hi = t[:, :, [u, v]].min(1), t[:, :, [u, v]].max(1)
        here = (axis == ax) & np.isfinite(wall)
        n = np.where(here, np.round(wall / g[ax]), 0).astype(int)
        for k in np.unique(n[here]):
            ijk = np.argwhere(here & (n == k))
            found = []
            for c in ijk[rng.permutation(len(ijk))[:each]]:
                p = origin + (c + 0.5 + [1e-3, 2e-3, 0]) * np.array(g[:3])                   # not through the edges of triangles
                near = t[((lo <= p[[u, v]]) & (hi >= p[[u, v]])).all(1)]
                if x := _chord(near[:, :, [u, v, ax]], p[[u, v, ax]]):
                    found.append(x)
            if found and np.ptp(found) < g[ax] and abs(np.median(found) - k * g[ax]) < 1.5 * g[ax]:
                wall[here & (n == k)] = np.median(found)
    return wall


def _chord(t, p) -> float | None:
    """Length inside the surface of the line along the third axis through p."""
    a, b, c = t[:, 0] - p, t[:, 1] - p, t[:, 2] - p
    cross = lambda q, r: q[:, 0] * r[:, 1] - q[:, 1] * r[:, 0]
    w = np.stack([cross(b, c), cross(c, a), cross(a, b)], 1)
    hit = (w > 0).all(1) | (w < 0).all(1)
    w, z = w[hit], np.stack([a[hit, 2], b[hit, 2], c[hit, 2]], 1)
    area = w.sum(1)
    z = (w * z).sum(1) / area
    order = np.argsort(z)
    z, inside = z[order], np.cumsum(np.where(area[order] < 0, 1, -1))                 # a face that looks down: the line enters
    i = np.searchsorted(z, 0.0)
    if not 0 < i < len(z) or inside[i - 1] < 1 or inside[-1] != 0:
        return None
    first = i - 1
    while first > 0 and inside[first - 1] > 0:
        first -= 1
    last = i
    while inside[last] > 0:
        last += 1
    return float(z[last] - z[first])


def _shells(t, most=30) -> list[dict]:
    """The closed surfaces of which an STL file is made, largest first: often one for every rib and boss."""
    of, out = shape.shells(t), []
    count = int(of.max()) + 1
    if count < 2:
        return []
    low, high, vol = np.full((count, 3), np.inf), np.full((count, 3), -np.inf), np.bincount(of, np.einsum("ij,ij->i", t[:, 0], np.cross(t[:, 1], t[:, 2])) / 6, count)
    np.minimum.at(low, of, t.min(1)), np.maximum.at(high, of, t.max(1))
    for j in np.argsort(-np.abs(vol))[:most]:
        out.append({"low_corner_mm": findings.mm(low[j]), "high_corner_mm": findings.mm(high[j]), "volume_cm3": float(f"{1e6 * vol[j]:.4g}")})
    return out


def _triangles(stl, unit_mm):
    files = [stl] if isinstance(stl, (str, Path)) else stl
    return np.concatenate([shape.read_surface(f, unit_mm * 1e-3) for f in files])


def _open_edges(t) -> int:
    """Edges that have a triangle on one side only."""
    step = 1e-6 * np.ptp(t, (0, 1)).max()
    _, i = np.unique(np.round(t.reshape(-1, 3) / step).astype(np.int64), axis=0, return_inverse=True)
    i = i.reshape(-1, 3)
    a, b = i.ravel(), np.roll(i, -1, 1).ravel()
    n = int(i.max()) + 1
    key, sign = np.unique(np.minimum(a, b) * n + np.maximum(a, b), return_inverse=True)
    return int((np.bincount(sign.ravel(), np.where(a < b, 1, -1) * (a != b), len(key)) != 0).sum())


def inspect(stl, unit_mm: float = 1.0) -> dict:
    """Size, volume, walls, planes of symmetry, outer faces and useful cell sizes of a part. Lengths in mm."""
    t = _triangles(stl, unit_mm)
    lo, hi = t.min((0, 1)), t.max((0, 1))
    size = hi - lo
    if not (size > 0).all():
        raise ValueError(f"the surface is flat: its size is {' x '.join(f'{1e3 * x:.4g}' for x in size)} mm")
    notes = []
    if size.max() < 5e-3 or size.max() > 2.0:
        notes.append(f"the part is {1e3 * size.max():.3g} mm long with {unit_mm:g} mm per unit of the STL file: is that right? 25.4 is for inches, 1000 for metres, 10 for centimetres")
    if gaps := _open_edges(t):
        notes.append(f"{gaps} edges have a triangle on one side only: a hole, or a corner in the middle of an edge. The grid could be built nevertheless; compare the volume with that of the CAD model")
    cell = (size.prod() / 4e5) ** (1 / 3)
    while True:                                                     # finer until the thin walls have six cells
        v = shape.voxelise(t, cell)
        g, part = v.g, v.part
        wall, axis = shape.walls(part, g)
        wall = _exact(t, wall, axis, part, g, v.origin)
        seen = wall[np.isfinite(wall)]
        thin = float(f"{1e3 * np.percentile(seen, 5):.2g}") / 1e3 if len(seen) else float(shape.cells_across(part, g)[part].min() * min(g[:3]))
        if thin / max(g[:3]) >= 6 or part.size * 8 > 3e7:
            break
        cell /= 2 if thin / max(g[:3]) < 3 else 1.4
    if thin / max(g[:3]) < 3:
        notes.append("the thinnest walls are too thin for the grid of this survey: their thickness is uncertain")
    label, pieces = ndimage.label(part)
    if pieces > 1:
        notes.append(f"{pieces} separate pieces: melt reaches only the piece with the gate")
    whole = float(part.sum() * g.vol) / (1.0 if gaps or np.isnan(v.fit) else v.fit)          # one closed shell: the volume of the surface itself
    thick, shells = findings.thick_places(part, g, v.origin), _shells(t)
    if np.isnan(v.fit):
        notes.append("shells overlap; that is allowed, and the volume is that of their union")
    share = {n: float((axis == i).sum() / max((axis >= 0).sum(), 1)) for i, n in enumerate((*AXES, "inclined"))}
    mm = lambda a: [float(f"{1e3 * x:.5g}") + 0.0 for x in np.atleast_1d(a)]
    sides = []
    for ax in range(3):
        area = np.moveaxis(part, ax, 0).sum((1, 2)) * g.vol / g[ax]
        levels = np.unique(t[..., ax])
        for high in (False, True):
            a = area[::-1] if high else area
            p, q = lo.copy(), hi.copy()
            end = (hi if high else lo)[ax]
            face = t[(np.abs(t[..., ax] - end) < 1e-6 * size.max()).all(1)]             # triangles in that plane; a round end has none
            if len(face):
                p, q = face.min((0, 1)), face.max((0, 1))
            else:
                at, other = np.argwhere(np.moveaxis(part, ax, 0)[-1 if high else 0]), [i for i in range(3) if i != ax]
                p[other], q[other] = lo[other] + at.min(0) * np.array(g[:3])[other], lo[other] + (at.max(0) + 1) * np.array(g[:3])[other]
            p[ax] = q[ax] = end
            same = np.abs(a / a[0] - 1) < 0.1
            stop = end + (-1 if high else 1) * (size[ax] if same.all() else int(np.argmin(same)) * g[ax])
            near = levels[np.abs(levels - stop).argmin()]                                # the section changes at a corner of the surface
            stop = near if abs(near - stop) < 1.5 * g[ax] else stop
            sides.append({"side": f"{AXES[ax]}_{'max' if high else 'min'}", "area_mm2": float(f"{1e6 * a[0]:.3g}"), "from_mm": mm(p), "to_mm": mm(q), "same_section_up_to_mm": mm(stop)[0]})
    sides.sort(key=lambda s: s["area_mm2"])
    planes = {AXES[ax]: mm((lo[ax] + hi[ax]) / 2)[0] for ax in range(3) if (np.flip(part, ax) != part).sum() < 0.01 * part.sum()}
    flat = max(range(3), key=lambda i: share[AXES[i]])
    grids = []
    for across, use in ((2, "trial of the set-up; pressures 10 to 20 % off"), (4, "usable"), (8, "good")):
        h = thin / across
        grids.append({"use": use, "cell_mm": float(f"{1e3 * h:.3g}"), "cells_across_thin_walls": across, "cells": int(whole / h**3), "about_s": seconds(whole / h**3)})
        if share[AXES[flat]] > 0.9:                                 # all walls lie in one plane: fine cells are only needed across them
            wide = min(thin / 2, float(np.delete(size, flat).min()) / 20)
            grids.append({"use": f"{use}, flat cells", "cell_mm": [float(f"{1e3 * (h if i == flat else wide):.3g}") for i in range(3)], "cells_across_thin_walls": across, "cells": int(whole / (h * wide**2)),
                          "about_s": seconds(whole / (h * wide**2))})
    notes += ["the cells of `grids` are for the whole part; each plane of symmetry halves them, if gate and cooling are symmetric too"] if planes else []
    return {"notes": notes, "stl": str(stl) if isinstance(stl, (str, Path)) else [str(x) for x in stl], "unit_mm": unit_mm, "triangles": len(t), "low_corner_mm": mm(lo), "high_corner_mm": mm(hi), "size_mm": mm(size), "volume_cm3": float(f"{1e6 * whole:.4g}"),
            "pieces": pieces, "wall_thickness_mm": {n: float(f"{1e3 * np.percentile(seen, q):.2g}") for n, q in (("thinnest_1pct", 1), ("thin_5pct", 5), ("median", 50), ("thick_95pct", 95))} if len(seen) else None,
            "thickest_places": thick, "walls_normal_to": {k: round(x, 3) for k, x in share.items()}, "symmetric_about_mm": planes, "outer_faces": sides} | ({"shells": shells} if shells else {}) | {"grids": grids}


class _Hint(NamedTuple):
    """An entry that is only written as a comment."""
    value: object


def _yaml(x) -> str:
    return yaml.safe_dump(x, default_flow_style=True, width=1e9).removesuffix("\n").removesuffix("\n...")


def draft(stl, unit_mm: float = 1.0, entries: dict | None = None, where=None) -> tuple[str, dict]:
    """A case file for a part with what its STL file tells, and null where somebody has to decide. entries: values that are known. where: directory of the case file. Also returns the survey."""
    s = inspect(stl, unit_mm)
    entries = dict(entries or {})
    where = Path(where or ".").resolve()
    short = lambda f: str(Path(f).resolve().relative_to(where)) if Path(f).resolve().is_relative_to(where) else str(Path(f).resolve())
    files = [short(f) for f in ([s["stl"]] if isinstance(s["stl"], str) else s["stl"])]
    first, last = (next(x for x in s["grids"] if x["cells_across_thin_walls"] == n) for n in (4, 8))
    size = " x ".join(f"{x:g}" for x in s["size_mm"])
    faces, land = [], None
    for f in s["outer_faces"][:4]:
        ax, high = AXES.index(f["side"][0]), f["side"].endswith("max")
        lo, hi, far = list(f["from_mm"]), list(f["to_mm"]), f["same_section_up_to_mm"]
        whole = [[far if i == ax and high else x for i, x in enumerate(lo)], [far if i == ax and not high else x for i, x in enumerate(hi)]]
        (lo if high else hi)[ax] = float(f"{lo[ax] - 1.5 * first['cell_mm'] if high else hi[ax] + 1.5 * first['cell_mm']:.5g}")
        faces.append(f"#   {f['side']}, {f['area_mm2']:g} mm2, same section up to {f['side'][0]} = {far:g}:  {_yaml({'box': [lo, hi]})}")
        land = land or whole
    lines = [("stl", files[0] if len(files) == 1 else files, f"{size} mm, {s['volume_cm3']:g} cm3" + ("" if Path(files[0]).suffix.lower() in SUFFIXES else ". Not its real size? Then set stl_unit_mm"))]
    if unit_mm != 1:
        lines.append(("stl_unit_mm", unit_mm, ""))
    lines += [("cell_mm", first["cell_mm"], f"4 cells across the thin walls, about {first['cells']:,} cells; {last['cell_mm']} for 8 cells and a good result"),
              ("symmetry_mm", _Hint(s["symmetric_about_mm"] or None), "the shape is symmetric there; halves the cells, but only right if gate and cooling are symmetric too" if s["symmetric_about_mm"] else "no plane of symmetry found"),
              ("gate", None, "where the melt enters. The smallest outer faces; a gate usually ends on one of them:"),
              ("cut_off", _Hint({"box": land}), "the whole gate, if it is cut off before the part warps"),
              ("material", None, "`moldsolve materials` lists those that come with the program; or your own file"),
              ("melt_C", None, ""), ("wall_C", None, "temperature of the mould surface; or `cooling` with channels"),
              ("h_wall", None, "W/m2K between plastic and mould. In published experiments: 3000 (PS, ABS), [[0, 1020], [100, 5384]] over the pressure in MPa (HDPE)"),
              ("fill_time_s", None, "or flow_cm3_s"), ("pack_MPa", None, "[[seconds after switch-over, MPa], ...], starting at 0; or pack_pressure_MPa and pack_time_s"), ("eject_s", None, "seconds after the start of injection. Not known? Set it long; last_to_solidify in the results then says how long cooling takes"),
              ("mould_compliance_um_per_MPa", _Hint(0), "how far the mould gives way under pressure; rigid if not given"), ("room_C", 23, "")]
    out = [f"# Draft for {files[0]}, written by `moldsolve new`. Fill in every null from the user, a data sheet or a publication; do not guess. Then: moldsolve check THIS_FILE",
           "# Lengths in mm, temperatures in C, pressures in MPa. All entries: moldsolve schema"]
    for key, value, note in lines:
        if any(k in entries for k in {"wall_C": ("cooling",), "fill_time_s": ("flow_cm3_s",), "pack_MPa": ("pack_pressure_MPa",), "gate": ("gates",)}.get(key, ())):
            continue
        hint = isinstance(value, _Hint) and key not in entries
        value = entries.pop(key, value.value if isinstance(value, _Hint) else value)
        text = f"{'# ' * hint}{key}: {_yaml(value)}"
        out.append(text + (f"{' ' * max(2, 28 - len(text))}# {note}" if note else ""))
        if key == "gate" and value is None:
            out += faces
    out += [f"{k}: {_yaml(v)}" for k, v in entries.items()]
    return "\n".join(out) + "\n", s


def check(path, change: dict | None = None) -> dict:
    """Is a case ready to run? Reads it, builds the grid, and says what will be calculated. Raises CaseError with all problems."""
    c = case.load_case(path, change=change)
    v, gate, part, remarks = case.mesh(c)
    doc, g, share = load_yaml(c["material"]), v.g, 2 ** sum(v.g.sym)
    eos, tool, in_mould = tait_from_yaml(doc), None, 0
    if c["cooling"]:
        tool, _, more = case.tool(c, v, eos)
        in_mould = merge(tool).n
        remarks += more
    for r in c["wall_regions"]:
        case._region(v, r, c["stl_unit_mm"] * 1e-3)
    about = overview(c["material"])
    if about.get("caution"):
        remarks.append(f"material file: {about['caution']}")
    if "missing_for_warpage" in about:
        remarks.append(f"no warpage and no residual stress: the material file has no {', '.join(about['missing_for_warpage'])}")
    elif not about["relaxation_data"]:
        remarks.append("the material file has no relaxation data: the solid is elastic, and its residual stress will be too high")
    across = shape.cells_across(v.part, g)
    volume, cavities = share * float(v.part.sum() * g.vol), c["runners"]["cavities"] if c["runners"] else 1
    wall, _ = shape.walls(v.part, g)
    wall = wall[np.isfinite(wall)]
    k, cp = thermal(doc, eos.b5)
    k, cp = (f if callable(f) else f[1] for f in (k, cp))
    T_wall = c["wall_C"] if c["wall_C"] is not None else float(np.mean([x["coolant_C"] for x in c["cooling"]["channels"]]))
    T, T_set = np.linspace(T_wall, c["melt_C"], 101) + 273.15, sets_at(eos, solid_from_yaml(doc)) - 273.15
    a = float(np.mean(k(T))) / float(np.mean(cp(T))) * float(eos.v(1e7, eos.b5))
    h = float(np.median(np.array(c["h_wall"], float)[:, 1])) if np.ndim(c["h_wall"]) else c["h_wall"]
    solid = lambda s: _solid_after(s, a, float(np.mean(k(T))), h, c["melt_C"], T_wall, T_set)
    slow = [x | {"solid_after_about_s": solid(1e-3 * x["cools_like_a_wall_of_mm"])} for x in findings.thick_places(part, g, v.origin)]
    last, end, flow = slow[0]["solid_after_about_s"], c["eject_s"], c["flow_cm3_s"] if c["flow_cm3_s"] is not None else float(f"{1e6 * cavities * volume / c['fill_time_s']:.4g}")
    more, seals = None, []
    if c["runners"]:
        more, seals, said = _about_runners(c, v, doc, eos, flow, solid, lambda d: _rod_solid_after(d, a, float(np.mean(k(T))), c["runners"]["h_wall"] or h, c["melt_C"], T_wall, T_set))
        remarks += said
    filling = (1e6 * cavities * volume + (more["volume_cm3"] if more else 0.0)) / float(np.mean(np.array(flow, float)[:, 1]) if np.ndim(flow) else flow)
    if last is None:
        remarks.append(f"the mould ({T_wall:.3g} C) is hotter than the temperature at which the plastic sets ({T_set:.3g} C): it will not become solid")
    elif last > 0.9 * end:
        remarks.append(f"the place at {case._place(slow[0]['at_mm'])} cools like a wall of {slow[0]['cools_like_a_wall_of_mm']:g} mm: about {last:g} s until it is solid, and the part is ejected after {end:g} s")
    times = {"median_wall": solid(float(np.median(wall)))} if len(wall) else None
    land = gate & ~part if (gate & ~part).any() else None
    neck = None if land is None else results.sealed(v.part, part, land, shape.slow_to_cool(v.part, g, land))           # the thinnest place on the way from the gate to the part
    freeze, held = None if neck is None else solid(neck), max([t for t, p in c["pack_MPa"] if p >= 0.5 * max(q for _, q in c["pack_MPa"])], default=0.0)
    early = [x for x in seals if x is not None]
    if early and (freeze is None or min(early) < 0.9 * freeze):
        if freeze:
            remarks.append(f"the thinnest place of the runners is solid after about {min(early):g} s, before the gate in the grid ({freeze:g} s): it decides how long packing acts")
        freeze = min(early)
    if freeze and filling + held < 0.9 * freeze:
        remarks.append(f"the gate needs at least {freeze:g} s until it is solid, up to twice as long while melt flows through it, and the packing pressure ends after {filling + held:.3g} s: plastic will flow back out. Intended?")
    remarks += case.assumed(c)
    cells = int(v.part.sum())
    return {"case": str(path), "name": c["name"], "ready": True, "grid": list(v.part.shape), "cell_mm": [float(f"{1e3 * h:.4g}") for h in g[:3]], "cells": cells, "modelled_fraction": 1 / share, "volume_cm3": float(f"{1e6 * volume:.4g}"),
            "cells_across": {"thinnest_5pct_of_the_part": int(np.percentile(across[v.part], 5)), "gate": case.cells_across_gate(across, gate)}, "gate_cells": int(gate.sum()), "cut_off_share": float(f"{1 - part.sum() / cells:.3g}"),
            "flow_cm3_s": flow, **({"runners": more} if more else {}), "fills_in_about_s": float(f"{filling:.3g}"), "walls_solid_after_about_s": times, "gate_solid_after_at_least_s": freeze, "slowest_places": slow, "material": about["material"], **({"inserts": case._about_inserts(c, v)} if c["inserts"] else {}),
            "about_s": seconds(cells, packing_steps(end if last is None else last, max(end - filling, 0.0), c["numerics"]["dt_max"]), in_mould), **({} if tool is None else {"mould_cells": in_mould}), "results": str(c["output"] / c["name"]) + ".json", "remarks": remarks}

"""Before a run: what an STL file contains, a draft of its case file, and whether a case is ready. Everything a person would look up in a viewer, as numbers."""
from __future__ import annotations

from pathlib import Path
from typing import NamedTuple

import numpy as np
import yaml
from scipy import ndimage

from . import case, shape
from .cad import SUFFIXES
from .materials import load_yaml, overview, thermal
from .pvt import tait_from_yaml

AXES = "xyz"
TRAY = np.array([[4740, 37920, 133414, 303360, 595200], [4.5, 16, 66, 167, np.nan], [5.0, 7.0, 14, 22, 41]])     # cells, s on 8 cores of a Ryzen 7 8700G, s on an RTX 4090: docs/performance.md


def seconds(cells: int) -> dict:
    """Computing time of the whole cycle, from the runs of the tray example."""
    out = {}
    for name, t in zip(("cpu_8_cores", "rtx_4090"), TRAY[1:]):
        n, t = np.log(TRAY[0][np.isfinite(t)]), np.log(t[np.isfinite(t)])
        x = np.log(max(cells, 1))
        y = np.interp(x, n, t) + max(0.0, x - n[-1]) * (t[-1] - t[-2]) / (n[-1] - n[-2])
        out[name] = float(f"{np.exp(y):.2g}")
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


def _walls(part, g):
    """Thickness in m of the wall at every cell, and the axis to which it is normal (3: inclined, -1: no wall). nan where walls meet."""
    normal, length, meet = shape._walls(part, g)
    t = np.full(part.shape, np.nan)
    axis = np.full(part.shape, -1)
    wall = normal.any(0)
    along = np.abs(normal).argmax(0)
    size = np.take_along_axis(np.abs(normal), along[None], 0)[0]
    t[wall] = (np.take_along_axis(length, along[None], 0)[0][wall]) * size[wall]
    rod = part & ~wall & ~meet
    t[rod] = length.min(0)[rod]
    axis[wall] = np.where(size < 0.995, 3, along)[wall]
    return t, axis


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
        wall, axis = _walls(part, g)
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
    whole = float(part.sum() * g.vol)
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
    return {"stl": str(stl) if isinstance(stl, (str, Path)) else [str(x) for x in stl], "unit_mm": unit_mm, "triangles": len(t), "low_corner_mm": mm(lo), "high_corner_mm": mm(hi), "size_mm": mm(size), "volume_cm3": float(f"{1e6 * whole:.4g}"),
            "pieces": pieces, "wall_thickness_mm": {n: float(f"{1e3 * np.percentile(seen, q):.2g}") for n, q in (("thinnest_1pct", 1), ("thin_5pct", 5), ("median", 50), ("thick_95pct", 95))} if len(seen) else None,
            "walls_normal_to": {k: round(x, 3) for k, x in share.items()}, "symmetric_about_mm": planes, "outer_faces": sides, "grids": grids, "notes": notes + (["the cells of `grids` are for the whole part; each plane of symmetry halves them, if gate and cooling are symmetric too"] if planes else [])}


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
              ("fill_time_s", None, "or flow_cm3_s"), ("pack_MPa", None, "[[seconds after switch-over, MPa], ...], starting at 0"), ("eject_s", None, "seconds after the start of injection"), ("room_C", 23, "")]
    out = [f"# Draft for {files[0]}, written by `moldsolve new`. Fill in every null from the user, a data sheet or a publication; do not guess. Then: moldsolve check THIS_FILE",
           "# Lengths in mm, temperatures in C, pressures in MPa. All entries: moldsolve schema"]
    for key, value, note in lines:
        if any(k in entries for k in {"wall_C": ("cooling",), "fill_time_s": ("flow_cm3_s",), "gate": ("gates",)}.get(key, ())):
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
    eos = tait_from_yaml(doc)
    if c["cooling"]:
        remarks += case.tool(c, v, eos)[-1]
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
    volume = share * float(v.part.sum() * g.vol)
    wall, _ = _walls(v.part, g)
    wall = wall[np.isfinite(wall)]
    k, cp = thermal(doc, eos.b5)
    k, cp = (f if callable(f) else f[1] for f in (k, cp))
    T_wall = c["wall_C"] if c["wall_C"] is not None else float(np.mean([x["coolant_C"] for x in c["cooling"]["channels"]]))
    T = np.linspace(T_wall, c["melt_C"], 101) + 273.15
    a = float(np.mean(k(T))) / float(np.mean(cp(T))) * float(eos.v(1e7, eos.b5))
    solid = lambda s: s**2 / (np.pi**2 * a) * np.log(4 / np.pi * (c["melt_C"] - T_wall) / (eos.b5 - 273.15 - T_wall))
    times = {n: float(f"{solid(np.percentile(wall, q)):.3g}") for n, q in (("median_wall", 50), ("thick_wall_95pct", 95))} if len(wall) else None
    if times and times["thick_wall_95pct"] > c["eject_s"]:
        remarks.append(f"thick places need about {times['thick_wall_95pct']:g} s until their middle is solid, and the part is ejected after {c['eject_s']:g} s")
    flow = c["flow_cm3_s"] if c["flow_cm3_s"] is not None else float(f"{1e6 * volume / c['fill_time_s']:.4g}")
    cells = int(v.part.sum())
    return {"case": str(path), "name": c["name"], "ready": True, "grid": list(v.part.shape), "cell_mm": [float(f"{1e3 * h:.4g}") for h in g[:3]], "cells": cells, "modelled_fraction": 1 / share, "volume_cm3": float(f"{1e6 * volume:.4g}"),
            "cells_across": {"thinnest_5pct_of_the_part": int(np.percentile(across[v.part], 5)), "gate": int(across[gate].min())}, "gate_cells": int(gate.sum()), "cut_off_share": float(f"{1 - part.sum() / cells:.3g}"),
            "flow_cm3_s": flow, "middle_solid_after_s": times, "material": about["material"], "about_s": seconds(cells), "results": str(c["output"] / c["name"]) + ".json", "remarks": remarks}

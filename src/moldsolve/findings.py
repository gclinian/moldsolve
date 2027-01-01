"""The places in a result that somebody would look for in a viewer, as short lists: what solidifies last, where it sinks in, where fronts met, how the walls are bent. Lengths here in mm and um."""
from __future__ import annotations

import numpy as np
from scipy import ndimage

from . import results, shape
from .grid import Spacing

MOST = 3e5          # cells for which the slow places are worth a solve; finer grids are made coarser first
LISTS = ("last_to_solidify", "deepest_sinks", "weld_lines", "air_traps", "walls", "runners", "gates", "channels", "cavities")          # their names in the summary
mm = lambda x: [round(1e3 * float(a), 3) + 0.0 for a in x]


def _coarser(part, g: Spacing):
    """Every two cells along each axis made one, half full counts as full; symmetry planes stay where they are."""
    n = [(-a % 2, 0) if g.sym[2 * i + 1] else (0, -a % 2) for i, a in enumerate(part.shape)]
    p = np.pad(part, n).astype(np.float32)
    p = p.reshape(p.shape[0] // 2, 2, p.shape[1] // 2, 2, p.shape[2] // 2, 2).mean((1, 3, 5))
    return p >= 0.5, g._replace(dx=2 * g.dx, dy=2 * g.dy, dz=2 * g.dz), np.array([a for a, _ in n]) * np.array(g[:3])


def thick_places(part, g: Spacing, origin, n=3) -> list[dict]:
    """Where a part cools slowest, before anything is calculated: [{at_mm, cools_like_a_wall_of_mm}], slowest first."""
    part, origin = np.asarray(part, bool), np.asarray(origin, float)
    while part.sum() > MOST and min(part.shape) > 8:
        part, g, moved = _coarser(part, g)
        origin = origin - moved
    return [{"at_mm": mm(at), "cools_like_a_wall_of_mm": float(f"{1e3 * s:.3g}")} for s, at in results.peaks(shape.slow_to_cool(part, g), g, origin, n)]


def last_to_solidify(part, t_freeze, T, t0, g, origin, n=3) -> list[dict]:
    """t_freeze: s after t0, nan where still melt at ejection; there the hottest places count."""
    melt = part & ~np.isfinite(t_freeze)
    if melt.any():
        return [{"at_mm": mm(at), "solid_after_s": None, "temperature_at_ejection_C": round(v - 273.15, 1)} for v, at in results.peaks(np.where(melt, T, np.nan), g, origin, n)]
    return [{"at_mm": mm(at), "solid_after_s": float(f"{t0 + v:.4g}")} for v, at in results.peaks(np.where(part, t_freeze, np.nan), g, origin, n)]


def deepest(part, depth, g, origin, n=5) -> list[dict]:
    """depth in um."""
    a = np.where(part, depth, np.nan)
    return [{"at_mm": mm(at), "missing_depth_um": float(f"{v:.3g}")} for v, at in results.peaks(a, g, origin, n, least=0.1 * float(np.nanmax(a, initial=0.0)))]


def weld_lines(angle, T_front, g, origin, n=6) -> list[dict]:
    return [{"from_mm": mm(w.low), "to_mm": mm(w.high), "length_mm": float(f"{1e3 * w.length:.3g}"), "meeting_angle_deg": round(w.angle), "front_temperature_C": round(w.temperature, 1)} for w in results.welds(angle, T_front, g, origin, n)]


def air_traps(traps, size, n=8) -> tuple[list[dict], int]:
    """Traps next to each other are one place, the last to close counts. Returns the n last ones, and how many places there are. size: of the part, m."""
    if not traps:
        return [], 0
    keep = results.apart(np.array([t.at for t in traps]), np.array([t.time for t in traps]), len(traps), 0.05 * size)
    return [{"at_mm": mm(traps[i].at), "closes_s": float(f"{traps[i].time:.4g}")} for i in keep[:n]], len(keep)


def bent_walls(part, g: Spacing, origin, left, n=8) -> list[dict]:
    """How every large flat wall normal to an axis is bent and tilted. left: m, displacement of the nodes of warpage.voxel_mesh that is left after shrinkage and rigid motion.
    The displacement across the wall is described by a surface of second order over the other two axes."""
    from .warpage import voxel_mesh
    thick, axis = shape.walls(part, g)
    _, cells, ijk = voxel_mesh(part, g)
    u = np.zeros((*part.shape, 3))
    u[tuple(ijk.T)] = np.asarray(left)[cells].mean(1)
    h, origin, out = np.array(g[:3]), np.asarray(origin, float), []
    for ax in range(3):
        label, _ = ndimage.label(axis == ax)
        for i, where in enumerate(ndimage.find_objects(label)):
            m = label[where] == i + 1
            if m.sum() < 0.02 * part.sum():
                continue
            at = np.argwhere(m) + [s.start for s in where]
            lo, hi, wall = origin + at.min(0) * h, origin + (at.max(0) + 1) * h, float(np.nanmedian(thick[where][m]))
            x, y = origin + (at + 0.5) * h, u[where][m][:, ax]
            terms, of, whole = [np.ones(len(x))], [None], {}
            for b in (b for b in range(3) if b != ax):
                side = next((s for s in (0, 1) if g.sym[2 * b + s] and (at[:, b] == (0, part.shape[b] - 1)[s]).any()), None)       # goes on behind a plane of symmetry
                if hi[b] - lo[b] < (2.5 if side is not None else 5) * wall:
                    continue
                middle, whole[b] = (lo[b] + hi[b]) / 2 if side is None else (lo[b], hi[b])[side], (hi[b] - lo[b]) * (1 if side is None else 2)
                s = (x[:, b] - middle) / (whole[b] / 2)                     # -1 to 1
                if side is None:
                    terms, of = terms + [s], of + [("tilt", b)]
                terms, of = terms + [s**2], of + [("bow", b)]
            if len(of) == 1:
                continue
            c = np.linalg.lstsq(np.stack(terms, 1), y, rcond=None)[0]
            um = lambda v: round(1e6 * float(v), 1) + 0.0
            found = {k: {"xyz"[q[1]]: um(f * v) for q, v in zip(of[1:], c[1:]) if q[0] == k} for k, f in (("bow", -1), ("tilt", 2))}
            out.append({"normal_to": "xyz"[ax], "from_mm": mm(lo), "to_mm": mm(hi), "bow_um": found["bow"], "tilt_um": found["tilt"]})
    return sorted(out, key=lambda w: -max(map(abs, (*w["bow_um"].values(), *w["tilt_um"].values()))))[:n]


def lines(out: dict) -> list[str]:
    """The first of every list in words, for people who read the log."""
    at, said = lambda x: "(" + ", ".join(f"{a:.3g}" for a in x) + ") mm", []
    num = lambda x, unit, none="–": none if x is None else f"{x:.3g} {unit}"
    if x := out.get("runners"):
        said.append(f"runners: {num(x['volume_cm3'], 'cm3')} cold" + (f", {100 * x['share_of_the_shot']:.3g} % of the shot, solid after {num(x['solid_after_s'], 's', 'ejection')}" if "mass_g" in x else ""))
    for x in out.get("channels", ()):
        said.append(f"channel {x['channel']}: takes {num(x['pressure_drop_MPa'], 'MPa')}, highest shear rate {num(x['shear_rate_max_1_s'], '1/s')}, melt {num(x['melt_gets_hotter_by_C'], 'C')} hotter, solid after {num(x['solid_after_s'], 's')}")
    for x in out.get("gates", ()):
        said.append(f"{x['gate']}: melt after {num(x['reached_s'], 's')}, {100 * (x['share_of_the_plastic'] or 0):.3g} % of the plastic, {num(x['pressure_MPa'], 'MPa')} and {num(x['temperature_C'], 'C')} with 95 % filled, frozen after {num(x['frozen_s'], 's')}")
    for x in out.get("cavities", ()):
        said.append(f"cavity {at(x['from_mm'])} to {at(x['to_mm'])}: full after {num(x['full_s'], 's')}" + (f", {num(x['mass_g'], 'g')}" if "mass_g" in x else ""))
    if x := out.get("last_to_solidify"):
        said.append(f"solidifies last: {at(x[0]['at_mm'])}, " + (f"after {x[0]['solid_after_s']:.3g} s" if x[0]["solid_after_s"] is not None else f"still melt at ejection with {x[0]['temperature_at_ejection_C']:g} C"))
    if x := out.get("deepest_sinks"):
        said.append(f"deepest sink mark or void: {at(x[0]['at_mm'])}, {x[0]['missing_depth_um']:.3g} um")
    if x := out.get("weld_lines"):
        said.append(f"longest weld line: {at(x[0]['from_mm'])} to {at(x[0]['to_mm'])}, fronts at {x[0]['front_temperature_C']:g} C")
    if x := out.get("air_traps"):
        said.append(f"fills last: {at(x[0]['at_mm'])}")
    if x := out.get("walls"):
        w = x[0]
        said.append(f"most bent wall: {at(w['from_mm'])} to {at(w['to_mm'])}, with + towards +{w['normal_to']}: bow " + ", ".join(f"{v:+.3g} um along {k}" for k, v in w["bow_um"].items()) + (", tilt " + ", ".join(f"{v:+.3g} um along {k}" for k, v in w["tilt_um"].items()) if w["tilt_um"] else ""))
    return said

"""Pictures of a result as PNG files, for reports and for AI agents that can look at them: the part from outside with one field in colour, its warped shape, or a section."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .grid import Spacing
from .query import Result
from .report import FIELDS, NODAL

RAMP = ("#cce3fd", "#b6d5f8", "#9dc8f7", "#84b9f3", "#6aabf1", "#519ced", "#338ced", "#257de0", "#2370cd", "#1b64be", "#1757ac", "#0f4a96", "#0e3d7e")       # as on the results page
SIGNED = ("#1757ac", "#257de0", "#84b9f3", "#ececec", "#f9b48f", "#f47230", "#b8480f")                      # for values on both sides of zero
INK, INK2, NONE = "#191919", "#666666", "#c9c9c9"
VIEWS = {"above": (-0.45, -0.75, 0.55), "below": (-0.45, -0.75, -0.55), "x": (1, 0, 0), "-x": (-1, 0, 0), "y": (0, 1, 0), "-y": (0, -1, 0), "z": (0, 0, 1), "-z": (0, 0, -1)}


def _whole(r: Result, name):
    """The field over the whole part, with what lies behind the planes of symmetry: cells (bool box), their values (or None), values and displacements (mm) at the corners (or None), first corner and cell size in mm."""
    d = r._data
    part, h, o = d["cavity"], d["spacing_mm"], d["origin_mm"].astype(float).copy()
    cell = corner = move = None
    _, a, sign = r._field(name)
    if f"cell_{name}" in d:
        cell = np.full(part.shape, np.nan)
        cell[part] = a
    else:
        from .warpage import voxel_mesh
        part = d["part"]
        at = tuple(np.round(voxel_mesh(part, Spacing(1, 1, 1))[0]).astype(int).T)
        corner = np.full(tuple(n + 1 for n in part.shape), np.nan)
        corner[at] = a
        move = np.zeros((*corner.shape, 3))
        move[at] = 1e-3 * d["node_warpage_um" if name.startswith("warpage") else "node_displacement_um"]
    for ax in range(3):
        if d["sym"][2 * ax]:
            both = lambda x: np.concatenate([np.flip(x, ax), x], ax)
            skip = lambda x, s: np.concatenate([s * np.flip(x, ax), np.delete(x, 0, ax)], ax)           # the corners on the plane belong to both halves
            o[ax] -= part.shape[ax] * h[ax]
            part, cell = both(part), None if cell is None else both(cell)
            if corner is not None:
                corner, move = skip(corner, sign[ax]), skip(move, np.where(np.arange(3) == ax, -1.0, 1.0))
    return part, cell, corner, move, o, h


def _quads(part, toward):
    """Outer faces that look to the viewer: their cells (n, 3), corners (n, 2, 2, 3) as numbers in the grid of corners, and how much they face the viewer."""
    cells, corners, light = [], [], []
    for ax in range(3):
        side = int(toward[ax] > 0)
        if abs(toward[ax]) < 1e-9:
            continue
        beyond = np.roll(part, -1 if side else 1, ax)
        beyond[tuple((-1 if side else 0) if i == ax else slice(None) for i in range(3))] = False
        c = np.argwhere(part & ~beyond)
        q = np.repeat(np.repeat(c[:, None, None], 2, 1), 2, 2)
        q[..., ax] += side
        b, e = [i for i in range(3) if i != ax]
        q[:, 1, :, b] += 1
        q[:, :, 1, e] += 1
        cells.append(c)
        corners.append(q)
        light.append(np.full(len(c), (0.95, 0.9, 1.0)[ax]))
    return np.concatenate(cells), np.concatenate(corners), np.concatenate(light)


def _seen(part, cell, corner, place, toward, pixels):
    """Values and brightness that the viewer sees, (height, width), nan outside of the part, where an outline goes, and the frame in mm. place: of every corner (.., 3), mm."""
    toward = np.array(toward, float) / np.linalg.norm(toward)
    right = np.cross((0, 0, 1) if abs(toward[2]) < 0.99 else (0, 1, 0), toward)
    right /= np.linalg.norm(right)
    axes = np.stack([right, np.cross(toward, right), toward], 1)
    cells, q, light = _quads(part, toward)
    P = place[tuple(np.moveaxis(q, -1, 0))] @ axes                                       # (n, 2, 2, 3): right, up, towards the viewer
    lo, hi = P[..., :2].min((0, 1, 2)), P[..., :2].max((0, 1, 2))
    px = float((hi - lo).max() / pixels)
    size = np.maximum(np.ceil((hi - lo) / px).astype(int), 1)
    value, bright, depth = np.full(size.prod(), np.nan), np.full(size.prod(), np.nan), np.full(size.prod(), -np.inf)
    n = np.ceil(np.maximum(np.linalg.norm(P[:, 1] - P[:, 0], axis=-1).max(1), np.linalg.norm(P[:, :, 1] - P[:, :, 0], axis=-1).max(1)) / px * 1.5).astype(int) + 1
    for m in np.unique(n):                                                              # faces that need the same number of points
        on = np.flatnonzero(n == m)
        s = (np.arange(m) + 0.5) / m
        w = np.stack([np.outer(1 - s, 1 - s), np.outer(1 - s, s), np.outer(s, 1 - s), np.outer(s, s)], -1).reshape(-1, 4)
        for part_ in np.array_split(on, max(1, len(on) * m * m // 4_000_000 + 1)):
            X = np.einsum("pc,ncx->npx", w, P[part_].reshape(-1, 4, 3)).reshape(-1, 3)
            v = np.repeat(cell[tuple(cells[part_].T)], m * m) if corner is None else np.einsum("pc,nc->np", w, corner[tuple(np.moveaxis(q[part_], -1, 0))].reshape(-1, 4)).ravel()
            ij = np.clip(((X[:, :2] - lo) / px).astype(int), 0, size - 1)
            at = ij[:, 1] * size[0] + ij[:, 0]
            order = np.argsort(X[:, 2], kind="stable")                                  # the nearest comes last and stays
            order = order[X[order, 2] > depth[at[order]]]
            b = np.repeat(light[part_], m * m)
            value[at[order]], bright[at[order]], depth[at[order]] = v[order], b[order], X[order, 2]
    shape = (size[1], size[0])
    depth = np.pad(depth.reshape(shape), 1, constant_values=-np.inf)
    jump = max(6 * px, 2 * float(np.linalg.norm(place[1, 0, 0] - place[0, 0, 0]) if len(place) > 1 else 0))
    line = np.zeros(shape, bool)
    for ax in (0, 1):
        for d in (1, -1):
            with np.errstate(invalid="ignore"):
                line |= (depth - np.roll(depth, d, ax) > jump)[1:-1, 1:-1]                  # much nearer than what is next to it
    return value.reshape(shape), bright.reshape(shape), line, (lo[0], lo[0] + size[0] * px, lo[1], lo[1] + size[1] * px), axes


def _colours(value, bright, line, norm, ramp, none):
    """RGB image, two by two points to a pixel; white where there is nothing."""
    rgb = ramp(norm(np.ma.masked_invalid(value)))[..., :3]
    light = np.nan_to_num(bright, nan=1.0)[..., None]
    rgb = np.where(np.isfinite(value)[..., None], rgb * light, none * light**2)
    rgb = np.where(np.isfinite(bright)[..., None], rgb, 1.0)
    rgb[line] = 0.45 * rgb[line] + 0.55 * np.array([0.25, 0.25, 0.25])
    rgb = np.pad(rgb, ((0, rgb.shape[0] % 2), (0, rgb.shape[1] % 2), (0, 0)), constant_values=1.0)
    return rgb.reshape(rgb.shape[0] // 2, 2, rgb.shape[1] // 2, 2, 3).mean((1, 3))


def picture(result, field: str, path, *, view=None, section: dict | None = None, exaggerate: float | None = None, limits=None) -> dict:
    """Write a PNG of one field of a finished run, and say what it shows. result: its .json file.
    view: one or more of VIEWS, or directions (x, y, z) to the viewer; by default from above and from below. section: {"z": 1.5} instead, a cut at this place in mm.
    exaggerate: factor for the change of shape in pictures of warpage and displacement, by default so that it can be seen. limits: of the colours, [low, high]."""
    from matplotlib import colormaps, colors
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.cm import ScalarMappable
    from matplotlib.figure import Figure
    r = Result(result)
    part, cell, corner, move, o, h = _whole(r, field)
    base = field if field in FIELDS else next((n for n in NODAL if n.split("_")[0] == field.split("_")[0]), field)
    label, unit, _ = (FIELDS | NODAL)[base]
    label += f", {field.split('_')[1]} component" if field != base else ""
    corners = np.stack(np.meshgrid(*[np.arange(n + 1) for n in part.shape], indexing="ij"), -1) * h + o
    if section:
        (axis, where), = section.items()
        ax = "xyz".index(axis)
        k = int(np.floor((where - o[ax]) / h[ax] + 1e-5))
        k -= k == part.shape[ax]
        if not 0 <= k < part.shape[ax] or not np.take(part, k, ax).any():
            raise ValueError(f"the section {axis} = {where:g} mm does not meet the part, which reaches from {o[ax]:.4g} to {o[ax] + part.shape[ax] * h[ax]:.4g} mm")
        if corner is not None:
            near = np.stack([corner[tuple(slice(i, n + i) for i, n in zip(s, part.shape))] for s in np.ndindex(2, 2, 2)])
            cell = np.where(part, near.mean(0), np.nan)
        b, e = [i for i in range(3) if i != ax]
        v, on = np.take(cell, k, ax), np.take(part, k, ax)
    a = v[on] if section else cell[part] if corner is None else corner
    a = a[np.isfinite(a)]
    if not len(a):
        raise ValueError(f"{field} has no value anywhere in this run, so there is nothing to show")
    low, high = (float(x) for x in (limits or np.percentile(a, (0.5, 99.5))))
    if not high > low:
        low, high = low - 0.5 * (abs(low) or 1), high + 0.5 * (abs(high) or 1)
    signed = field != base and low < 0 < high                                                    # a component of a vector: zero in the middle
    if signed:
        low, high = -max(-low, high), max(-low, high)
    ramp = colors.LinearSegmentedColormap.from_list("ramp", SIGNED if signed else RAMP, N=21 if signed else 20)
    norm, none = colors.Normalize(low, high, clip=True), np.array(colors.to_rgb(NONE))
    notes, fig = [], Figure(facecolor="white")
    FigureCanvasAgg(fig)
    text = dict(color=INK2, fontsize=9)
    if section:
        rows, cols = np.flatnonzero(on.any(0)), np.flatnonzero(on.any(1))
        cut = (slice(cols[0], cols[-1] + 1), slice(rows[0], rows[-1] + 1))
        v, on = v[cut], on[cut]
        frame = (o[b] + cols[0] * h[b], o[b] + (cols[-1] + 1) * h[b], o[e] + rows[0] * h[e], o[e] + (rows[-1] + 1) * h[e])
        wide, tall = frame[1] - frame[0], frame[3] - frame[2]
        stretch = max(1, round(0.18 * wide / tall)) if wide > tall else 1 / max(1, round(0.25 * tall / wide))
        fig.set_size_inches(9, min(8.0, max(2.6, 1.6 + 7.2 * stretch * tall / wide)))
        p = fig.add_axes((0.08, 0.9 / fig.get_figheight(), 0.76, 1 - 1.7 / fig.get_figheight()))
        rgb = np.where(np.isfinite(v)[..., None], ramp(norm(np.ma.masked_invalid(v)))[..., :3], np.where(on[..., None], none, 1.0))
        p.imshow(np.moveaxis(rgb, 1, 0), origin="lower", extent=frame, aspect=stretch, interpolation="nearest")
        p.set_xlabel(f"{'xyz'[b]} (mm)", **text)
        p.set_ylabel(f"{'xyz'[e]} (mm)", **text)
        p.tick_params(colors=INK2, labelsize=8)
        for s in p.spines.values():
            s.set_visible(False)
        notes.append(f"section at {axis} = {o[ax] + (k + 0.5) * h[ax]:.4g} mm")
        if stretch != 1:
            notes.append(f"{'xyz'[e] if stretch > 1 else 'xyz'[b]} drawn {max(stretch, 1 / stretch):.0f} times larger")
    else:
        names = ["above", "below"] if view is None else [view] if isinstance(view, str) or isinstance(view[0], (int, float)) else list(view)
        unknown = [n for n in names if isinstance(n, str) and n not in VIEWS]
        if unknown:
            raise ValueError(f"no view {unknown[0]!r}; there are {', '.join(VIEWS)}, or a direction x,y,z to the viewer")
        if move is not None:
            size = float(np.linalg.norm(np.ptp(corners[:-1, :-1, :-1][part], axis=0)))
            most = float(np.linalg.norm(np.nan_to_num(move), axis=-1).max())
            if exaggerate is None:
                exaggerate = float(f"{0.06 * size / most:.1g}") if most > 0 else 1.0
            corners = corners + exaggerate * move
            notes.append(f"change of shape drawn {exaggerate:g} times larger")
        shots = [_seen(part, cell, corner, corners, VIEWS[n] if isinstance(n, str) else n, 1400 if len(names) == 1 else 1100) for n in names]
        across = [s[3][1] - s[3][0] for s in shots]
        up = max((s[3][3] - s[3][2]) for s in shots)
        width = 9.0 if len(shots) > 1 or across[0] > 1.3 * up else 6.5
        scale = 0.80 * width / (sum(across) * (1 + 0.06 * (len(shots) - 1)))                      # inches per mm, the same for all views
        scale = min(scale, 6.5 / up)
        fig.set_size_inches(width, 1.55 + scale * up)
        H, x = fig.get_figheight(), 0.03
        for n, s, w in zip(names, shots, across):
            p = fig.add_axes((x, 0.75 / H, w * scale / width, up * scale / H))
            p.imshow(_colours(*s[:3], norm, ramp, none), origin="lower", extent=s[3], interpolation="antialiased")
            mid = (s[3][2] + s[3][3]) / 2
            p.set_ylim(mid - up / 2, mid + up / 2)
            p.axis("off")
            said = n if isinstance(n, str) else ", ".join(format(q, "g") for q in n)
            fig.text(x, 0.28 / H, f"from {said}", **text)
            small = fig.add_axes((x + (0.5 + 0.075 * len(said)) / width, 0.02 / H, 0.62 / width, 0.62 / H))             # which way x, y and z go
            small.axis("off")
            small.set_xlim(-1.3, 1.3)
            small.set_ylim(-1.3, 1.3)
            for i, q in enumerate("xyz"):
                d = s[4][i, :2]
                if np.linalg.norm(d) > 0.15:
                    small.plot([0, 0.8 * d[0]], [0, 0.8 * d[1]], color=INK2, lw=1)
                    small.text(*(1.12 * d), q, ha="center", va="center", color=INK2, fontsize=8)
            x += w * scale / width + 0.04
    H = fig.get_figheight()
    fig.text(0.03, 1 - 0.3 / H, f"{label}{f' ({unit})' if unit else ''}", color=INK, fontsize=12, va="center")
    fig.text(0.03, 1 - 0.53 / H, " · ".join([r.summary["name"], *notes]), va="center", **text)
    bar = fig.add_axes((0.895, 0.85 / H, 0.018, 1 - 1.6 / H))
    c = fig.colorbar(ScalarMappable(norm, ramp), cax=bar, extend={(False, False): "neither", (True, False): "min", (False, True): "max", (True, True): "both"}[(bool(a.min() < low), bool(a.max() > high))])
    c.outline.set_visible(False)
    c.ax.tick_params(colors=INK2, labelsize=8, length=2)
    blank = corner is None and not np.isfinite(v[on] if section else cell[part]).all()
    if blank:
        fig.text(0.97, 0.28 / H, "grey: no value", ha="right", **text)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    i = [int(x) for x in fig.get_size_inches() * 150]
    return r._about(field) | {"picture": str(path), "pixels": i, "colours_from": low, "colours_to": high, "min": float(a.min()), "max": float(a.max()), "notes": notes + ["grey: no value"] * blank}

"""What one wants to know about a moulding, derived from the fields of filling and packing: weld lines, air traps, sink marks, frozen layer. Arrays over the box."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import NamedTuple

import numpy as np
from scipy import ndimage

from .grid import Spacing
from .shape import cells_across


@dataclass
class PackResult:
    """A part at ejection, on the cavity grid."""

    T: np.ndarray
    p: np.ndarray
    mass: np.ndarray              # kg per cell
    p_freeze: np.ndarray          # Pa, pressure when the cell solidified (nan if still molten)
    t_freeze: np.ndarray          # s after the start of packing
    history: dict[str, np.ndarray] = field(default_factory=dict)
    status: str = "ok"
    void: np.ndarray | None = None          # empty fraction at solidification (glass only)
    stress: np.ndarray | None = None        # Pa, (*grid, 3, 3), deviatoric; the full stress is this minus p on the diagonal
    probes: np.ndarray | None = None        # Pa, (steps, probes)
    slack: np.ndarray | None = None         # (*grid, 3, 3), how much thinner than its place in the mould the solid has become (glass only)
    drawn: np.ndarray | None = None         # (*grid, 3), contraction of the walls in their plane inside the mould, along x, y and z; part of `slack` (glass only)
    crystallised: np.ndarray | None = None  # share of what can crystallise (only for a plastic with crystallisation kinetics)
    modulus: np.ndarray | None = None       # Pa, what storage has left of the shear modulus for strain that came at ejection; `stress` is then that after storage


def _mirrored(a, g: Spacing, w: int, sign=None):
    """Padded by w cells: mirrored at symmetry planes, zero elsewhere. sign: axis whose component changes its sign in the mirror of that axis."""
    for ax in range(3):
        for side in range(2):
            n = a.shape[ax]
            k = min(w, n)
            cut = np.take(a, range(k - 1, -1, -1) if side == 0 else range(n - 1, n - 1 - k, -1), axis=ax)
            if not g.sym[2 * ax + side]:
                cut = np.zeros_like(cut)
            elif sign == ax:
                cut = -cut
            if k < w:
                cut = np.concatenate([np.zeros_like(np.take(cut, [0] * (w - k), axis=ax)), cut] if side == 0 else [cut, np.zeros_like(np.take(cut, [0] * (w - k), axis=ax))], axis=ax)
            a = np.concatenate([cut, a] if side == 0 else [a, cut], axis=ax)
    return a


def weld_lines(part, velocity, g: Spacing, *, largest_angle=135.0, reach=None):
    """Meeting angle of melt fronts in degrees: 0 where they run head-on into each other, nan where the meeting angle is above `largest_angle` (the usual limit between weld and meld
    lines) or the melt flows side by side. velocity: of the melt when it filled the cell. The directions are averaged over `reach` cells on both sides, by default the wall thickness,
    because within a wall the melt also flows from the middle to the surfaces."""
    part = np.asarray(part, bool)
    w = int(reach or max(2, round(float(np.median(cells_across(part, g)[part])))))
    size = np.linalg.norm(np.nan_to_num(velocity), axis=-1)
    unit = np.nan_to_num(velocity) / np.maximum(size, 1e-30)[..., None]
    n = _mirrored(part.astype(np.float32), g, w)
    d = [_mirrored((unit[..., a] * part).astype(np.float32), g, w, a) for a in range(3)]
    box = tuple(slice(w, w + k) for k in part.shape)
    angle = np.full(part.shape, np.inf)
    spread = 2 * (w // 2) + 1
    for ax in range(3):
        across = [spread if a != ax else 1 for a in range(3)]
        flat = [ndimage.uniform_filter(a, across, mode="constant") for a in (n, *d)]
        # mean over the w cells up to here, and over the w cells from the next one on
        lo = [ndimage.uniform_filter1d(a, w, axis=ax, origin=(w - 1) // 2 if w % 2 else w // 2 - 1, mode="constant") for a in flat]
        hi = [np.roll(a, -w, axis=ax) for a in lo]
        ok = (lo[0] > 0.2) & (hi[0] > 0.2) & (n > 0) & (np.roll(n, -1, axis=ax) > 0)
        a, b = np.stack(lo[1:], -1), np.stack(hi[1:], -1)
        la, lb = np.linalg.norm(a, axis=-1), np.linalg.norm(b, axis=-1)
        # each side must flow in one direction, and the two towards each other
        ok &= (la > 0.6 * lo[0]) & (lb > 0.6 * hi[0])
        a, b = a / np.maximum(la, 1e-30)[..., None], b / np.maximum(lb, 1e-30)[..., None]
        between = np.degrees(np.arccos(np.clip((a * b).sum(-1), -1, 1)))
        ok &= (a[..., ax] - b[..., ax] > 0.75 * np.linalg.norm(a - b, axis=-1)) & (a[..., ax] > 0) & (b[..., ax] < 0)       # across this pair of cells, not a neighbouring one
        meet = np.where(ok, 180.0 - between, np.inf)
        meet[meet > ndimage.minimum_filter1d(meet, 2 * w + 1, axis=ax, mode="nearest") + 1e-3] = np.inf       # next to the line the averages take in cells of the other side
        angle = np.minimum(angle, np.minimum(meet, np.roll(meet, 1, axis=ax))[box])
    return np.where(part & (angle <= largest_angle), angle, np.nan)


class Trap(NamedTuple):
    at: tuple               # m, middle of the region
    time: float             # s, when it closes
    cells: int


def air_traps(part, fill_time, g: Spacing, origin=(0.0, 0.0, 0.0), *, size=None) -> list[Trap]:
    """Places that fill later than everything around them: the melt closes them in from all sides, and the air has to get out through a vent there. Last one first.
    size: cells around to compare with, by default the wall thickness."""
    part = np.asarray(part, bool)
    w = 2 * int(size or max(1, round(float(np.median(cells_across(part, g)[part]))))) + 1
    t = np.where(part & np.isfinite(fill_time), fill_time, -np.inf)
    top = part & np.isfinite(t) & (t >= ndimage.maximum_filter(t, w, mode="nearest"))
    label, n = ndimage.label(ndimage.binary_dilation(top, iterations=max(1, w // 4)) & part, np.ones((3, 3, 3)))
    out = []
    for i, where in enumerate(ndimage.find_objects(label)):
        m = (label[where] == i + 1) & top[where]
        ijk = np.argwhere(m).mean(0) + [s.start for s in where]
        out.append(Trap(tuple(float(o + (x + 0.5) * h) for o, x, h in zip(origin, ijk, g[:3])), float(t[where][m].max()), int(m.sum())))
    return sorted(out, key=lambda a: -a.time)


def sealed(cavity, part, gate, t_freeze) -> float | None:
    """When the last path through melt between the gate and the part closes; None if one is still open at the end. t_freeze: nan where a cell is still melt. What solidifies first along the way
    decides, as a rule the thinnest place of the gate or runner, not the cells where the melt comes in."""
    t = np.where(np.isfinite(t_freeze), t_freeze, np.inf)
    times = np.unique(t[cavity])

    def joined(at):
        label, _ = ndimage.label(cavity & (t > at))
        both = np.intersect1d(label[part & (label > 0)], label[gate & (label > 0)])
        return len(both) > 0
    times = times[np.isfinite(times)]
    if not len(times) or joined(times[-1]):
        return None
    lo, hi = -1, len(times) - 1                                     # open just after times[lo], closed after times[hi]
    while hi - lo > 1:
        m = (lo + hi) // 2
        lo, hi = (m, hi) if joined(times[m]) else (lo, m)
    return float(times[hi])


def _through(part, g: Spacing):
    """Thickness in m at every cell, and the axis along which it is measured: the shortest straight run. Where walls meet, every straight run may lead along one of them, up a corner for example;
    there the thickness is that of the largest ball that fits in near by, and the axis is -1."""
    meet, ball = _junctions(part, g)
    runs = np.stack([np.where(part, _run(part, g, ax) * h, np.inf) for ax, h in enumerate(g[:3])])
    along = meet & (runs.min(0) > 1.25 * (ball + 0.5 * min(g[:3])))             # not at the free edge of a wall, where the run is across it and exact
    return np.where(along, ball, runs.min(0)), np.where(along, -1, runs.argmin(0))


def _junctions(part, g: Spacing):
    """Cells where walls meet, and the diameter of the largest ball that fits into the part near them."""
    from .shape import _walls, inscribed
    normal, length, meet = _walls(part, g)
    if not meet.any():
        return meet, np.zeros(part.shape)
    wall = part & normal.any(0)
    reach = 0.75 * float(np.median(length.min(0)[wall])) if wall.any() else 0.0
    w = [int(np.ceil(reach / h)) for h in g[:3]]
    depth = np.where(part, inscribed(part, g), 0.0)
    return meet, 2 * ndimage.maximum_filter(depth, [2 * k + 1 for k in w], mode="nearest") - 0.5 * min(g[:3])


def thickness(part, g: Spacing) -> np.ndarray:
    """m: the shortest of the straight runs through every cell along x, y and z, and where walls meet the largest ball that fits in."""
    part = np.asarray(part, bool)
    return np.where(part, _through(part, g)[0], 0.0)


def _run(part, g, ax):
    """Number of cells in the straight run along ax through every cell, doubled at a symmetry plane."""
    p = np.moveaxis(part, ax, -1)
    edge = np.diff(np.pad(p, [(0, 0), (0, 0), (1, 1)]).astype(np.int8), axis=-1)
    start, end = np.argwhere(edge == 1), np.argwhere(edge == -1)
    n = end[:, 2] - start[:, 2]
    n = np.where((start[:, 2] == 0) & g.sym[2 * ax], 2 * n, n)
    n = np.where((end[:, 2] == p.shape[2]) & g.sym[2 * ax + 1], 2 * n, n)
    key = np.cumsum(edge[..., :-1] == 1).reshape(p.shape) - 1
    return np.moveaxis(np.where(p, n[np.clip(key, 0, None)], 0), -1, ax)


def missing_depth(part, void, g: Spacing) -> np.ndarray:
    """m, per cell: the volume that is missing in the line through the wall at that place, as a depth; where walls meet, the missing share of the volume near by times the thickness. It shows as a void inside,
    as a sink mark of at most this depth on the surface, or as something in between; which of them depends on how stiff the skin is."""
    part = np.asarray(part, bool)
    thick, axis = _through(part, g)
    thick = np.where(part, thick, 0.0)
    empty = np.where(part, np.nan_to_num(void), 0.0)
    out = np.zeros(part.shape)
    for ax, h in enumerate(g[:3]):
        p, v = np.moveaxis(part, ax, -1), np.moveaxis(empty, ax, -1)
        edge = np.diff(np.pad(p, [(0, 0), (0, 0), (1, 0)]).astype(np.int8), axis=-1)
        key = np.cumsum(edge == 1).reshape(p.shape) * p
        total = np.bincount(key.ravel(), v.ravel()) * h
        total[0] = 0.0
        out = np.where(part & (axis == ax), np.moveaxis(total[key], -1, ax), out)
    meet = part & (axis < 0)
    if meet.any():
        w = [max(1, int(round(0.5 * float(np.median(thick[meet])) / h))) for h in g[:3]]
        box = tuple(slice(max(w), max(w) + n) for n in part.shape)
        mean = [ndimage.uniform_filter(_mirrored(a.astype(float), g, max(w)), [2 * k + 1 for k in w], mode="constant")[box] for a in (empty, part)]
        out = np.where(meet, mean[0] / np.maximum(mean[1], 1e-12) * thick, out)
    return out


def apart(x, v, n, distance):
    """Indices of the n largest values at places that are apart from each other."""
    order, out = np.argsort(-v, kind="stable"), []
    while len(order) and len(out) < n:
        out.append(int(order[0]))
        order = order[((x[order] - x[order[0]]) ** 2).sum(1) > distance**2]
    return out


def peaks(a, g: Spacing, origin, n=3, least=0.0) -> list[tuple]:
    """(value, place in m) of the n highest values of a field, apart from each other by at least a twentieth of the part. Only those above `least`."""
    ijk = np.argwhere(np.isfinite(a) & (np.nan_to_num(a, nan=-np.inf) > least))
    if not len(ijk):
        return []
    x, v = np.asarray(origin) + (ijk + 0.5) * np.array(g[:3]), a[tuple(ijk.T)]
    size = float(np.linalg.norm(np.array(a.shape) * g[:3]))
    return [(float(v[i]), tuple(float(q) for q in x[i])) for i in apart(x, v, n, max(0.05 * size, 3 * max(g[:3])))]


class Weld(NamedTuple):
    low: tuple              # m, corners of the box around it
    high: tuple
    length: float           # m, the diagonal of that box
    angle: float            # degrees, mean meeting angle; 0 is head-on
    temperature: float      # mean of the two fronts when they met, in the unit of the field given


def welds(angle, temperature, g: Spacing, origin, n=6) -> list[Weld]:
    """The weld lines as places with their length, the longest first. angle: from weld_lines."""
    hit = np.isfinite(angle)
    label, count = ndimage.label(ndimage.binary_dilation(hit, np.ones((3, 3, 3))), np.ones((3, 3, 3)))
    out = []
    for i, where in enumerate(ndimage.find_objects(label)):
        m = hit[where] & (label[where] == i + 1)
        ijk = np.argwhere(m) + [s.start for s in where]
        lo, hi = (np.asarray(origin) + q * np.array(g[:3]) for q in (ijk.min(0), ijk.max(0) + 1))
        out.append(Weld(tuple(map(float, lo)), tuple(map(float, hi)), float(np.linalg.norm(hi - lo)), float(angle[where][m].mean()), float(np.nanmean(temperature[where][m]))))
    return sorted(out, key=lambda w: -w.length)[:n]


def lacking(packed: PackResult, g: Spacing, v_set, give=0.0) -> np.ndarray:
    """The void with what cells that are still melt at ejection will lack: they set outside the mould, without pressure, so their mass fills only part of their place. It becomes a void or a sink mark like
    that of a cell that solidified without pressure in the mould; without it, they would seem to pull the solid around them together. v_set: m3/kg without pressure when the plastic sets."""
    melt = np.isfinite(packed.T) & ~np.isfinite(packed.p_freeze) & (packed.mass > 0)
    full = packed.mass * v_set / (g.vol * (1.0 + give * np.maximum(packed.p, 0.0)))
    return np.where(melt, np.clip(1.0 - full, 0.0, 1.0), packed.void)

"""Writes fan.stl: the rotor of an axial fan, 120 mm in diameter, with nine twisted blades in a ring, a hub with a boss for a brass bush, and three pin gates. Only numpy.

The part is described by its distance function; unions with a smooth minimum give the fillets. The surface is found with surface nets and then moved onto the
zero of the function. Made up for this example, not the drawing of a product."""
import argparse
from pathlib import Path

import numpy as np

from moldsolve.shape import write_stl

BLADES, RADIUS, HUB, TOP = 9, 60.0, 20.0, 22.0                  # mm; the hub is open below, its closed end is at TOP
GATES = [(12.0 * np.cos(a), 12.0 * np.sin(a)) for a in np.radians([90, 210, 330])]


def union(a, b, k):
    """Minimum with a fillet of radius about k."""
    h = np.clip(0.5 + 0.5 * (b - a) / k, 0, 1)
    return b + (a - b) * h - k * h * (1 - h)


def rectangle(u, v, a, b, r):
    """Distance to a rectangle of half sizes a, b with corners of radius r."""
    p, q = np.abs(u) - a + r, np.abs(v) - b + r
    return np.hypot(np.maximum(p, 0), np.maximum(q, 0)) + np.minimum(np.maximum(p, q), 0) - r


def tube(r, z, inner, outer, low, high, edge=0.4):
    return rectangle(r - (inner + outer) / 2, z - (low + high) / 2, (outer - inner) / 2, (high - low) / 2, edge)


def blade(x, y, z, turn):
    """Distance to the blade nearest in angle, or to its neighbour for turn = -1 or 1."""
    r, t = np.hypot(x, y), np.arctan2(y, x)
    f = np.clip((r - HUB) / (RADIUS - HUB), 0, 1)               # 0 at the hub, 1 at the ring
    pitch, chord, sweep = np.radians(52 - 25 * f), 19 + 12 * f, np.radians(26) * f**1.5
    step = 2 * np.pi / BLADES
    a = r * ((t - sweep + step / 2) % step - step / 2 + turn * step)        # along the circumference, from the middle of the blade
    h = z - 11.0
    s, n = a * np.cos(pitch) + h * np.sin(pitch), -a * np.sin(pitch) + h * np.cos(pitch)
    n = n + 0.09 * chord * ((2 * s / chord) ** 2 - 1 / 3)       # camber
    return rectangle(s, n, chord / 2, 1.0, 0.95)


def fan(x, y, z, d=0.01):
    """Distance to the surface in mm, negative inside."""
    r, b = np.hypot(x, y), np.inf
    for turn in (-1, 0, 1):
        v = blade(x, y, z, turn)
        slope = np.sqrt(sum((blade(x + d * i, y + d * j, z + d * k, turn) - blade(x - d * i, y - d * j, z - d * k, turn)) ** 2 for i, j, k in np.eye(3))) / (2 * d)
        b = np.minimum(b, v / np.clip(slope, 0.7, 2.0))         # a twisted sheet stretches the distance
    b = np.maximum(np.maximum(b, (HUB - 1.0) - r), r - (RADIUS - 1.0))       # from inside the wall of the hub to inside the ring
    outer = rectangle(r, z, HUB, TOP, 3.0)                       # the hub is a cup: one rounded cylinder minus another
    inner = rectangle(r, z, HUB - 2.0, TOP - 2.2, 1.4)
    hub = np.maximum(np.maximum(outer, -inner), -z)
    out = union(hub, b, 1.2)
    out = union(out, tube(r, z, RADIUS - 2.0, RADIUS, 2.5, 19.5, 0.9), 1.2)
    out = union(out, np.maximum(tube(r, z, -6.6, 6.6, 6.0, TOP - 0.5), 4.4 - r), 1.0)        # boss; the bush fills its hole
    out = np.maximum(out, 4.4 - r)                                                            # and goes through the top
    for gx, gy in GATES:
        out = union(out, tube(np.hypot(x - gx, y - gy), z, -1.3, 1.3, TOP - 1.0, TOP + 2.5, 0.05), 0.3)
    return out


def surface(f, low, high, h):
    """Closed triangles (n, 3, 3) of f = 0: one point in every cell of the lattice that the surface crosses, one square for every edge that it crosses."""
    axes = [np.arange(a, b + h, h) for a, b in zip(low, high)]
    v = np.stack([f(axes[0][:, None], axes[1][None], np.full((1, 1), z)) for z in axes[2]], axis=-1)
    inside = v < 0
    corners = np.array([[i, j, k] for i in (0, 1) for j in (0, 1) for k in (0, 1)])
    shape = tuple(n - 1 for n in v.shape)
    cut = lambda c: inside[tuple(slice(a, a + n) for a, n in zip(c, shape))]
    count = sum(cut(c).astype(np.int8) for c in corners)
    cells = np.argwhere((count > 0) & (count < 8))
    number = np.full(shape, -1)
    number[tuple(cells.T)] = np.arange(len(cells))
    total, weight = np.zeros((len(cells), 3)), np.zeros(len(cells))
    for a in corners:
        for axis in np.flatnonzero(a == 0):
            b = a + np.eye(3, dtype=int)[axis]
            va, vb = v[tuple((cells + a).T)], v[tuple((cells + b).T)]
            crossed = (va < 0) != (vb < 0)
            s = np.where(crossed, va / np.where(crossed, va - vb, 1), 0)
            total += crossed[:, None] * (a + s[:, None] * (b - a))
            weight += crossed
    points = np.array(low) + h * (cells + total / weight[:, None])
    for _ in range(4):                                          # onto the surface
        d = 1e-3
        value = f(*points.T)
        g = np.stack([(f(*(points + d * e).T) - f(*(points - d * e).T)) / (2 * d) for e in np.eye(3)], axis=1)
        move = -value[:, None] * g / np.maximum((g**2).sum(axis=1), 0.25)[:, None]
        points += np.clip(move, -0.3 * h, 0.3 * h)
    triangles = []
    for axis in range(3):
        e, p, q = np.eye(3, dtype=int)[axis], np.eye(3, dtype=int)[(axis + 1) % 3], np.eye(3, dtype=int)[(axis + 2) % 3]
        a = inside[tuple(slice(0, n - 1) if i == axis else slice(None) for i, n in enumerate(v.shape))]
        b = inside[tuple(slice(1, n) if i == axis else slice(None) for i, n in enumerate(v.shape))]
        edges = np.argwhere(a != b)
        leaves = a[tuple(edges.T)]                              # from inside to outside: the normal points along the edge
        square = np.stack([number[tuple((edges - c).T)] for c in (p + q, q, 0 * p, p)], axis=1)
        square[~leaves] = square[~leaves][:, ::-1]
        triangles += [square[:, [0, 1, 2]], square[:, [0, 2, 3]]]
    return points, np.concatenate(triangles)


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--h", type=float, default=0.6, help="size of the triangles, mm")
    h = a.parse_args().h
    points, triangles = surface(fan, (-62, -62, -2), (62, 62, 27), h)
    write_stl(Path(__file__).with_name("fan.stl"), points[triangles] * 1e-3)
    print(f"fan.stl: {len(triangles)} triangles")

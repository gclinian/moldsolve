"""Filling of a part: creeping flow behind the melt front, volume-of-fluid front, energy equation. The new core's version of moldsolve.reference.fill3d.

A cell takes part in the flow once it is full, and stays full. What a step pushes beyond a full cell goes to neighbours that still have room, with its heat,
so the injected volume is conserved to rounding error.

Melt enters through open gates: groups of cells that are held at one common pressure, like the end of a nozzle or manifold. The flow rate is prescribed;
because the equations are linear for a given viscosity, the pressure that belongs to it follows by scaling. Above the pressure limit of the machine the pressure is
held instead and the flow falls. With a runner network (feed.py) every gate has its own pressure, flow and temperature, and all this refers to the nozzle.
"""
import math
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np
import warp as wp

from . import fibre
from . import grid as gridmod
from .crystal import Crystals, Kinetics, capacity, thicken
from .device import Device
from .feed import CLOSE, PASSES, PORT
from .heat import Conduction, Content
from .law import Law
from .rheo import Wall, conduct, heating, layers, per_kelvin, rates, touch, viscosities
from .stokes import AB, AD, AF, AV, AV3, AVF, FULL, HELD, PART, V8, Flow, Grid, div_at, has, nbr, total

F, D = wp.float32, wp.float64
V3 = wp.vec3f
A8, AI = wp.array(dtype=V8), wp.array(dtype=int)
IS_FULL = 1.0 - 1e-3    # wider than the tolerance of the flow solver; what is missing is topped up from the front in the next step
SWEEPS = 4
SOURCE = HELD | PORT      # gate cells: full of the melt that comes in


@wp.func
def low_flux(g: Grid, x: AV, c: int, ax: int) -> D:
    """Volume per time through the low face, relative to the volume of a cell."""
    return x[c][ax] * wp.vec3d(g.rx, g.ry, g.rz)[ax]


def front_blocks(num, h, sym=(False,) * 6):
    """Thin cells fill together: groups of cells as long as the longest cell side, or None if the cells are about cubic. Filled one by one, layers of thin cells would need a step each, and
    the front would break up. A group does not reach through a wall. A direction with a single cell between planes of symmetry does not count.
    Returns start and member (the cells of each group), then first and next (the neighbours of each group), and the largest number of cells of a group in one direction."""
    flat = [num.shape[ax] == 1 and sym[2 * ax] and sym[2 * ax + 1] for ax in range(3)]
    size = [1 if f else max(1, round(max(b for b, g in zip(h, flat) if not g) / a)) for a, f in zip(h, flat)]
    if max(size) == 1:
        return None
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    inside, i, j = num.kind == gridmod.CAVITY, [], []
    for ax, b in enumerate(size):
        q = num.near[2 * ax + 1]
        a = np.flatnonzero(inside & inside[q] & (q > 0) & ((num.cell[:, ax] + 1) % b != 0))
        i.append(a), j.append(q[a])
    i, j = np.concatenate(i), np.concatenate(j)
    label = connected_components(coo_matrix((np.ones(len(i)), (i, j)), shape=(num.n,) * 2), directed=False)[1]
    member = np.argsort(label, kind="stable")
    member = member[inside[member]]
    start = np.flatnonzero(np.r_[True, np.diff(label[member]) != 0, True])
    group = np.full(num.n, -1, np.int32)
    group[member] = np.repeat(np.arange(len(start) - 1), np.diff(start))
    a, b = [], []
    for q in num.near:
        i = np.flatnonzero((group >= 0) & (group[q] >= 0) & (q > 0) & (group[q] != group))
        a.append(group[i]), b.append(group[q[i]])
    m = len(start) - 1
    pairs = np.unique(np.concatenate(a).astype(np.int64) * m + np.concatenate(b))
    first = np.searchsorted(pairs, np.arange(m + 1, dtype=np.int64) * m)
    return start.astype(np.int32), member.astype(np.int32), first.astype(np.int32), (pairs % m).astype(np.int32), max(size)


@wp.func
def at_front(st: AB, c: int) -> bool:
    return has(st[c], 1) and not has(st[c], 2) and not has(st[c], 4)


@wp.kernel(enable_backward=False)
def level(o: int, start: AI, member: AI, st: AB, f: AD, T: AF):
    """Share the melt evenly among the front cells of a group. What the fast layers have too much goes to the slow ones with its heat, as in a fountain flow."""
    b = o + wp.tid()
    n, v = D(0.0), D(0.0)
    for i in range(start[b], start[b + 1]):
        c = member[i]
        if at_front(st, c):
            n += D(1.0)
            v += f[c]
    if n < D(2.0) or v <= D(0.0):
        return
    v = v / n
    more, heat = D(0.0), D(0.0)
    for i in range(start[b], start[b + 1]):
        c = member[i]
        if at_front(st, c) and f[c] > v:
            more += f[c] - v
            heat += (f[c] - v) * D(T[c])
    if more <= D(0.0):
        return
    for i in range(start[b], start[b + 1]):
        c = member[i]
        if at_front(st, c):
            if f[c] < v:
                T[c] = F((f[c] * D(T[c]) + (v - f[c]) * heat / more) / v)
            f[c] = v


@wp.kernel(enable_backward=False)
def inflow(o: int, g: Grid, st: AB, x: AV, into: AD):
    c = o + wp.tid()
    a = D(0.0)
    if at_front(st, c):
        a = -div_at(g, x, c)
    into[c] = a


@wp.kernel(enable_backward=False)
def level_rate(o: int, start: AI, member: AI, st: AB, into: AD):
    b = o + wp.tid()
    n, v = D(0.0), D(0.0)
    for i in range(start[b], start[b + 1]):
        if at_front(st, member[i]):
            n += D(1.0)
            v += into[member[i]]
    for i in range(start[b], start[b + 1]):
        if at_front(st, member[i]):
            into[member[i]] = v / n


@wp.kernel(enable_backward=False)
def measure(o: int, n: int, size: int, g: Grid, st: AB, x: AV, grouped: int, into: AD, out: A8):
    """Block j: volume rate out of the held cells; largest filling rate of a front cell; largest outflow of a cell."""
    j = o + wp.tid()
    q, a, b = D(0.0), D(0.0), D(0.0)
    for c in range(j * size, wp.min((j + 1) * size, n)):
        s = st[c]
        if has(s, 1):
            d = div_at(g, x, c)
            if has(s, SOURCE):
                q += d * g.vol
            elif not has(s, 2):
                if grouped != 0:
                    d = -into[c]
                a = wp.max(a, -d)
            out_ = D(0.0)
            for ax in range(3):
                out_ += wp.max(-low_flux(g, x, c, ax), D(0.0)) + wp.max(low_flux(g, x, nbr(g, c, 2 * ax + 1), ax), D(0.0))
            b = wp.max(b, out_)
    out[j] = V8(q, a, b, D(0.0), D(0.0), D(0.0), D(0.0), D(0.0))


@wp.kernel(enable_backward=False)
def total_q_max(o: int, n: int, size: int, a: A8, out: A8):
    j = o + wp.tid()
    s = V8()
    for i in range(j * size, wp.min((j + 1) * size, n)):
        s[0] += a[i][0]
        s[1] = wp.max(s[1], a[i][1])
        s[2] = wp.max(s[2], a[i][2])
    out[j] = s


@wp.kernel(enable_backward=False)
def scale(o: int, par: AD, x: AV, held: AD):
    c = o + wp.tid()
    x[c] = x[c] * par[0]
    held[c] = held[c] * par[0]


@wp.kernel(enable_backward=False)
def give(o: int, g: Grid, st: AB, x: AV, f: AD, par: AD, share: AD):
    """Share of its outflow that a cell can really give: not more than it holds. par[1] = length of the substep."""
    c = o + wp.tid()
    s = D(0.0)
    if has(st[c], 1):
        out = D(0.0)
        for ax in range(3):
            out += wp.max(-low_flux(g, x, c, ax), D(0.0)) + wp.max(low_flux(g, x, nbr(g, c, 2 * ax + 1), ax), D(0.0))
        s = D(1.0)
        if not has(st[c], SOURCE) and out * par[1] > wp.max(f[c], D(0.0)):
            s = wp.max(f[c], D(0.0)) / (out * par[1])
    share[c] = s


@wp.kernel(enable_backward=False)
def transport(o: int, g: Grid, st: AB, x: AV, f: AD, T: AF, shift: AV3, share: AD, par: AD, T_in: AF, fn: AD, Tn: AF):
    """Upwind step for the volume of melt and its heat. shift: see rheo.layers."""
    c = o + wp.tid()
    if not has(st[c], 1):
        fn[c] = D(0.0)
        Tn[c] = T[c]
        return
    if has(st[c], SOURCE):
        fn[c] = D(1.0)
        Tn[c] = T_in[c]
        return
    v, e = D(f[c]), D(0.0)                          # heat relative to T[c]
    for ax in range(3):
        for side in range(2):
            q = nbr(g, c, 2 * ax + side)
            fl = D(0.0)                         # inflow
            if side == 0:
                fl = low_flux(g, x, c, ax) * par[1]
            else:
                fl = -low_flux(g, x, q, ax) * par[1]
            if fl > D(0.0):
                fl = fl * share[q]
                e += fl * D(T[q] + shift[q][ax] - T[c])
            else:
                fl = fl * share[c]
                e += fl * D(shift[c][ax])
            v += fl
    fn[c] = v
    t = F(T[c])
    if v > D(1e-9):
        t = T[c] + F(e / v)
    Tn[c] = t


@wp.func
def room(st: AB, f: AD, c: int) -> D:
    if has(st[c], 1) and not has(st[c], 2) and not has(st[c], 4):
        return wp.max(D(1.0) - f[c], D(0.0))
    return D(0.0)


@wp.kernel(enable_backward=False)
def offer(o: int, g: Grid, st: AB, f: AD, per: AF):
    """Surplus of a cell divided by the room of all its neighbours."""
    c = o + wp.tid()
    s = F(0.0)
    if f[c] > D(1.0) and has(st[c], 1):
        t = D(0.0)
        for side in range(6):
            t += room(st, f, nbr(g, c, side))
        if t > D(0.0):
            s = F((f[c] - D(1.0)) / t)
    per[c] = s


@wp.kernel(enable_backward=False)
def accept(o: int, g: Grid, st: AB, f: AD, T: AF, per: AF, fn: AD, Tn: AF):
    c = o + wp.tid()
    r = room(st, f, c)
    got, heat = D(0.0), D(0.0)
    if r > D(0.0):
        for side in range(6):
            q = nbr(g, c, side)
            a = r * D(per[q])
            got += a
            heat += a * D(T[q] - T[c])
    lost = D(0.0)
    if per[c] > F(0.0):                         # exactly what the neighbours took
        for side in range(6):
            lost += room(st, f, nbr(g, c, side)) * D(per[c])
    fn[c] = f[c] + got - lost
    t = F(T[c])
    if got > D(0.0):
        t = T[c] + F(heat / (f[c] + got))
    Tn[c] = t


@wp.kernel(enable_backward=False)
def gather(o: int, start: AI, member: AI, st: AB, f: AD, T: AF, have: wp.array(dtype=wp.vec3d)):
    """Of a group: surplus, room, and temperature of the surplus."""
    b = o + wp.tid()
    s, r, t = D(0.0), D(0.0), D(0.0)
    for i in range(start[b], start[b + 1]):
        c = member[i]
        r += room(st, f, c)
        if has(st[c], 1) and f[c] > D(1.0):
            s += f[c] - D(1.0)
            t += (f[c] - D(1.0)) * D(T[c])
    have[b] = wp.vec3d(s, r, t / wp.max(s, D(1e-300)))


@wp.kernel(enable_backward=False)
def offer_all(o: int, first: AI, next_: AI, have: wp.array(dtype=wp.vec3d), per: AD):
    """Surplus of a group divided by the room of all its neighbours."""
    b = o + wp.tid()
    r = D(0.0)
    if have[b][0] > D(0.0):
        for i in range(first[b], first[b + 1]):
            r += have[next_[i]][1]
    per[b] = D(0.0)
    if r > D(0.0):
        per[b] = have[b][0] / r


@wp.kernel(enable_backward=False)
def accept_all(o: int, start: AI, member: AI, first: AI, next_: AI, st: AB, have: wp.array(dtype=wp.vec3d), per: AD, f: AD, T: AF):
    b = o + wp.tid()
    got, heat, lost = D(0.0), D(0.0), D(0.0)
    for i in range(first[b], first[b + 1]):
        q = next_[i]
        got += per[q]                               # per room of this group
        heat += per[q] * have[q][2]
        lost += have[q][1] * per[b]
    if lost <= D(0.0) and (got <= D(0.0) or have[b][1] <= D(0.0)):
        return
    lost = lost / wp.max(have[b][0], D(1e-300))
    for i in range(start[b], start[b + 1]):
        c = member[i]
        if has(st[c], 1) and f[c] > D(1.0):
            f[c] = f[c] - (f[c] - D(1.0)) * lost
        elif got > D(0.0):
            a = got * room(st, f, c)
            if a > D(0.0):
                T[c] = T[c] + F(a / (f[c] + a) * (heat / got - D(T[c])))
                f[c] = f[c] + a


@wp.kernel(enable_backward=False)
def balance(o: int, n: int, size: int, st: AB, f: AD, T: AF, out: A8):
    """What is left over in full places, the room at the front, what full cells lack, and the stock of front cells; volume and temperatures."""
    j = o + wp.tid()
    s = V8()
    for c in range(j * size, wp.min((j + 1) * size, n)):
        if has(st[c], 1):
            v = f[c]
            s[6] += v
            if v > D(1.0):
                s[0] += v - D(1.0)
                s[1] += (v - D(1.0)) * D(T[c])
            if has(st[c], 2) or has(st[c], 4):
                if v < D(1.0):
                    s[3] += D(1.0) - v
            elif v > D(0.0):
                if v < D(1.0):
                    s[2] += D(1.0) - v
                if v < D(IS_FULL):
                    s[4] += v
                    s[5] += v * D(T[c])
    out[j] = s


@wp.kernel(enable_backward=False)
def settle(o: int, st: AB, sums: A8, f: AD, T: AF):
    """The melt is incompressible: surplus without a free neighbour shows up at the front, and a full cell that drew on the front is topped up from there."""
    c = o + wp.tid()
    if not has(st[c], 1):
        return
    s = sums[0]
    v, t = D(f[c]), F(T[c])
    full = has(st[c], 2) or has(st[c], 4)
    moved = wp.min(s[0], s[2])
    if v > D(1.0):
        v = v - (v - D(1.0)) * moved / wp.max(s[0], D(1e-300))
    elif not full and v > D(0.0) and moved > D(0.0):
        a = (D(1.0) - v) * moved / s[2]
        t = t + F(a / (v + a) * (s[1] / s[0] - D(t)))
        v = v + a
    lack = wp.min(s[3], s[4])
    if full and f[c] < D(1.0) and lack > D(0.0):
        a = (D(1.0) - f[c]) * lack / s[3]
        t = t + F(a / (v + a) * (s[5] / s[4] - D(t)))
        v = v + a
    elif not full and f[c] > D(0.0) and f[c] < D(IS_FULL) and lack > D(0.0):
        v = v - f[c] * lack / s[4]
    f[c] = v
    T[c] = t


@wp.kernel(enable_backward=False)
def work(o: int, g: Grid, st: AB, E: AVF, H: AV3, eta: AF, src: AF):
    c = o + wp.tid()
    s = F(0.0)
    if has(st[c], 2):
        s = heating(g, E, H, eta, c)
    src[c] = s


@wp.kernel(enable_backward=False)
def close_up(o: int, g: Grid, st: AB, f: AD, t: AD, x: AV, T: AF, when: AF, speed: AV3, front: AF, stn: AB):
    """Cells that have become full join the flow, if a neighbour is already part of it: a loose drop could move freely, and the equations would have no
    unique solution. Keeps the time, the velocity and the temperature of the melt that filled them."""
    c = o + wp.tid()
    s = int(st[c])
    tied = False
    for side in range(6):
        if (int(st[nbr(g, c, side)]) & 6) != 0:
            tied = True
    if (s & 1) != 0 and (s & 6) == 0 and f[c] >= D(IS_FULL) and tied:
        s = s | 2
        when[c] = F(t[0])
        front[c] = T[c]
        v = V3()
        for ax in range(3):
            v[ax] = F(0.5) * F(x[c][ax] + x[nbr(g, c, 2 * ax + 1)][ax])
        speed[c] = v
    stn[c] = wp.uint8(s)


@wp.kernel(enable_backward=False)
def watch(o: int, n: int, size: int, g: Grid, st: AB, f: AD, T: AF, E: AVF, H: AV3, peak: wp.array(dtype=wp.vec2f), out: A8):
    """Largest temperature, minus the smallest, largest shear rate and shear stress. peak: the last two for every cell, over the whole filling."""
    j = o + wp.tid()
    s = V8(D(-1e30), D(-1e30), D(0.0), D(0.0), D(0.0), D(0.0), D(0.0), D(0.0))
    for c in range(j * size, wp.min((j + 1) * size, n)):
        if has(st[c], 1) and f[c] > D(1e-6):
            s[0] = wp.max(s[0], D(T[c]))
            s[1] = wp.max(s[1], -D(T[c]))
        if has(st[c], 2):
            a, b = F(0.0), F(0.0)
            for k in range(3):
                r = wp.abs(E[c][k])
                a = wp.max(a, r)
                b = wp.max(b, r * H[c][k])
            peak[c] = wp.vec2f(wp.max(peak[c][0], a), wp.max(peak[c][1], b))
            s[2] = wp.max(s[2], D(a))
            s[3] = wp.max(s[3], D(b))
    out[j] = s


@wp.kernel(enable_backward=False)
def push(o: int, n: int, size: int, st: AB, x: AV, held: AD, top: AB, area: D, out: A8):
    """Force with which the pressure opens the mould: over the topmost cell of every column along z."""
    j = o + wp.tid()
    s = D(0.0)
    for c in range(j * size, wp.min((j + 1) * size, n)):
        if top[c] != wp.uint8(0):
            if has(st[c], 4):
                s += held[c]
            elif has(st[c], 2):
                s += wp.max(x[c][3], D(0.0))
    out[j] = V8(s * area, D(0.0), D(0.0), D(0.0), D(0.0), D(0.0), D(0.0), D(0.0))


@wp.kernel(enable_backward=False)
def total_max(o: int, n: int, size: int, a: A8, out: A8):
    j = o + wp.tid()
    s = V8(a[j * size])
    for i in range(j * size + 1, wp.min((j + 1) * size, n)):
        for k in range(8):
            s[k] = wp.max(s[k], a[i][k])
    out[j] = s


@dataclass
class Filled:
    num: Any
    f: np.ndarray                   # all fields per numbered cell: num.unpack gives them on the box
    T: np.ndarray
    p: np.ndarray
    fill_time: np.ndarray
    speed: np.ndarray               # m/s, of the melt when it filled the cell
    T_front: np.ndarray             # K, of the melt when it filled the cell
    peak_rate: np.ndarray           # 1/s, largest shear rate during filling
    peak_stress: np.ndarray         # Pa, largest shear stress during filling
    history: dict = field(default_factory=dict)
    status: str = "ok"


def topmost(num):
    """1 for the cells that have no other cell of the part above them in z: what the pressure pushes the mould open with."""
    part = num.index > 0
    above = np.cumsum(part[:, :, ::-1], 2)[:, :, ::-1]          # cells from here to the top
    return num.pack((part & (above == 1)).astype(np.uint8))


def entries(part, gate, walls, h):
    """Bits (as in Numbering.walls) of the faces through which the melt comes into a gate: those on the far side from the part. They are no wall, so nothing cools there."""
    rest, inner = np.pad(part & ~gate, 1), (slice(1, -1),) * 3
    area = [h[1] * h[2], h[0] * h[2], h[0] * h[1]]
    contact = [(gate & np.roll(rest, -1 if k % 2 else 1, k // 2)[inner]).sum() * area[k // 2] for k in range(6)]
    outer = [bool((walls[gate] >> k & 1).any()) for k in range(6)]
    bits = 0
    for k in range(6):
        if contact[k] > 0 and contact[k] > 0.99 * max(contact) and contact[k ^ 1] == 0 and outer[k ^ 1]:
            bits |= 1 << (k ^ 1)
    return bits


@wp.kernel(enable_backward=False)
def capacities(o: int, t: Content, T: AF, rho: F, rc: AF):
    c = o + wp.tid()
    rc[c] = rho * per_kelvin(t.cp, T[c])


@wp.kernel(enable_backward=False)
def sensible(o: int, k: Kinetics, T: AF, melt: AF, rho: F, rc: AF):
    c = o + wp.tid()
    rc[c] = rho * capacity(k, T[c], F(1.0) - melt[c])


class Filling:
    """One part and its melt. gates: list of masks over the box; gate i is open at time t if open_gates(t)[i]. k: value or function of the temperature (K), or a pair, see `crystals`.
    rhocp: of the melt as it comes in. cp: function of the temperature, if the heat capacity is to change with it. h_wall: contact in W/m^2/K, or rows [pressure (Pa), contact].
    crystals: crystal.Crystallisation; then cp and k may also be pairs, for the melt and for the plastic that has crystallised as far as it can.
    fibres: fibre.Fibres; then self.A holds their orientation. They do not act back on the flow."""

    def __init__(self, part, gates, sym, h, law: Law | Callable, *, T_melt, T_wall, k, rhocp, h_wall, cp=None, crystals=None, fibres=None, device=None, num=None, levels=None):
        dev = self.dev = device or Device()
        self.num = num = num or gridmod.number(part, sym)
        self.levels = levels or gridmod.levels(num, h, smallest=30)
        n, z = num.n, dev.zeros
        self.H, self.H2, self.E = z(n, V3), z(n, V3), z(n, wp.vec4f)
        self.Hf = z(n, V3) if crystals else self.H
        fl = self.flow = Flow(dev, num, self.levels, h, H=self.Hf)
        g, st, run = fl.g, fl.state, dev.run
        self.law, self.T_melt, self.rhocp = law(dev) if callable(law) else law, float(T_melt), float(rhocp)
        self.gates = [num.pack(np.asarray(a, bool)) for a in gates]
        w = self.wall = Wall()
        walls, part = num.walls.copy(), num.index > 0
        for a, mask in zip(gates, self.gates):
            walls[mask] &= np.uint8(255 - entries(part, np.asarray(a, bool), num.unpack(num.walls), h))
        w.bits, w.T, w.h, w.k, w.core = dev.array(walls, wp.uint8), z(n, F), 0.0, 0.0, float(T_melt)
        film = np.array(h_wall, float) if np.ndim(h_wall) else np.array([[0.0, h_wall]], float)
        w.h, w.film = float(film[:, 1].max()), z(n if len(film) > 1 else 1, F)
        w.film.fill_(w.h)
        films = [dev.array(a.astype(np.float32), F) for a in film.T] if len(film) > 1 else None
        kT = np.array([np.broadcast_to(np.asarray(a(np.arange(200.0, 802.0)) if callable(a) else a, np.float32), 602) for a in (k if isinstance(k, tuple) else (k, k))])
        even = np.ptp(kT) == 0
        w.k, w.kc = float(kT.max()), z(1 if even else n, F)
        w.kc.fill_(w.k)
        kT = None if even else [dev.array(a, F) for a in kT]
        self.T_wall, self.inserts = T_wall, None                     # insert.Inserts, if the owner sets it
        self.f, self.f2, self.give = z(n), z(n), z(n)
        self.T, self.T2, self.src, self.share, self.when = z(n, F), z(n, F), z(n, F), z(n, F), z(n, F)
        self.T.fill_(self.T_melt), self.when.fill_(math.nan)
        self.inlet_T, self.feed = z(n, F), None                     # temperature of the melt that comes in at the gates; feed.Feed, if they hang on runners
        self.inlet_T.fill_(self.T_melt)
        self.speed, self.st2 = z(n, V3), z(n, wp.uint8)
        self.front, self.peak = z(n, F), z(n, wp.vec2f)
        self.front.fill_(math.nan)
        self.top = dev.array(topmost(num), wp.uint8)
        self.gain, self.Tp, self.shift = z(n, F), z(n, F), z(n, V3)
        cps = tuple(f if f is None or callable(f) else (lambda T, f=float(f): np.full(np.shape(T), f)) for f in (cp if isinstance(cp, tuple) else (cp, cp)))
        cp = self.cp = cps[0]
        self.crystals = Crystals(dev, n, crystals, *cps) if crystals else None
        self.rc, self.low = z(n, F), 1.0 if cp is None else float(np.min(cp(np.arange(200.0, 802.0))) / cp(np.array([float(T_melt)]))[0])
        self.rc.fill_(self.rhocp)
        self.par, self.time, self.none = z(2), z(1), z(1, F)
        self.fibres = fibre.make(dev, fibres) if fibres else None
        self.A, self.A2, self.span = (z(n, fibre.V6), z(n, fibre.V6), z(1)) if fibres else (None,) * 3
        if fibres:
            given = np.asarray(fibres.inlet, np.float32)
            self.inlet = dev.array(num.pack(given) if given.ndim > 1 else np.tile(given, (n, 1)), fibre.V6)
        hv = V3(*fl.h)
        parts = [[z(m, V8) for m in fl.sizes] for _ in range(4)]

        def reduce(p, kernel, args, join):
            dev.blocks(kernel, n, fl.block, args, [p[0]])
            for a, b, m in zip(p, p[1:], fl.sizes):
                dev.blocks(join, m, fl.block, [a], [b])
            return p[-1]

        def update(keep):
            def f():
                run(layers, n, [g, st, FULL, w, self.T, hv], [self.gain, self.Tp, self.shift])
                run(rates, n, [g, st, fl.factor, fl.x], [self.E])
                run(viscosities, n, [g, st, self.law, w, self.T, self.Tp, fl.x, self.E, self.H, hv, keep], [fl.eta, self.H2])
                dev.copy(self.H, self.H2)
                if crystals:
                    run(thicken, n, [self.crystals.law, g, st, self.crystals.melt, self.H], [fl.eta, self.Hf])
            return dev.program(f)

        groups = front_blocks(num, h, sym)
        deep = groups[-1] if groups else 1
        if groups:
            m = len(groups[0]) - 1
            *groups, first, next_ = [dev.array(a, int) for a in groups[:-1]]
            have, per = z(m, wp.vec3d), z(m)

        def advance():
            """One substep."""
            f, T = (self.f, self.f2), (self.T, self.T2)
            even = lambda f, T: groups and run(level, m, [*groups, st], [f, T])
            run(give, n, [g, st, fl.x, f[0], self.par], [self.give])
            run(transport, n, [g, st, fl.x, f[0], T[0], self.shift, self.give, self.par, self.inlet_T], [f[1], T[1]])
            if fibres:
                run(fibre.carry, n, [g, st, fl.x, f[0], self.give, self.par, self.inlet, self.A], [self.A2])
            even(f[1], T[1])
            for _ in range(SWEEPS if groups else 0):
                run(gather, m, [*groups, st, f[1], T[1]], [have])
                run(offer_all, m, [first, next_, have], [per])
                run(accept_all, m, [*groups, first, next_, st, have, per], [f[1], T[1]])
            for _ in range(0 if groups else SWEEPS):
                f, T = f[::-1], T[::-1]
                run(offer, n, [g, st, f[0]], [self.share])
                run(accept, n, [g, st, f[0], T[0], self.share], [f[1], T[1]])
            f, T = f[::-1], T[::-1]
            even(f[0], T[0])
            s = reduce(parts[1], balance, [st, f[0], T[0]], total)
            run(settle, n, [st, s], [f[0], T[0]])
            if f[0] is not self.f:
                dev.copy(self.f, f[0]), dev.copy(self.T, T[0])
            if fibres:
                run(fibre.inherit, n, [g, st, self.f, self.A2], [self.A])

        self.update, self.advance = update(0.0), dev.program(advance)
        self.turn = dev.program(lambda: run(fibre.turn, n, [g, st, w.bits, self.fibres, fl.x, self.span], [self.A])) if fibres else None

        def measured():
            if groups:
                run(inflow, n, [g, st, fl.x], [self.give])
                run(level_rate, m, [*groups, st], [self.give])
            reduce(parts[0], measure, [g, st, fl.x, int(bool(groups)), self.give], total_q_max)
        self.measure = dev.program(measured)
        self.volume = dev.program(lambda: reduce(parts[1], balance, [st, self.f, self.T], total))
        def look():
            reduce(parts[2], watch, [g, st, self.f, self.T, self.E, self.H, self.peak], total_max)
            reduce(parts[3], push, [st, fl.x, fl.held, self.top, fl.h[0] * fl.h[1]], total)
        self.watch = dev.program(look)
        self.scale = dev.program(lambda: run(scale, n, [self.par], [fl.x, fl.held]))
        def refresh(x):
            """Contact and conductivity as they follow from pressure and temperature."""
            if films:
                run(touch, n, [*films, x], [w.film])
            if kT:
                run(conduct, n, [*kT, self.crystals.melt if crystals else self.none, self.T], [w.kc])
        self.refresh = refresh

        def heat():
            refresh(fl.x)
            run(layers, n, [g, st, FULL, w, self.T, hv], [self.gain, self.Tp, self.shift])
            run(work, n, [g, st, self.E, self.H, fl.eta], [self.src])
            if crystals:
                run(sensible, n, [self.crystals.law, self.T, self.crystals.melt, self.rhocp / float(cp(np.array([self.T_melt]))[0])], [self.rc])
            elif self.conduction.content.on:
                run(capacities, n, [self.conduction.content, self.T, self.rhocp / float(cp(np.array([self.T_melt]))[0])], [self.rc])
        self.conduction = Conduction(fl, w, self.gain, self.rc, self.T, self.src, FULL, cp, self.crystals)
        self.heat = dev.program(heat)

        def close():
            for _ in range(deep):                   # a group joins as a whole, also where it is several cells deep
                run(close_up, n, [g, st, self.f, self.time, fl.x, self.T], [self.when, self.speed, self.front, self.st2])
                dev.copy(st, self.st2)
        self.close = dev.program(close)
        self.parts = parts

    def set_wall(self, t):
        T = self.T_wall(t) if callable(self.T_wall) else self.T_wall
        if self.inserts:
            T = self.inserts.over(self.num.pack(T) if np.ndim(T) == 3 else T)
        if np.ndim(T):
            self.wall.T.assign(np.asarray(self.num.pack(T) if np.ndim(T) == 3 else T, np.float32))
        else:
            self.wall.T.fill_(float(T))

    def warm_inserts(self, dt):
        """After the heat conduction of a step."""
        if self.inserts:
            self.inserts.exchange(dt, self.gain.numpy(), self.T.numpy(), self.wall.T.numpy())

    def open(self, which, pressure):
        """Cells of the open gates are held at the pressure. They and the cells next to them, where the flow begins, count as full of fresh melt."""
        st, f, T, held = self.flow.state.numpy().copy(), self.f.numpy().copy(), self.T.numpy().copy(), np.zeros(self.num.n)
        was = st & HELD > 0
        now = np.zeros(self.num.n, bool)
        for a, o in zip(self.gates, which):
            now |= a & bool(o)
        st[was & ~now] = PART | FULL
        st[now] = PART | HELD
        near = self.num.near[:, now].ravel()
        first = np.zeros_like(now)
        first[near] = True
        first &= (st & PART > 0) & (st & (FULL | HELD) == 0)
        st[first] |= FULL
        new = now | first
        added = float((1 - f[new]).sum()) * self.flow.vol
        f[new], T[new], held[now] = 1.0, self.T_melt, pressure
        when = self.when.numpy().copy()
        when[new & np.isnan(when)] = self.time.numpy()[0]
        if self.fibres:
            A = self.A.numpy().copy()
            A[new] = self.inlet.numpy()[new]
            self.A.assign(A)
        self.flow.state.assign(st), self.f.assign(f), self.T.assign(T), self.flow.held.assign(held), self.when.assign(when)
        return added

    def run(self, flow_rate, *, open_gates=None, p_limit=math.inf, stop_fraction=0.995, picard=1, tol=1e-3, drop=0.03, most=0.1, maxiter=60, cfl=1.0, max_steps=100000, progress=None, switch=None, hold=None) -> Filled:
        """flow_rate: m^3/s, a value or a function of (time, filled fraction). open_gates(time, fraction): for every gate, whether its valve is open. switch(time, fraction, p_gate) -> True
        is the switch-over: filling ends there, or with hold(time since then) goes on under that pressure until the part is full. With runners flow rate, limit, p_gate and hold are those at the
        nozzle, and the time counts from the moment the melt leaves it."""
        fl, num, vol, feed = self.flow, self.num, self.flow.vol, self.feed
        cav = num.kind == gridmod.CAVITY
        n_cav = int(cav.sum())
        rate = flow_rate if callable(flow_rate) else lambda t, x: flow_rate
        gates_at = open_gates or (lambda t, x: [True] * len(self.gates))
        fl.state.assign(np.where(cav, PART, 0).astype(np.uint8))
        self.t_switch = None
        which, t, status = list(gates_at(0.0, 0.0)), 0.0, "ok"
        self.set_wall(0.0)
        injected = 0.0 if feed else self.open(which, 1e6)
        p_gate = 1e6
        rows = {k: [] for k in ("t", "fraction", "p_gate", "flow", "volume_error", "krylov", "residual", "substeps", "T_min", "T_max", "rate_max", "stress_max", "opening_force", "failed")}
        frac = injected / (n_cav * vol)
        begun = False
        for step in range(max_steps):
            fresh = not begun
            if feed:
                was, added = feed.which, feed.open(gates_at(t, frac))
                injected, fresh = injected + added, feed.which != was
            elif list(gates_at(t, frac)) != which:
                which = list(gates_at(t, frac))
                injected += self.open(which, p_gate)
            Q = rate(t, frac)
            krylov, failed = 0, 0
            push = None if self.t_switch is None else hold(t - self.t_switch)
            if feed and not any(feed.which):                        # the melt is still on its way through the runners
                feed.aim(Q, p_limit, push)
                dt, p_gate, now = feed.net.limit(), feed.net.P, feed.enters()
                if not math.isfinite(dt) or now < 0.02 * Q:
                    status = "short shot"
                    break
                feed.note(t)                                        # a step is as long as the melt needs for a piece of a runner: the pressure belongs to its beginning
                began = t
                feed.advance(dt)
                t += dt
                self.time.assign([t])
                self.set_wall(t)
                hot = feed.net.T[feed.net.f > 0]
                for key, val in zip(rows, (began, frac, p_gate, now, 0.0, 0, 0.0, 0, hot.min(), hot.max(), 0.0, 0.0, 0.0, 0)):
                    rows[key].append(float(val))
                if switch and self.t_switch is None and switch(t, frac, p_gate):
                    self.t_switch = t
                    if hold is None:
                        break
                continue
            for i in range(12 if fresh else PASSES if feed else picard):
                self.update()
                if feed:
                    feed.aim(Q, p_limit, push)
                if feed and not fresh and feed.idle(Q):             # every cavity that is open is full; the melt is on its way to another one
                    it, res, fastest, outflow, a, now, miss = 0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0
                    p_gate = feed.net.P
                    break
                it, res = fl.solve(tol=tol, maxiter=maxiter, fresh=not begun and i == 0, drop=0.0 if feed and fresh else drop, most=min(most, 0.03) if feed else most)        # where a gate has just opened, the last solution says nothing
                krylov, failed = krylov + it, failed + (not fl.ok)
                self.measure()
                q0, fastest, outflow = self.parts[0][-1].numpy()[0][:3]
                if feed:
                    a, now, miss = feed.match()
                else:
                    a = Q / q0 if q0 > 0 else math.nan
                    a = min(a, p_limit / p_gate) if push is None else push / p_gate
                if not math.isfinite(a) or a <= 0:
                    status = "diverged"
                    break
                self.par.assign([a, 0.0])
                self.scale()
                if feed:
                    p_gate = feed.net.P
                else:
                    p_gate, now = p_gate * a, q0 * a
                fastest, outflow = fastest * a, outflow * a
                if feed and miss < CLOSE and i >= (3 if fresh else 0):
                    break
            begun = True
            if status != "ok":
                break
            enters = feed.enters() if feed else now
            if enters < 0.02 * Q:               # held at the limit, the melt has all but stopped
                status = "short shot"
                break
            dt = min(cfl / fastest if fastest > 0 else math.inf, (n_cav * vol - frac * n_cav * vol) / now if now > 0 else math.inf)
            if feed:
                dt = min(dt, feed.net.limit())
            n_sub = max(1, math.ceil(dt * outflow / 0.9))
            self.par.assign([1.0, dt / n_sub])
            for _ in range(n_sub):
                self.advance()
            if self.fibres:
                self.span.assign([dt])
                self.turn()
            if feed:
                feed.advance(dt)
                feed.note(t + dt)
            self.heat()
            self.set_wall(t + dt)
            self.conduction.step(dt, self.rhocp * self.low)
            self.warm_inserts(dt)
            t += dt
            injected += now * dt
            self.time.assign([t])
            self.close()
            self.volume(), self.watch()
            held_volume = float(self.parts[1][-1].numpy()[0][6]) * vol
            frac = held_volume / (n_cav * vol)
            if feed and feed.seen is None and frac >= 0.95:
                feed.keep()
            T_max, T_min, r_max, s_max = self.parts[2][-1].numpy()[0][:4]
            for key, val in zip(rows, (t, frac, p_gate, enters, held_volume / injected - 1, krylov, res, n_sub, -T_min, T_max, r_max, s_max, float(self.parts[3][-1].numpy()[0][0]), failed)):
                rows[key].append(float(val))
            if not math.isfinite(held_volume) or not math.isfinite(T_max):
                status = "diverged"
                break
            if progress and step % 20 == 0:
                progress(step, {k: v[-1] for k, v in rows.items()})
            if frac >= stop_fraction:
                break
            if switch and self.t_switch is None and switch(t, frac, p_gate):
                self.t_switch = t
                if hold is None:
                    break
        self.p_gate = p_gate
        p = fl.x.numpy()[:, 3].copy()
        held = fl.state.numpy() & HELD > 0
        p[held] = p_gate
        if feed:
            fl.S.zero_(), fl.q.zero_()
            feed.rate_max = feed.net.rate_max.copy()
            if feed.seen is None:
                feed.keep()
        return Filled(num, self.f.numpy().copy(), self.T.numpy().copy(), p, self.when.numpy().copy(), self.speed.numpy().copy(), self.front.numpy().copy(), *self.peak.numpy().T.copy(), {k: np.asarray(v) for k, v in rows.items()}, status)

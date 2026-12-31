"""Heat conduction in the mould over repeated moulding cycles, with cooling channels, coupled to the solidifying part.

One rectilinear grid covers mould and cavity: the cells of the cavity grid in the middle, growing cells towards the outside.
In every cycle the part appears at melt temperature, gives its heat to the steel, and is taken out; the mould then stays open.
The field that repeats from cycle to cycle is found by correcting the start field with the steady state of the cycle average,
which removes the slow warming-up of the mould in a few cycles instead of dozens.

    rho cp dT/dt = div(k grad T) ,  film coefficients to the coolant and to the air, contact conductance between part and steel

Each implicit step is solved by conjugate gradients with one multigrid cycle. It smooths along whole grid lines in all three directions,
because stretched cells couple strongly along one direction only, and point smoothing stalls there.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

from .flow3d import PRE, Level, Spacing, _apply_level, _finest, _hierarchy, _plan, _prolong, _restrict

STEEL, PART, OUTSIDE = 0, 1, -1     # cell kinds; 2, 3, ... are the coolant circuits


class Channel(NamedTuple):
    """Straight round cooling channel along `axis` through the whole mould. centre: the two other coordinates, in axis order."""

    axis: int
    centre: tuple
    diameter: float
    h: float            # W/m^2/K, film coefficient
    T: float            # K


@dataclass
class Mould:
    edges: tuple        # cell edges along x, y, z, in the coordinates of the part
    kind: np.ndarray    # STEEL, PART or 2 + index of the channel
    core: tuple         # slices that cut the cavity grid out of the mould grid
    channels: tuple
    film: np.ndarray    # film coefficient per channel, corrected for the area of the staircase wall
    k: float
    rhocp: float
    h_air: tuple        # x-, x+, y-, y+, z-, z+
    T_air: float
    sym: tuple

    @property
    def volume(self):
        d = [np.diff(e) for e in self.edges]
        return d[0][:, None, None] * d[1][None, :, None] * d[2][None, None, :]


def pipe_film(flow_rate, diameter, *, k, nu, Pr):
    """Film coefficient of turbulent flow in a smooth pipe (Gnielinski, with Petukhov's friction factor; 3000 < Re < 5e6)."""
    Re = 4 * flow_rate / (math.pi * diameter * nu)
    if not 3000 < Re < 5e6:
        raise ValueError(f"Re = {Re:.0f} is outside the range of the correlation: laminar or transitional channels need another film coefficient")
    f = (0.79 * math.log(Re) - 1.64) ** -2
    return (f / 8) * (Re - 1000) * Pr / (1 + 12.7 * math.sqrt(f / 8) * (Pr ** (2 / 3) - 1)) * k / diameter


def graded(edges, lo, hi, ratio=1.25, largest=np.inf):
    """Extend uniform cell edges to `lo` and `hi` with cells that grow by at most `ratio`."""
    def outward(length, h):
        if length < 1e-9 * h:
            return np.zeros(0)
        d = []
        while sum(d) < length:
            d.append(min((d[-1] if d else h) * ratio, largest))
        return np.cumsum(np.array(d) * (length / sum(d)))

    edges = np.asarray(edges, float)
    a, b = outward(edges[0] - lo, edges[1] - edges[0]), outward(hi - edges[-1], edges[-1] - edges[-2])
    return np.concatenate([edges[0] - a[::-1], edges, edges[-1] + b])


def build(part, g: Spacing, origin, box, channels=(), *, k, rhocp, h_air=0.0, T_air=300.0, ratio=1.25, largest=np.inf) -> Mould:
    """part: bool cavity (with runner) on the grid g, whose first corner lies at `origin`. box: (x0, x1, y0, y1, z0, z1) of the mould block.
    On a symmetry plane of g the block must end at the plane. h_air: one value, or one per outer face."""
    part = np.asarray(part, bool)
    edges = []
    for ax in range(3):
        e = origin[ax] + g[ax] * np.arange(part.shape[ax] + 1)
        lo, hi = box[2 * ax], box[2 * ax + 1]
        for side, end, wall in ((2 * ax, lo, e[0]), (2 * ax + 1, hi, e[-1])):
            if g.sym[side] and abs(end - wall) > 1e-9 * g[ax]:
                raise ValueError("the mould block must end at the symmetry plane")
        edges.append(graded(e, lo, hi, ratio, largest))
    start = [int(np.argmin(np.abs(e - o))) for e, o in zip(edges, origin)]
    core = tuple(slice(s, s + n) for s, n in zip(start, part.shape))
    kind = np.full([len(e) - 1 for e in edges], STEEL)
    kind[core][part] = PART
    mid = [0.5 * (e[1:] + e[:-1]) for e in edges]
    film = []
    for i, c in enumerate(channels):
        a, b = [ax for ax in range(3) if ax != c.axis]
        A, B = np.meshgrid(mid[a], mid[b], indexing="ij")
        inside = np.hypot(A - c.centre[0], B - c.centre[1]) < 0.5 * c.diameter
        if not inside.any():
            raise ValueError(f"channel {i} contains no cell centre: use smaller cells (`largest`)")
        where = np.broadcast_to(np.expand_dims(inside, c.axis), kind.shape)
        if (kind[where] != STEEL).any():
            raise ValueError(f"channel {i} runs into the cavity or another channel")
        kind[where] = 2 + i
        # A staircase circle has more wall than a round one. Compare both perimeters inside the block.
        p = np.pad(inside, 1)
        da, db = np.diff(edges[a]), np.diff(edges[b])
        stairs = ((p[1:, 1:-1] ^ p[:-1, 1:-1])[1:-1] * db).sum() + ((p[1:-1, 1:] ^ p[1:-1, :-1])[:, 1:-1] * da[:, None]).sum()
        t = np.linspace(0, 2 * np.pi, 3600, endpoint=False)
        x, y = c.centre[0] + 0.5 * c.diameter * np.cos(t), c.centre[1] + 0.5 * c.diameter * np.sin(t)
        arc = np.pi * c.diameter * ((x > edges[a][0]) & (x < edges[a][-1]) & (y > edges[b][0]) & (y < edges[b][-1])).mean()
        film.append(c.h * arc / stairs)
    h_air = tuple(np.broadcast_to(np.asarray(h_air, float), 6) * ~np.array(g.sym))
    return Mould(tuple(edges), kind, core, tuple(channels), np.array(film), k, rhocp, h_air, T_air, tuple(g.sym))


class System(NamedTuple):
    """Conductances (W/K) of all faces, the cells with unknown temperature, heat capacities (J/K), and the pull of fixed temperatures (W)."""

    c: tuple
    active: jax.Array
    cap: jax.Array
    pull: jax.Array


def _system(m: Mould, *, k_part=None, rhocp_part=None, h_contact=None) -> System:
    """With part properties: mould closed on the part. Without: the cavity is empty and passes no heat."""
    d = [np.diff(e) for e in m.edges]
    closed = k_part is not None
    kind = np.pad(m.kind, 1, constant_values=OUTSIDE)
    active = (m.kind == STEEL) | (closed & (m.kind == PART))
    kcell = np.where(kind == PART, k_part or 1.0, m.k)
    T_fix = np.full(kind.shape, m.T_air)
    for i, ch in enumerate(m.channels):
        T_fix[kind == 2 + i] = ch.T
    act = np.pad(active, 1)
    pull, c = np.zeros(m.kind.shape), []
    for ax in range(3):
        cut = lambda a, lo, hi: a[tuple(slice(lo, hi) if i == ax else slice(1, -1) for i in range(3))]
        w = np.pad(d[ax], 1).reshape([-1 if i == ax else 1 for i in range(3)])
        half = np.where(act, 0.5 * w / kcell, 0.0)
        a, b = (cut(kind, None, -1), cut(kind, 1, None))
        R = cut(half, None, -1) + cut(half, 1, None)
        film = np.full(R.shape, np.inf)                         # W/m^2/K of the interface itself
        for i in range(len(m.channels)):
            film = np.where((a == 2 + i) | (b == 2 + i), m.film[i], film)
        film = np.where((a == PART) ^ (b == PART), h_contact if closed else 0.0, film)
        for side, end in ((2 * ax, 0), (2 * ax + 1, -1)):
            film[tuple(end if i == ax else slice(None) for i in range(3))] = m.h_air[side]
        area = np.ones(1)
        for o in (i for i in range(3) if i != ax):
            area = area * d[o].reshape([-1 if i == o else 1 for i in range(3)])
        live = cut(act, None, -1) | cut(act, 1, None)
        with np.errstate(divide="ignore"):
            C = np.where(live & (film > 0), area / (R + 1.0 / film), 0.0)
        c.append(C)
        lo, hi = cut(act, None, -1), cut(act, 1, None)
        q = C * np.where(lo & ~hi, cut(T_fix, 1, None), np.where(hi & ~lo, cut(T_fix, None, -1), 0.0))
        n = q.shape[ax]
        pull += np.where(active, np.take(q * (hi & ~lo), range(n - 1), ax) + np.take(q * (lo & ~hi), range(1, n), ax), 0.0)
    cap = np.where(active, m.volume * np.where(m.kind == PART, rhocp_part or 0.0, m.rhocp), 0.0)
    return System(tuple(jnp.asarray(a) for a in c), jnp.asarray(active), jnp.asarray(cap), jnp.asarray(pull))


def _lines(L: Level):
    """Tridiagonal systems along x, y and z of one level. Lines of 1 or 2 cells are padded with empty rows, because the GPU solver needs 3."""
    d, out = jnp.where(L.diag > 0, L.diag, 1.0), []
    for ax, c in enumerate((L.cx, L.cy, L.cz)):
        n = c.shape[ax]
        out.append(tuple(_three(jnp.moveaxis(a, ax, -1), fill) for a, fill in ((-lax.slice_in_dim(c, 0, n - 1, axis=ax), 0), (d, 1), (-lax.slice_in_dim(c, 1, n, axis=ax), 0))))
    return out


def _three(a, fill=0):
    return jnp.pad(a, ((0, 0), (0, 0), (0, max(0, 3 - a.shape[-1]))), constant_values=fill)


def _line_cycle(levels, lines, plan, r, k=0):
    """Symmetric V-cycle: line solves along x, y, z before, and z, y, x after the coarse-grid correction."""
    grids, coarse_inv = levels
    if k == len(plan):
        return (coarse_inv @ r.ravel()).reshape(r.shape)
    L, ok = grids[k], grids[k].diag > 0

    def solve(r, ax):
        a, d, b = lines[k][ax]
        return jnp.moveaxis(lax.linalg.tridiagonal_solve(a, d, b, _three(jnp.moveaxis(r, ax, -1))[..., None])[..., : r.shape[ax], 0], -1, ax)

    x = solve(r, 0)
    for ax in (1, 2):
        x = x + solve(r - _apply_level(L, x), ax)
    rc = _restrict(jnp.where(ok, r - _apply_level(L, x), 0.0), plan[k])
    x = x + jnp.where(ok, _prolong(_line_cycle(levels, lines, plan, rc, k + 1), plan[k], r.shape), 0.0)
    for ax in (2, 1, 0):
        x = x + solve(r - _apply_level(L, x), ax)
    return x


@partial(jax.jit, static_argnames=("plan", "maxiter"))
def _solve(S: System, storage, b, x, plan, tol, per=None, maxiter=200):
    """(storage + K) x = b, starting from x. The multigrid cycle runs in single precision.
    Stops when the residual is below tol (W, 2-norm), or with `per` when no cell has |residual| / per above tol. With per = storage that is in kelvin,
    and no temperature is further off than tol, because (storage + K)^-1 storage never amplifies the largest value."""
    A = _finest(S.c, S.active, storage)
    top = jnp.max(A.diag)
    levels = _hierarchy(Level(*((a / top).astype(PRE) for a in A)), plan)
    lines = [_lines(L) for L in levels[0]]

    def P(r):
        big = jnp.maximum(jnp.max(jnp.abs(r)), 1e-300)
        return jnp.where(S.active, _line_cycle(levels, lines, plan, (r / big).astype(PRE)).astype(r.dtype) * (big / top), 0.0)

    size = jnp.linalg.norm if per is None else (lambda r: jnp.max(jnp.where(S.active, jnp.abs(r) / jnp.where(S.active, per, 1.0), 0.0)))
    x = jnp.where(S.active, x, 0.0)
    r = jnp.where(S.active, b - _apply_level(A, x), 0.0)
    z = P(r)

    def body(s):
        x, r, p, rz, i = s
        q = _apply_level(A, p)
        a = rz / jnp.vdot(p, q)
        x, r1 = x + a * p, r - a * q
        z = P(r1)
        rz1 = jnp.vdot(r1, z)
        return x, r1, z + jnp.vdot(r1 - r, z) / rz * p, rz1, i + 1

    x, r, _, _, n = lax.while_loop(lambda s: (size(s[1]) > tol) & (s[4] < maxiter), body, (x, r, z, jnp.vdot(r, z), 0))
    return x, n, size(r)


def _checked(S, storage, b, x, plan, tol, per=None):
    x, n, res = _solve(S, storage, b, x, plan, tol, per)
    if not float(res) <= float(tol):
        raise RuntimeError(f"heat conduction did not converge: residual {float(res):.2e} after {int(n)} iterations, wanted {float(tol):.2e} {'W' if per is None else 'K'}")
    return x, int(n)


def _mould_plan(m: Mould):
    return _plan(m.kind.shape, (1.0, 1.0, 1.0))             # halve all directions: the line solves take care of stretched cells


def steady(m: Mould, source=0.0, *, tol=1e-6):
    """Steady mould temperature (K) with the cavity empty and `source` (W per steel cell), e.g. the cycle average of the heat of the part."""
    S = _system(m)
    b = S.pull + jnp.where(S.active, source, 0.0)
    ref = m.channels[0].T if m.channels else m.T_air
    T, n = _checked(S, jnp.zeros(()), b, jnp.full(m.kind.shape, ref), _mould_plan(m), tol * jnp.linalg.norm(b))
    return np.where(np.asarray(S.active), np.asarray(T), np.nan), n


@jax.jit
def _contact(S: System, part, T, half_steel):
    """Heat flow (W) from the part into each steel cell, and the temperature of the steel surface seen by each part cell."""
    into, wall, weight = 0.0, 0.0, 0.0
    for ax in range(3):
        n = part.shape[ax]
        c = lax.slice_in_dim(S.c[ax], 1, n, axis=ax)
        lo, hi = (lambda a: lax.slice_in_dim(a, 0, n - 1, axis=ax)), (lambda a: lax.slice_in_dim(a, 1, n, axis=ax))
        pad = lambda a, l, h: jnp.pad(a, [(l, h) if i == ax else (0, 0) for i in range(3)])
        ps, sp_ = lo(part) & ~hi(part) & hi(S.active), hi(part) & ~lo(part) & lo(S.active)
        q = c * (lo(T) - hi(T))                                         # W, towards higher index
        into = into + pad(jnp.where(ps, q, 0.0), 1, 0) + pad(jnp.where(sp_, -q, 0.0), 0, 1)
        up, down = hi(T) + q * hi(half_steel[ax]), lo(T) - q * lo(half_steel[ax])   # surface = steel cell + flux * half its resistance
        wall = wall + pad(jnp.where(ps, c * up, 0.0), 0, 1) + pad(jnp.where(sp_, c * down, 0.0), 1, 0)
        weight = weight + pad(jnp.where(ps, c, 0.0), 0, 1) + pad(jnp.where(sp_, c, 0.0), 1, 0)
    return into, jnp.where(weight > 0, wall / jnp.where(weight > 0, weight, 1.0), 0.0)


@dataclass
class Cycle:
    T_start: np.ndarray         # K, mould when the melt arrives (nan in cavity and channels)
    T_mean: np.ndarray          # K, average over the cycle
    T_part: np.ndarray          # K, part at ejection, on the cavity grid
    times: np.ndarray           # s after the melt arrives
    wall: np.ndarray            # K, (times, *cavity grid): steel surface temperature seen by each cavity cell with a wall; elsewhere the mean
    heat_in: float              # J per cycle, from the part
    heat_out: float              # J per cycle, to coolant and air
    drift: list                 # K, largest change of the start field, per cycle
    iterations: int

    def wall_at(self, t):
        """Steel surface temperature on the cavity grid at time t (s after the melt arrives), for fill(T_wall=...) and pack(T_wall=...)."""
        t = min(max(t, self.times[0]), self.times[-1])
        i = min(max(int(np.searchsorted(self.times, t)), 1), len(self.times) - 1)
        w = (t - self.times[i - 1]) / (self.times[i] - self.times[i - 1])
        return jnp.asarray((1 - w) * self.wall[i - 1] + w * self.wall[i], float)


def _steps(length, dt0, growth, dt_max):
    out = []
    while sum(out) < length * (1 - 1e-12):
        out.append(min(dt0 * growth ** len(out), dt_max, length - sum(out)))
    return out


def run_cycles(m: Mould, *, T_part, k_part, rhocp_part, h_contact, t_closed, t_open, dt0=2e-3, growth=1.2, dt_max=0.5, max_cycles=20, tol=2e-3,
               accelerate=True, T_start=None, step_tol=1e-4, progress=None) -> Cycle:
    """Repeat cycles until the mould temperature at the start changes by less than `tol` kelvin.

    T_part: temperature of the melt when it touches the mould (value, or array on the cavity grid). t_closed: contact time, t_open: rest of the cycle.
    step_tol: allowed temperature error of a time step in kelvin, in every cell. Both must be small: a large steel block that drifts by only
    0.05 K per cycle can still take up or give off a tenth of the heat of a small part. Compare heat_in with heat_out.
    """
    closed, empty = _system(m, k_part=k_part, rhocp_part=rhocp_part, h_contact=h_contact), _system(m)
    plan, part = _mould_plan(m), jnp.asarray(m.kind == PART)
    d, half = [np.diff(e) for e in m.edges], []
    for ax in range(3):
        shape = [[-1 if i == a else 1 for i in range(3)] for a in range(3)]
        others = [a for a in range(3) if a != ax]
        half.append(jnp.asarray(0.5 * d[ax].reshape(shape[ax]) / m.k / (d[others[0]].reshape(shape[others[0]]) * d[others[1]].reshape(shape[others[1]])) * np.ones(m.kind.shape)))
    steel, total = empty.active, t_closed + t_open
    T = jnp.asarray(np.nan_to_num(steady(m)[0], nan=m.T_air) if T_start is None else np.nan_to_num(T_start, nan=m.T_air))
    part0 = np.full(m.kind.shape, 0.0)
    part0[m.core] = np.broadcast_to(np.asarray(T_part, float), part0[m.core].shape)
    part0 = jnp.asarray(part0)
    outflow = jax.jit(lambda S, T: jnp.where(S.active, (_finest(S.c, S.active).s * T - S.pull), 0.0).sum())
    drift, iterations = [], 0
    phases = ((closed, _steps(t_closed, dt0, growth, dt_max)), (empty, _steps(t_open, dt0, growth, dt_max)))
    for cycle in range(max_cycles):
        start, T = T, jnp.where(part, part0, T)
        got, mean, out, times, walls, t = 0.0, 0.0, 0.0, [0.0], [], 0.0
        into, w = _contact(closed, part, T, half)
        walls.append(np.asarray(w[m.core], np.float32))
        for S, steps in phases:
            for dt in steps:
                C = S.cap / dt
                T, n = _checked(S, C, C * T + S.pull, T, plan, step_tol, C)
                iterations += n
                mean, out, t = mean + dt * T, out + dt * float(outflow(S, T)), t + dt
                if S is closed:
                    into, w = _contact(S, part, T, half)
                    got = got + dt * into
                    times.append(t)
                    walls.append(np.asarray(w[m.core], np.float32))
            if S is closed:
                T_eject = np.asarray(T[m.core])
        mean = mean / total
        drift.append(float(jnp.max(jnp.where(steel, jnp.abs(T - start), 0.0))))
        if progress:
            progress(cycle, drift[-1])
        if drift[-1] < tol:
            break
        if accelerate and cycle < max_cycles - 1:
            # If this heat came in every cycle, the mean field would have to balance it. Solve for the difference only, so that it vanishes in the end.
            A = _finest(empty.c, steel, jnp.zeros(()))
            rest = jnp.where(steel, empty.pull + got / total - _apply_level(A, jnp.where(steel, mean, 0.0)), 0.0)
            change, n = _checked(empty, jnp.zeros(()), rest, jnp.zeros_like(rest), plan, 1e-3 * jnp.linalg.norm(rest))
            T, iterations = T + change, iterations + n
    else:
        raise RuntimeError(f"the mould temperature still changes by {drift[-1]:.2g} K per cycle after {max_cycles} cycles; the limit is {tol:g} K")
    show = lambda a: np.where(np.asarray(steel), np.asarray(a), np.nan)
    walls = np.array(walls)
    walls = np.where(walls > 0, walls, np.array([w[w > 0].mean() for w in walls], np.float32)[:, None, None, None])
    return Cycle(show(start), show(mean), T_eject, np.array(times), walls, float(got.sum()), out, drift, iterations)

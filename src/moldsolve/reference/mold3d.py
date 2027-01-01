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

from ..mould import PART, STEEL, Mould, faces, time_steps
from .flow3d import PRE, Level, _apply_level, _finest, _hierarchy, _plan, _prolong, _restrict

class System(NamedTuple):
    """Conductances (W/K) of all faces, the cells with unknown temperature, heat capacities (J/K), and the pull of fixed temperatures (W)."""

    c: tuple
    active: jax.Array
    cap: jax.Array
    pull: jax.Array


def _system(m: Mould, **part) -> System:
    c, active, cap, pull = faces(m, **part)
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
    phases = ((closed, time_steps(t_closed, dt0, growth, dt_max)), (empty, time_steps(t_open, dt0, growth, dt_max)))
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

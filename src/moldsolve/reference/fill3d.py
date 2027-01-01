"""Filling of a 3-D cavity: quasi-steady creeping flow, volume-of-fluid front, energy equation.

A cell is solved for once it is full, and stays full. The volume that a time step pushes beyond a full cell is passed on
to neighbours that still have room, together with its heat, so the injected volume is conserved to rounding error.

The front is resolved equally in all directions. Where cells are much finer in one direction (many layers across a thin wall), the layers
that together are as thick as the coarsest cell side fill as one block. Layer by layer, a front that the grid cannot resolve breaks up into
loose sheets of melt, which move about freely and spoil both the time step and the linear solver.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import partial
from typing import Any, Callable, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

from ..grid import Spacing
from .flow3d import Vel, _lo_hi, shear_rate, solve_stokes

FULL = 1.0 - 1e-3   # wider than the tolerance of the flow solver; what is missing is topped up from the front in the next step
GATE_ETA = 1e-2     # The gate cells are a volume source. At full viscosity their expansion would add a false stress that grows as the grid is refined.


def front_blocks(cavity, g: Spacing):
    """Number of the block of every cell, or None if the cells are about cubic. A block never reaches through a wall."""
    size = [max(1, round(max(g[:3]) / h)) for h in g[:3]]
    if max(size) == 1:
        return None
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    cavity = np.asarray(cavity)
    number = np.arange(cavity.size).reshape(cavity.shape)
    ends = []
    for ax, b in enumerate(size):
        lo, hi = [np.moveaxis(a, ax, 0)[s] for a in (number,) for s in (slice(None, -1), slice(1, None))]
        both = np.moveaxis(cavity, ax, 0)[:-1] & np.moveaxis(cavity, ax, 0)[1:]
        same = np.arange(1, cavity.shape[ax]) % b != 0
        both = both & same[:, None, None]
        ends.append((lo[both], hi[both]))
    i, j = (np.concatenate(e) for e in zip(*ends))
    return jnp.asarray(connected_components(coo_matrix((np.ones(len(i)), (i, j)), shape=(cavity.size,) * 2), directed=False)[1].reshape(cavity.shape))


def _block_mean(blocks, weight, a):
    """Mean of a over the cells of the same block, with the given weights (0 or 1)."""
    total = lambda x: jax.ops.segment_sum(x.ravel(), blocks.ravel(), num_segments=blocks.size)
    return (total(weight * a) / jnp.maximum(total(weight * jnp.ones(a.shape)), 1.0))[blocks]


def level_blocks(blocks, front, f, T):
    """Share the melt evenly among the front cells of each block. What the fast layers have too much goes to the slow ones, with its heat,
    like in a fountain flow."""
    mean = _block_mean(blocks, front, f)
    extra, lack = jnp.where(front, jnp.maximum(f - mean, 0.0), 0.0), jnp.where(front, jnp.maximum(mean - f, 0.0), 0.0)
    T_extra = _block_mean(blocks, front, extra * T) / jnp.maximum(_block_mean(blocks, front, extra), 1e-300)
    return jnp.where(front, mean, f), jnp.where(lack > 0, (f * T + lack * T_extra) / jnp.where(lack > 0, mean, 1.0), T)


def spread_surplus(cavity, full, f, T, sweeps=6):
    """Move volume above 1 into neighbours that are not full, in proportion to their free volume; heat goes with it."""
    def neighbours(a):
        out = []
        for ax in range(3):
            lo, hi = _lo_hi(a, ax)
            n = lo.shape[ax]
            out += [lax.slice_in_dim(lo, 0, n - 1, axis=ax), lax.slice_in_dim(hi, 1, n, axis=ax)]
        return out

    def sweep(_, s):
        f, T = s
        room = jnp.where(cavity & ~full, jnp.maximum(1.0 - f, 0.0), 0.0)
        total = sum(neighbours(room))
        extra = jnp.where(total > 0, jnp.maximum(f - 1.0, 0.0), 0.0)
        share = jnp.where(total > 0, extra / jnp.where(total > 0, total, 1.0), 0.0)
        got = room * sum(neighbours(share))
        heat = room * sum(neighbours(share * T))
        f1 = f - extra + got
        return f1, jnp.where(got > 0, (f * T + heat) / jnp.where(got > 0, f + got, 1.0), T)

    f, T = lax.fori_loop(0, sweeps, sweep, (f, T))
    # What is still left sits in cells without a free neighbour. The melt is incompressible, so it shows up at the front: share it out there.
    room = jnp.where(cavity & ~full & (f > 0), jnp.maximum(1.0 - f, 0.0), 0.0)
    extra = jnp.maximum(f - 1.0, 0.0)
    rest, space = extra.sum(), room.sum()
    moved = jnp.minimum(rest, space)
    got = room * (moved / jnp.maximum(space, 1e-300))
    T = jnp.where(got > 0, (f * T + got * (extra * T).sum() / jnp.maximum(rest, 1e-300)) / jnp.where(got > 0, f + got, 1.0), T)
    f = f - extra * (moved / jnp.maximum(rest, 1e-300)) + got
    # The other way round: a full cell that drew on a front cell with too little melt is topped up from the front.
    lack, stock = jnp.where(full, jnp.maximum(1.0 - f, 0.0), 0.0), jnp.where(cavity & ~full & (f < FULL), f, 0.0)
    need, have = lack.sum(), stock.sum()
    moved = jnp.minimum(need, have)
    got = lack * (moved / jnp.maximum(need, 1e-300))
    T = jnp.where(got > 0, (f * T + got * (stock * T).sum() / jnp.maximum(have, 1e-300)) / jnp.where(got > 0, f + got, 1.0), T)
    return f + got - stock * (moved / jnp.maximum(have, 1e-300)), T


@dataclass
class FillResult:
    f: np.ndarray                 # filled fraction
    T: np.ndarray
    p: np.ndarray
    fill_time: np.ndarray         # s, when each cell became full (nan if it did not)
    history: dict[str, np.ndarray] = field(default_factory=dict)
    status: str = "ok"


def wall_temperature(T_wall, t):
    """T_wall is a value, an array on the cavity grid, or a function of time that returns either (e.g. mold3d.Cycle.wall_at)."""
    return T_wall(t) if callable(T_wall) else T_wall


def conduct(cavity, full, T, dt, T_wall, h_wall, k, rhocp, g: Spacing):
    """Implicit conduction, one sweep per direction. Only full cells exchange heat; wall faces use the half-cell resistance in series with 1/h_wall."""
    m = full

    def face(ax, h):
        (m0, m1), (c0, c1) = _lo_hi(m, ax), _lo_hi(cavity, ax)
        inner = jnp.where(m0 & m1, k / h, 0.0)
        U = 1.0 / (0.5 * h / k + 1.0 / h_wall)
        wall_lo = jnp.where(~c0 & m1, U, 0.0)   # wall on the low side of the high cell
        wall_hi = jnp.where(m0 & ~c1, U, 0.0)
        n = inner.shape[ax]
        if g.sym[2 * ax]:
            wall_lo = wall_lo.at[(slice(None),) * ax + (0,)].set(0.0)
        if g.sym[2 * ax + 1]:
            wall_hi = wall_hi.at[(slice(None),) * ax + (-1,)].set(0.0)
        lo, hi = lambda a: lax.slice_in_dim(a, 0, n - 1, axis=ax), lambda a: lax.slice_in_dim(a, 1, n, axis=ax)
        return inner, lo, hi, lo(wall_lo) + hi(wall_hi)

    for ax, h in enumerate(g[:3]):              # one implicit sweep per direction
        inner, lo, hi, wall = face(ax, h)
        r = dt / (rhocp * h)                    # scalar or one value per cell
        a = jnp.moveaxis(-r * lo(inner), ax, -1)
        c = jnp.moveaxis(-r * hi(inner), ax, -1)
        d = jnp.moveaxis(1.0 + r * (lo(inner) + hi(inner) + wall), ax, -1)
        b = jnp.moveaxis(T + r * wall * T_wall, ax, -1)
        T = jnp.moveaxis(lax.linalg.tridiagonal_solve(a, d, c, b[..., None])[..., 0], -1, ax)
    return T


@partial(jax.jit, static_argnames=("g",))
def _advance(cavity, full, f, T, vel: Vel, q, rate, eta, dt, T_in, T_wall, h_wall, k, rhocp, blocks, g: Spacing):
    """One conservative upwind step for the melt volume and its heat content, then implicit conduction along z."""
    q_in = q * g.vol
    dV = q_in * dt
    dE = dV * T_in                              # heat is counted as volume * temperature (constant rho cp)
    V0 = f * g.vol
    faces = [vel_f * (g.vol / h) * dt for vel_f, h in zip(vel, g[:3])]      # volume through each face
    out = sum(jnp.maximum(lax.slice_in_dim(F, 1, None, axis=ax), 0.0) + jnp.maximum(-lax.slice_in_dim(F, 0, F.shape[ax] - 1, axis=ax), 0.0) for ax, F in enumerate(faces))
    give = jnp.minimum(1.0, (V0 + dV) / jnp.maximum(out, 1e-300))           # a front cell cannot give more than it holds
    for ax, F in enumerate(faces):
        gl, gr = _lo_hi(give, ax)
        F = F * jnp.where(F > 0, gl, gr)
        Tl, Tr = _lo_hi(T, ax)
        Q = F * jnp.where(F > 0, Tl, Tr)
        n = F.shape[ax]
        dV = dV - (lax.slice_in_dim(F, 1, n, axis=ax) - lax.slice_in_dim(F, 0, n - 1, axis=ax))
        dE = dE - (lax.slice_in_dim(Q, 1, n, axis=ax) - lax.slice_in_dim(Q, 0, n - 1, axis=ax))
    V1 = jnp.where(cavity, V0 + dV, 0.0)
    T1 = jnp.where(V1 > 1e-9 * g.vol, (V0 * T + dE) / jnp.where(V1 > 1e-9 * g.vol, V1, 1.0), T)
    level = (lambda f, T: (f, T)) if blocks is None else partial(level_blocks, blocks, cavity & ~full)
    f1, T1 = level(*spread_surplus(cavity, full, *level(V1 / g.vol, T1)))
    T1 = T1 + jnp.where(full, dt / rhocp * eta * rate**2, 0.0)
    T1 = conduct(cavity, full, T1, dt, T_wall, h_wall, k, rhocp, g)
    return f1, T1


@partial(jax.jit, static_argnames=("g", "viscosity", "picard", "tol", "maxiter"))
def _flow_step(cavity, full, gate, T, q, eta, vel, p, cfl, blocks, g, viscosity, picard, tol, maxiter):
    """Flow for the current front, then the largest time step that fills at most `cfl` of the fastest front cell."""
    for _ in range(picard):
        fl = solve_stokes(cavity, full, jnp.where(gate, GATE_ETA * eta, eta), q, g, vel, p, tol=tol, maxiter=maxiter)
        vel, p = fl.vel, fl.p
        rate = jnp.where(gate, 0.0, shear_rate(vel, cavity, full, g))       # the source itself is not a deformation
        eta = jnp.where(full, viscosity(rate, T, p), eta)
    inflow = -sum(jnp.diff(v, axis=ax) / h for ax, (v, h) in enumerate(zip(vel, g[:3])))
    front = cavity & ~full
    if blocks is not None:
        inflow = _block_mean(blocks, front, inflow)
    fastest = jnp.max(jnp.where(front, inflow, 0.0))
    out = sum(jnp.maximum(lax.slice_in_dim(v, 1, None, axis=ax), 0.0) / h + jnp.maximum(-lax.slice_in_dim(v, 0, v.shape[ax] - 1, axis=ax), 0.0) / h
              for ax, (v, h) in enumerate(zip(vel, g[:3])))
    return fl, eta, rate, cfl / fastest, jnp.max(jnp.where(cavity, out, 0.0))


@partial(jax.jit, static_argnames=("g",))
def _advance_sub(n, cavity, full, f, T, vel, q, rate, eta, dt, *args, g):
    """n equal substeps with frozen velocity: explicit upwinding needs less than one cell volume of outflow per step."""
    return lax.fori_loop(0, n, lambda _, s: _advance(cavity, full, *s, vel, q, rate, eta, dt / n, *args, g), (f, T))


def fill(cavity, gate, flow_rate: float, g: Spacing, viscosity: Callable, *, T_melt: float, T_wall: Any, k: float, rhocp: float,
         h_wall: float = 1e4, cfl: float = 1.0, picard: int = 3, tol: float = 1e-4, maxiter: int = 60, max_steps: int = 100000,
         stop_fraction: float = 0.995, p_limit: float = np.inf, progress: Callable | None = None) -> FillResult:
    """Fill `cavity` (bool voxels) at a constant volume rate through the `gate` cells, which start full.

    `viscosity(rate, T, p)` must be a plain function (see moldsolve.rheology). Walls are at T_wall with film coefficient h_wall.
    T_wall: a value, an array on the cavity grid, or a function of the time since the start of filling.
    picard: viscosity updates per step. With one, a shear-thinning melt lags behind and the pressure near the end of filling comes out
    up to 45 % too high; three are within about 2 % of sixteen.
    """
    cavity, gate = jnp.asarray(cavity), jnp.asarray(gate)
    n_gate, n_cav = int(gate.sum()), int(cavity.sum())
    if n_gate == 0 or bool((gate & ~cavity).any()):
        raise ValueError("gate cells must lie inside the cavity")
    q = jnp.where(gate, flow_rate / (n_gate * g.vol), 0.0)
    full, blocks = gate, front_blocks(cavity, g)
    f = jnp.where(gate, 1.0, 0.0)
    T = jnp.full(cavity.shape, float(T_melt))
    eta = viscosity(jnp.full(cavity.shape, 10.0), T)
    vel, p = Vel(jnp.zeros((cavity.shape[0] + 1, *cavity.shape[1:])), jnp.zeros((cavity.shape[0], cavity.shape[1] + 1, cavity.shape[2])),
                 jnp.zeros((*cavity.shape[:2], cavity.shape[2] + 1))), jnp.zeros(cavity.shape)
    fill_time = np.where(np.asarray(gate), 0.0, np.nan)
    t, v0, status = 0.0, n_gate * g.vol, "ok"
    rows = {k_: [] for k_ in ("t", "fraction", "p_gate", "volume_error", "krylov", "residual", "eta_max", "substeps", "T_min", "T_max")}
    for step in range(max_steps):           # later steps start from the last viscosity; the first has no such guess
        fl, eta, rate, dt_new, outflow = _flow_step(cavity, full, gate, T, q, eta, vel, p, cfl, blocks, g, viscosity, picard if step else 10, tol, maxiter)
        vel, p = fl.vel, fl.p
        dt = min(float(dt_new), (n_cav * g.vol - float(f.sum()) * g.vol) / flow_rate)   # never inject more than there is room for
        p_gate = float(jnp.where(gate, p, 0.0).sum() / n_gate)
        if not np.isfinite(p_gate) or not np.isfinite(dt):
            status = "diverged"
            break
        if p_gate > p_limit:
            status = "short shot"
            break
        n_sub = max(1, int(np.ceil(dt * float(outflow) / 0.9)))
        f, T = _advance_sub(n_sub, cavity, full, f, T, vel, q, rate, eta, dt, T_melt, wall_temperature(T_wall, t + dt), h_wall, k, rhocp, blocks, g=g)
        t += dt
        full = full | (cavity & (f >= FULL))
        fill_time[np.asarray(full) & np.isnan(fill_time)] = t
        vol = float(f.sum()) * g.vol
        for key, val in zip(rows, (t, vol / (n_cav * g.vol), p_gate, vol / (v0 + flow_rate * t) - 1.0, int(fl.iterations), float(fl.residual), float(jnp.max(jnp.where(full, eta, 0.0))), n_sub, float(jnp.min(jnp.where(f > 1e-6, T, jnp.inf))), float(jnp.max(jnp.where(f > 1e-6, T, -jnp.inf))))):
            rows[key].append(val)
        if progress and step % 20 == 0:
            progress(step, {k_: v[-1] for k_, v in rows.items()})
        if rows["fraction"][-1] >= stop_fraction:
            break
    return FillResult(np.asarray(f), np.asarray(T), np.asarray(p), fill_time, {k_: np.asarray(v) for k_, v in rows.items()}, status)

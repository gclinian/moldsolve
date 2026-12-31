"""Packing and cooling in the mould: compressible creeping flow with a held gate pressure, until everything has solidified.

The mass in each cell is the conserved quantity. Every step solves momentum together with

    rho(p, T) V = m - dt * (net mass outflow)

for the new pressure, then moves mass and heat with the resulting velocity, so mass is conserved to rounding error and any
mismatch with the equation of state is corrected by the next step. Cells that shrink away from a full mould cannot hold
tension: below zero pressure they become very soft, which stands for a void or a sink mark.

With a `glass` (viscoelastic.Glass) the deviatoric stress has a memory: the melt viscosity plus Maxwell modes that relax fast above the glass
transition and not at all well below it. The solid is then elastic by itself, no viscosity has to be made up for it, and the
stress in the mould comes out as well. Without a glass, solid cells get the constant viscosity eta_solid.
With a glass, a cell counts as solid from the transition of the equation of state or from the temperature where stress lasts (Glass.T_set), whichever comes first on cooling. The two
come from different measurements and can be 10 K apart. If only the first counted, voids would go on taking up the contraction of a material that is already stiff.

Such a solid keeps its place in the plane of the wall until ejection, but it comes off the wall as soon as the wall would have to pull at it: across the wall the
stress is never tensile. That contraction is kept as a strain of the cell (`slack`) and closes again before any pressure builds up. Its direction is that of shape.across_wall:
through the wall, towards the axis of a rod, or towards the middle of a block.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import partial
from typing import Any, Callable, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

from .fill3d import conduct, wall_temperature
from .flow3d import EDGE_AXES, Spacing, Vel, _edge_sum, _lo_hi, _strain, divergence, edge_mean, shear_rate, solve_stokes, stress_force
from .shape import across_wall

SOFT = 1e-6     # 1/Pa, compressibility below zero pressure: 1 % of missing volume shows as -0.01 MPa

PULL = 1e5      # Pa, tension across the wall at which a solid comes off it: one atmosphere. Above what the soft branch gives for melt with up to 10 % of void,
                # so a skin does not come off while the melt behind it can still make room by a void

MAX_JUMP = 1e7  # Pa, largest change of the gate pressure in one step, unless the step is already dt0


@dataclass
class PackResult:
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


def _density(eos, p, T, give=0.0, solid=None, void=0.0):
    """Mass per volume of the undeformed cavity and its compressibility. The mould opens by `give` per pascal of pressure.
    Melt cannot hold tension: below zero pressure it follows the soft branch. An elastic solid can (`solid` cells, only with a glass);
    `void` is the empty fraction it had when it solidified."""
    pos, neg = jnp.maximum(p, 0.0), jnp.minimum(p, 0.0)
    q = pos if solid is None else jnp.where(solid, jnp.maximum(p, -1e8), pos)
    rho, kap = (1.0 + give * pos) / eos.v(q, T), eos.compressibility(q, T) + give * (p > 0) / (1.0 + give * pos)
    soft = p <= 0 if solid is None else (p <= 0) & ~solid
    return rho * jnp.where(soft, 1.0 + SOFT * neg, 1.0 - void), jnp.where(soft, SOFT / (1.0 + SOFT * neg), kap)


class Memory(NamedTuple):
    """Deviatoric stress of every Maxwell mode: xx, yy, zz in cells, xy, xz, yz on edges; first axis = mode."""

    normal: tuple
    edge: tuple


def _relax(glass, M: Memory, T, p, dt, cavity, active, g):
    """What a step leaves of the old stress, and the viscosities with which the new strain adds to it."""
    left, eta = glass.step(T, p, dt)
    e = jnp.where(active, eta, 0.0)
    mean = jax.vmap(lambda a: edge_mean(a, cavity, g))(e)
    # The stiffer a cell, the more of the edge stress it carries, so its relaxation counts for more.
    share = [jax.vmap(lambda a, b: _edge_sum(a, ax) / jnp.maximum(_edge_sum(b, ax), 1e-300))(left * e, e) for ax in EDGE_AXES]
    return Memory(tuple(jnp.where(active, left * m, 0.0) for m in M.normal), tuple(a * m for a, m in zip(share, M.edge))), e, mean


def _add_strain(M: Memory, e, mean, vel, opening, g) -> Memory:
    """opening: strain rate in z that the yielding mould adds to what the velocities show."""
    r = _strain(vel, g)
    d = (r[0], r[1], r[2] + opening)
    m = sum(d) / 3.0
    return Memory(tuple(a + 2.0 * e * (x - m) for a, x in zip(M.normal, d)), tuple(a + b * x for a, b, x in zip(M.edge, mean, r[3:])))


def _across(M: Memory, A):
    """Deviatoric stress across the wall, in cells."""
    return jnp.einsum("ab...,...ab->...", A, _cell_stress(M))


def _come_off(M: Memory, e, rate, A, cavity, g) -> Memory:
    """Stress from a contraction of the cells at `rate`, spread over the directions A."""
    count = lambda ax: jnp.maximum(_edge_sum(cavity.astype(float), ax), 1.0)
    inner = [w > 0 for w in edge_mean(cavity.astype(float), cavity, g)]                                  # no shear on symmetry planes
    edge = [jnp.where(i, jax.vmap(lambda a: _edge_sum(a, ax))(-2.0 * e * rate * A[ax]) / count(ax), 0.0) for i, ax in zip(inner, EDGE_AXES)]
    return Memory(tuple(m - 2.0 * e * rate * (A[a, a] - 1.0 / 3.0) for a, m in enumerate(M.normal)), tuple(m + x for m, x in zip(M.edge, edge)))


def _cell_stress(M: Memory):
    """Deviatoric stress tensor in cells, summed over the modes."""
    n, e = [m.sum(0) for m in M.normal], []
    for a, axes in zip(M.edge, EDGE_AXES):
        a = a.sum(0)
        for ax in axes:
            k = a.shape[ax]
            a = 0.5 * (lax.slice_in_dim(a, 0, k - 1, axis=ax) + lax.slice_in_dim(a, 1, k, axis=ax))
        e.append(a)
    return jnp.stack([jnp.stack([n[0], e[0], e[1]], -1), jnp.stack([e[0], n[1], e[2]], -1), jnp.stack([e[1], e[2], n[2]], -1)], -1)


def _outflow(vel: Vel, a, g: Spacing):
    """Net outflow of the upwind quantity `a` (per unit volume) from every cell, and the fluxes' plain volume version."""
    total = 0.0
    for ax, (v, h) in enumerate(zip(vel, g[:3])):
        lo, hi = _lo_hi(a, ax)
        total = total + jnp.diff(v * jnp.where(v > 0, lo, hi), axis=ax) * (g.vol / h)
    return total


@partial(jax.jit, static_argnames=("g", "eos", "viscosity", "newton", "tol", "maxiter", "glass", "give"))
def _step(cavity, m, T, p, vel, eta, solid, eta_solid, held, p_held, dt, T_in, T_wall, h_wall, k, cp, M, void, slack, thin, g, eos, viscosity, newton, tol, maxiter, glass, give):
    V = g.vol

    def density(p, T, slack):
        r, kap = _density(eos, p, T, give, None if glass is None else solid, void)
        return r if slack is None else r * (1.0 - slack), kap

    rho = jnp.where(cavity, m / V, 1.0)
    active = cavity & ~held
    T = conduct(cavity, cavity, T, dt, T_wall, h_wall, k, rho * cp, g)
    p_old, krylov = p, 0
    if glass is not None:
        M, stiff, stiff_edge = _relax(glass, M, T, p, dt, cavity, active, g)
        opening = lambda p: give * (jnp.maximum(p, 0.0) - jnp.maximum(p_old, 0.0)) / dt
        can = active & solid
        # By how much thin : stress falls per rate of contraction: 4/3 of the stiffness in a wall, 1/3 in a rod. Nothing in a block, where a small number has to stand in; it leaves about 0.01 MPa.
        resist = jnp.where(can, 2.0 * jnp.maximum((thin**2).sum((0, 1)) - 1.0 / 3.0, 0.05) * stiff.sum(0), 1.0)
        across = lambda vel, p: _across(_add_strain(M, stiff, stiff_edge, vel, opening(p), g), thin)
        # The rate at which a cell gets thinner so that the wall need not pull. A negative rate closes the gap again, but not further than to the wall.
        thinner = lambda s, p: jnp.where(can, jnp.maximum((s - p - PULL) / resist, -slack / dt), 0.0)

        def let_go(s, p, want):
            """Pressure and thickness of the cells that come off the wall, from their mass alone. Left to the flow solver, neighbouring layers would pass on to each other
            what each of them can do by itself, and drift."""
            q = p
            for _ in range(5):
                rate = (s - q - PULL) / resist
                r, kap = density(q, T, slack + rate * dt)
                q = q - jnp.where(can, (r - want) / (r * (kap + dt / resist / (1.0 - slack - rate * dt))), 0.0)
            return jnp.where(can & ((s - q - PULL) / resist > -slack / dt), q, p)

        # Start with the solid at rest. Otherwise the layers go on moving as in the last step, towards one cell in the middle that opens for all of them.
        vel = Vel(*(jnp.where(lo | hi, 0.0, v) for v, (lo, hi) in zip(vel, (_lo_hi(can, ax) for ax in range(3)))))
    for _ in range(newton):
        if glass is None:
            r, kap = density(p, T, None)
        else:
            s_n = across(vel, p)
            p = let_go(s_n, p, rho - dt / V * _outflow(vel, m / V, g))
            rate_n = thinner(s_n, p)
            r, kap = density(p, T, slack + rate_n * dt)
            kap = kap + jnp.where(can & (rate_n > -slack / dt), dt / resist / (1.0 - slack - rate_n * dt), 0.0)
        extra = (_outflow(vel, m / V, g) / rho) / V - divergence(vel, g)       # outflow is denser or lighter than the cell itself
        total, force = eta, None
        if glass is not None:
            total = eta + stiff.sum(0)
            old = _come_off(_add_strain(M, stiff, stiff_edge, Vel(*(jnp.zeros_like(v) for v in vel)), opening(p), g), stiff, rate_n, thin, cavity, g)
            force = stress_force(cavity, active, [a.sum(0) for a in old.normal], [a.sum(0) for a in old.edge], g)
        fl = solve_stokes(cavity, cavity, total, (1.0 - r / rho) / dt - extra, g, vel, p, storage=r * kap / (dt * rho), held=held, p_held=p_held, force=force, tol=tol, maxiter=maxiter)
        vel, p, krylov = fl.vel, fl.p, krylov + fl.iterations
        rate = shear_rate(vel, cavity, active, g)
        heat = eta * rate**2                    # with the viscosity of this very solve, so it never exceeds the work done by the pressure
        eta = jnp.where(cavity, viscosity(rate, T, p), eta)
        if glass is None:
            eta = jnp.where(solid, eta_solid, eta)
    T = T + jnp.where(active, dt / (rho * cp) * heat, 0.0)
    if glass is not None:
        rate_n = thinner(across(vel, p), p)
        M = _come_off(_add_strain(M, stiff, stiff_edge, vel, opening(p), g), stiff, rate_n, thin, cavity, g)
        slack = slack + rate_n * dt
    # Compression heats the melt: dT = T (dv/dT) dp / cp.
    dvdT = jax.jvp(lambda x: eos.v(jnp.maximum(p, 0.0), x), (T,), (jnp.ones_like(T),))[1]
    T = T + jnp.where(cavity, T * dvdT / cp * (jnp.maximum(p, 0.0) - jnp.maximum(p_old, 0.0)), 0.0)
    out = sum(jnp.maximum(lax.slice_in_dim(v, 1, None, axis=ax), 0.0) / h + jnp.maximum(-lax.slice_in_dim(v, 0, v.shape[ax] - 1, axis=ax), 0.0) / h
              for ax, (v, h) in enumerate(zip(vel, g[:3])))
    n = jnp.clip(jnp.ceil(dt * jnp.max(jnp.where(cavity, out, 0.0)) / 0.9), 1, 1000).astype(int)
    m_held = jnp.where(held, density(p, T, slack)[0] * V - m, 0.0) / n

    def move(_, s):
        m, T, injected = s
        dm = -_outflow(vel, m / V, g) * dt / n
        dE = -_outflow(vel, m * T / V, g) * dt / n
        gain = jnp.where(held, m_held - dm, 0.0)
        m1 = jnp.where(cavity, m + dm + gain, 0.0)
        T1 = jnp.where(m1 > 0, (m * T + dE + gain * jnp.where(gain > 0, T_in, T)) / jnp.where(m1 > 0, m1, 1.0), T)
        return m1, T1, injected + gain.sum()

    m, T, injected = lax.fori_loop(0, n, move, (m, T, 0.0))
    miss = jnp.max(jnp.where(active, jnp.abs(m / V / density(p, T, slack)[0] - 1.0), 0.0))
    return m, T, p, vel, eta, M, slack, injected, dict(krylov=krylov, residual=fl.residual, substeps=n, eos_mismatch=miss)


def pack(cavity, gate, f, T, p, g: Spacing, viscosity: Callable, eos, hold: Callable, *, T_melt: float, T_wall: Any, k: float, cp: Any, glass=None, give: float = 0.0, probes=None,
         h_wall: float = 1e4, eta_solid: float = 1e9, t_end: float = 60.0, dt0: float = 1e-3, dt_max: float = 0.1, growth: float = 1.15, newton: int = 3, tol: float = 1e-4,
         maxiter: int = 250, progress: Callable | None = None) -> PackResult:
    """Continue from the end of filling (filled fraction f, temperature T, pressure p). The last voids, at most 1 %, are taken as full.

    `gate`: the cells where melt enters, at T_melt. Put them at the far end of the gate land or runner, not at the part itself: gate freeze-off
    decides how much gets packed, and melt fed straight into the part edge keeps it open for a time that depends on the grid.
    T_wall: a value, an array on the cavity grid, or a function of the time since switch-over.
    hold(t) is the gate pressure in Pa, t seconds after switch-over, or None once the gate is shut. Gate cells stop feeding
    once they are solid. Ends when the whole part is solid, or at t_end. With a `glass` it always goes on to t_end: that is the moment of ejection.
    cp: a value or a function of the temperature. give: how much the mould opens in z, relative to the wall thickness, per pascal.
    glass: only the modes of the glass. A measured spectrum often goes on into the melt; what belongs there is already in `viscosity`.
    probes: cell masks; the mean pressure on a wall normal to z over each of them is recorded at every step.
    Without a glass, cells that were solid at the start of a step have the constant viscosity eta_solid. A shear-thinning law must not be used there: the
    holding pressure would extrude the solid through the gate. The pressure at solidification is taken from the step before that change.
    """
    cavity, gate = jnp.asarray(cavity), jnp.asarray(gate)
    f, T, p = jnp.asarray(f, float), jnp.asarray(T, float), jnp.maximum(jnp.asarray(p, float), 0.0)
    missing = 1.0 - float(jnp.where(cavity, jnp.minimum(f, 1.0), 0.0).sum() / cavity.sum())
    if missing > 0.01:
        raise ValueError(f"{missing:.1%} of the cavity is still empty: finish filling first")
    p = jnp.where(cavity, p, 0.0)
    m = jnp.where(cavity, g.vol * _density(eos, p, T, give)[0], 0.0)
    nx, ny, nz = cavity.shape
    vel = Vel(jnp.zeros((nx + 1, ny, nz)), jnp.zeros((nx, ny + 1, nz)), jnp.zeros((nx, ny, nz + 1)))
    eta = viscosity(jnp.full(cavity.shape, 10.0), T, p)
    M = thin = slack = None
    if glass is not None:
        extra = float(jnp.exp(glass.log_a(jnp.asarray(float(T_melt)), 0.0))) * sum(G * tau for G, tau in zip(glass.G, glass.tau))
        own = float(viscosity(jnp.asarray(1.0), jnp.asarray(float(T_melt)), jnp.asarray(0.0)))
        if extra > 0.05 * own and T_melt > glass.Tr:        # at the transition and below, the modes are the solid
            raise ValueError(f"the relaxation modes of the glass add {extra:.3g} Pa*s at the melt temperature, where the viscosity law gives {own:.3g}: the spectrum contains modes of the melt, "
                             "which would count twice. Leave the slowest modes with a small modulus out")
        modes, thin, slack = len(glass.G), jnp.asarray(across_wall(np.asarray(cavity), g)), jnp.zeros(cavity.shape)
        M = Memory(tuple(jnp.zeros((modes, nx, ny, nz)) for _ in range(3)), tuple(jnp.zeros((modes, *(a + (i in ax) for i, a in enumerate(cavity.shape)))) for ax in EDGE_AXES))
    T_solid = (lambda p: eos.T_t(p)) if glass is None else (lambda p: jnp.maximum(eos.T_t(p), glass.T_set(p)))
    solid = np.asarray(cavity & (T < T_solid(p)))
    void = np.zeros(cavity.shape)
    p_freeze = np.where(solid, np.asarray(p), np.nan)
    t_freeze = np.where(solid, 0.0, np.nan)
    m0, total, t, dt, status = float(m.sum()), 0.0, 0.0, dt0, "ok"
    keys = ("t", "p_gate", "p_max", "mass", "mass_error", "solid", "krylov", "residual", "substeps", "eos_mismatch", "T_max")
    rows, seen = {a: [] for a in keys}, []
    step = 0
    while t < t_end * (1 - 1e-12):
        step_dt = min(dt, t_end - t)
        before = hold(t)
        jump = lambda h: (before is None) != (hold(t + h) is None) or abs((hold(t + h) or 0.0) - (before or 0.0)) > MAX_JUMP
        while step_dt > dt0 and jump(step_dt):              # walk up to a sudden change of the gate pressure, then restart with small steps
            step_dt = dt = max(0.5 * step_dt, dt0)
        target = hold(t + step_dt)
        m, T, p, vel, eta, M, slack, injected, info = _step(cavity, m, T, p, vel, eta, jnp.asarray(solid), eta_solid, gate & ~jnp.asarray(solid) & (target is not None), float(target or 0.0), step_dt,
                                                  T_melt, wall_temperature(T_wall, t + step_dt), h_wall, k, cp(T) if callable(cp) else cp, M, jnp.asarray(void), slack, thin, g, eos, viscosity, newton if step else 10, tol, maxiter, glass, give)
        t, total, step = t + step_dt, total + float(injected), step + 1
        dt = min(dt * growth, dt_max)
        now = np.asarray(cavity & (T < T_solid(jnp.maximum(p, 0.0))))
        new, melt = now & ~solid, solid & ~now
        void[new], void[melt] = SOFT * np.maximum(-np.asarray(p)[new], 0.0) * (glass is not None), 0.0
        p_np = np.maximum(np.asarray(p), 0.0)
        p_freeze[new], t_freeze[new] = p_np[new], t
        p_freeze[melt], t_freeze[melt] = np.nan, np.nan
        solid, n_cav = now, int(cavity.sum())
        mass = float(m.sum())
        vals = (t, float(jnp.where(gate, p, 0.0).sum() / gate.sum()), float(p_np.max()), mass, mass / (m0 + total) - 1.0, solid.sum() / n_cav,
                int(info["krylov"]), float(info["residual"]), int(info["substeps"]), float(info["eos_mismatch"]), float(jnp.max(jnp.where(cavity, T, 0.0))))
        for a, b in zip(keys, vals):
            rows[a].append(b)
        push = np.asarray(p) - (0.0 if M is None else np.asarray(M.normal[2].sum(0)))       # what a pressure sensor in the wall feels
        seen.append([max(push[w].mean(), 0.0) for w in probes or ()])
        if not np.isfinite(mass) or not np.isfinite(p_np).all() or not np.isfinite(rows["residual"][-1]):
            status = "diverged"
            break
        if progress and step % 20 == 0:
            progress(step, {a: b[-1] for a, b in rows.items()})
        if solid.sum() == n_cav and glass is None:
            break
    return PackResult(np.asarray(T), np.asarray(p), np.asarray(m), p_freeze, t_freeze, {a: np.asarray(b) for a, b in rows.items()}, status, void,
                      None if glass is None else np.asarray(_cell_stress(M)), np.array(seen) if probes else None,
                      None if glass is None else np.einsum("...,ab...->...ab", np.asarray(slack), np.asarray(thin)))

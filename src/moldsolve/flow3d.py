"""Three-dimensional creeping flow of a melt that partly fills a voxelised cavity.

Unknowns sit on a staggered grid: pressure in cells, velocity on faces. In cells that are full of melt

    div( 2 eta D(u) ) - grad p = 0 ,   div u = q

with no slip on the cavity wall and zero traction on the melt front (vented air, p = 0). Cells that are not full yet
carry no stress and no pressure. The viscous operator is assembled as B^T W B from the dissipation, so it is symmetric
for any shape and the free-surface condition needs no special treatment.

The linear system is solved by a flexible Krylov method. Its preconditioner solves each through-thickness (z) line
exactly and then a scalar pressure equation whose mobility comes from those lines. For a thin cavity that is the
classical Hele-Shaw approximation; the Krylov iteration corrects it to the full three-dimensional solution.
Everything is matrix-free and runs unchanged on CPU and GPU.
"""
from __future__ import annotations

import math
from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import lax


STUCK = 0.02         # a step that lowers the residual by less than 1 % counts as stuck
PRE = jnp.float32      # precision of the preconditioner; the outer iteration stays in double


class Spacing(NamedTuple):
    """Cell size, and which outer faces of the box (x-, x+, y-, y+, z-, z+) are symmetry planes instead of walls."""

    dx: float
    dy: float
    dz: float
    sym: tuple = (False,) * 6

    @property
    def vol(self):
        return self.dx * self.dy * self.dz


def unfold(a, g: Spacing):
    """Mirror a cell array across the symmetry planes of g, so that it covers the whole part. Returns (array, spacing without symmetry)."""
    import numpy as np
    a = np.asarray(a)
    for ax in range(3):
        if g.sym[2 * ax] and g.sym[2 * ax + 1]:
            raise ValueError("symmetry on both sides of one axis means an endless part")
        if g.sym[2 * ax]:
            a = np.concatenate([np.flip(a, ax), a], ax)
        elif g.sym[2 * ax + 1]:
            a = np.concatenate([a, np.flip(a, ax)], ax)
    return a, Spacing(*g[:3])


class Vel(NamedTuple):
    u: jax.Array  # (nx+1, ny, nz)
    v: jax.Array  # (nx, ny+1, nz)
    w: jax.Array  # (nx, ny, nz+1)


def _pad(a, axis, value=0):
    return jnp.pad(a, [(1, 1) if i == axis else (0, 0) for i in range(3)], constant_values=value)


def _lo_hi(a, axis):
    """Values on the two sides of every face normal to `axis`, zero (or False) outside the domain."""
    p = _pad(a, axis)
    n = p.shape[axis]
    return lax.slice_in_dim(p, 0, n - 1, axis=axis), lax.slice_in_dim(p, 1, n, axis=axis)


def _d(a, axis, h):
    """Difference with zero values outside: cells -> faces, or faces -> edges."""
    lo, hi = _lo_hi(a, axis)
    return (hi - lo) / h


def active_faces(cavity, full) -> Vel:
    """A face moves if both its cells belong to the cavity and at least one is full."""
    out = []
    for ax in range(3):
        (c0, c1), (f0, f1) = _lo_hi(cavity, ax), _lo_hi(full, ax)
        out.append(c0 & c1 & (f0 | f1))
    return Vel(*out)


def divergence(q: Vel, g: Spacing):
    return jnp.diff(q.u, axis=0) / g.dx + jnp.diff(q.v, axis=1) / g.dy + jnp.diff(q.w, axis=2) / g.dz


def _strain(q: Vel, g: Spacing):
    """Normal rates in cells, engineering shear rates on edges xy, xz, yz (raw differences, zero outside)."""
    return (jnp.diff(q.u, axis=0) / g.dx, jnp.diff(q.v, axis=1) / g.dy, jnp.diff(q.w, axis=2) / g.dz,
            _d(q.u, 1, g.dy) + _d(q.v, 0, g.dx), _d(q.u, 2, g.dz) + _d(q.w, 0, g.dx), _d(q.v, 2, g.dz) + _d(q.w, 1, g.dy))


EDGE_AXES = ((0, 1), (0, 2), (1, 2))


def _edge_sum(a, axes):
    for ax in axes:
        lo, hi = _lo_hi(a, ax)
        a = lo + hi
    return a


def _wall_factor(cavity, axes, sym):
    """(true gradient / raw difference)^2 on an edge. On a wall the velocity vanishes half a cell away: factor 2^2.
    On a symmetry plane there is no shear: factor 0."""
    n = _edge_sum(cavity.astype(jnp.int32), axes)
    w = jnp.where(n == 4, 1.0, jnp.where(n == 3, 2.0, 4.0))
    for ax in axes:
        for side, end in ((2 * ax, 0), (2 * ax + 1, -1)):
            if sym[side]:
                w = w.at[(slice(None),) * ax + (end,)].set(0.0)
    return w


def _weights(cavity, full, eta, g: Spacing):
    e = jnp.where(full, eta, 0.0) * g.vol
    return (2.0 * e, *(0.25 * _edge_sum(e, ax) * _wall_factor(cavity, ax, g.sym) for ax in EDGE_AXES))


def edge_mean(a, cavity, g: Spacing):
    """Cell values (zero outside the material) to edges, with the wall factor: times the raw difference of the velocity, this gives the shear stress."""
    return tuple(0.25 * _edge_sum(a, ax) * _wall_factor(cavity, ax, g.sym) for ax in EDGE_AXES)


def stress_force(cavity, full, normal, edge, g: Spacing) -> Vel:
    """Force of a given deviatoric stress on every moving face: `normal` xx, yy, zz in cells, `edge` xy, xz, yz on edges."""
    act = active_faces(cavity, full)
    f = jax.linear_transpose(lambda v: _strain(v, g), Vel(*(jnp.zeros(a.shape) for a in act)))(tuple(g.vol * a for a in (*normal, *edge)))[0]
    return Vel(*(jnp.where(a, -x, 0.0) for a, x in zip(act, f)))


def shear_rate(q: Vel, cavity, full, g: Spacing):
    """sqrt(2 D:D) in cells; edge values are averaged as squares."""
    s = _strain(q, g)
    total = 2.0 * (s[0] ** 2 + s[1] ** 2 + s[2] ** 2)
    for e, ax in zip(s[3:], EDGE_AXES):
        a = e**2 * _wall_factor(cavity, ax, g.sym)
        for d in ax:
            n = a.shape[d]
            a = 0.5 * (lax.slice_in_dim(a, 0, n - 1, axis=d) + lax.slice_in_dim(a, 1, n, axis=d))
        total = total + a
    return jnp.sqrt(jnp.where(full, total, 0.0))


# ---------------------------------------------------------------- pressure equation: conjugate gradients + multigrid


class Level(NamedTuple):
    cx: jax.Array
    cy: jax.Array
    cz: jax.Array
    diag: jax.Array
    s: jax.Array                    # part of the diagonal: coupling to cells at fixed pressure, and compressibility


def _apply_level(L: Level, p):
    fx, fy, fz = L.cx * _d(p, 0, 1.0), L.cy * _d(p, 1, 1.0), L.cz * _d(p, 2, 1.0)
    return L.s * p - (jnp.diff(fx, axis=0) + jnp.diff(fy, axis=1) + jnp.diff(fz, axis=2))


def _diag(cx, cy, cz):
    return cx[1:] + cx[:-1] + cy[:, 1:] + cy[:, :-1] + cz[..., 1:] + cz[..., :-1]


def _plan(shape, spacing, coarsest=256):
    """Static coarsening plan: always halve the directions with the finest spacing first, down to a size worth solving directly."""
    shape, h, plan = list(shape), list(spacing), []
    while math.prod(shape) > coarsest:
        can = [a for a in range(3) if shape[a] > 1]
        hmin = min(h[a] for a in can)
        axes = tuple(a for a in can if h[a] < 1.6 * hmin)
        plan.append(axes)
        for a in axes:
            shape[a], h[a] = (shape[a] + 1) // 2, 2 * h[a]
    return tuple(plan)


def _even(a, axis, extra):
    """Pad one zero slice at the high end if the size is odd; `extra` = 1 for face arrays."""
    n = a.shape[axis] - extra
    return a if n % 2 == 0 else jnp.pad(a, [(0, 1) if i == axis else (0, 0) for i in range(3)])


def _pair_sum(a, axis):
    s = a.shape
    return a.reshape(*s[:axis], s[axis] // 2, 2, *s[axis + 1:]).sum(axis + 1)


def _coarsen(L: Level, axes) -> Level:
    c, s = [L.cx, L.cy, L.cz], L.s
    for ax in axes:
        for f in range(3):
            c[f] = _even(c[f], ax, 1 if f == ax else 0)
            c[f] = 0.5 * lax.slice_in_dim(c[f], 0, None, stride=2, axis=ax) if f == ax else _pair_sum(c[f], ax)
        s = _pair_sum(_even(s, ax, 0), ax)
    return Level(*c, _diag(*c) + s, s)


def _finest(c, full, storage=0.0) -> Level:
    """Faces towards a cell of fixed pressure (melt front, held gate) go to the diagonal. Left in place, they would vanish inside coarse
    cells that the front cuts through, and the coarse grids would see a closed wall there."""
    inner, s = [], jnp.where(full, storage, 0.0).astype(c[0].dtype) * jnp.ones(full.shape, c[0].dtype)
    for ax, a in enumerate(c):
        lo, hi = _lo_hi(full, ax)
        inner.append(jnp.where(lo & hi, a, 0.0))
        e, n = jnp.where(lo ^ hi, a, 0.0), a.shape[ax]
        s = s + jnp.where(full, lax.slice_in_dim(e, 0, n - 1, axis=ax) + lax.slice_in_dim(e, 1, n, axis=ax), 0.0)
    return Level(*inner, _diag(*inner) + s, s)


def _hierarchy(fine: Level, plan):
    """Levels, plus the inverse of the coarsest matrix. Few small levels matter on a GPU, where every kernel launch costs time."""
    out = [fine]
    for axes in plan:
        out.append(_coarsen(out[-1], axes))
    L = out[-1]
    n = L.diag.size
    A = jax.vmap(lambda e: _apply_level(L, e.reshape(L.diag.shape)).ravel())(jnp.eye(n, dtype=L.diag.dtype))
    d = L.diag.ravel()
    A = jnp.where(d[:, None] * d > 0, A, 0.0) + jnp.diag(jnp.where(d > 0, 1e-6 * d, 1.0))
    return out, jnp.linalg.inv(A)


def _restrict(r, axes):
    for ax in axes:
        r = _pair_sum(_even(r, ax, 0), ax)
    return r


def _prolong(e, axes, shape):
    for ax in axes:
        e = jnp.repeat(e, 2, axis=ax)
    return e[: shape[0], : shape[1], : shape[2]]


def _vcycle(levels, plan, r, k=0, sweeps=2, omega=0.8):
    grids, coarse_inv = levels
    if k == len(plan):
        return (coarse_inv @ r.ravel()).reshape(r.shape)
    L = grids[k]
    ok = L.diag > 0
    inv = jnp.where(ok, omega / jnp.where(ok, L.diag, 1.0), 0.0)
    x = inv * r
    for _ in range(sweeps - 1):
        x = x + inv * (r - _apply_level(L, x))
    rc = _restrict(jnp.where(ok, r - _apply_level(L, x), 0.0), plan[k])
    x = x + jnp.where(ok, _prolong(_vcycle(levels, plan, rc, k + 1, sweeps, omega), plan[k], r.shape), 0.0)
    for _ in range(sweeps):
        x = x + inv * (r - _apply_level(L, x))
    return x


def _pressure_solve(levels, plan, full, b, tol, maxiter):
    """Conjugate gradients with one symmetric V-cycle; unknowns outside `full` stay zero."""
    A = lambda x: jnp.where(full, _apply_level(levels[0][0], x), 0.0)
    P = lambda r: jnp.where(full, _vcycle(levels, plan, r), 0.0)
    b = jnp.where(full, b, 0.0)
    z = P(b)
    target = tol**2 * jnp.vdot(b, b)

    def body(s):
        x, r, z, p, rz, i = s
        Ap = A(p)
        a = rz / jnp.vdot(p, Ap)
        x, r = x + a * p, r - a * Ap
        z = P(r)
        rz1 = jnp.vdot(r, z)
        return x, r, z, z + rz1 / rz * p, rz1, i + 1

    s = lax.while_loop(lambda s: (jnp.vdot(s[1], s[1]) > target) & (s[5] < maxiter), body,
                       (jnp.zeros_like(b), b, z, z, jnp.vdot(b, z), 0))
    return s[0], s[5]


# ---------------------------------------------------------------- Stokes solver


def _tridiag(dl, d, du, b):
    return lax.linalg.tridiagonal_solve(dl, d, du, b[..., None])[..., 0]


def _line_operator(act: Vel, W, g: Spacing):
    """Diagonal of the viscous operator and its couplings along z, for u, v and w."""
    Wn, Wxy, Wxz, Wyz = W
    hx, hy, hz = 1 / g.dx**2, 1 / g.dy**2, 1 / g.dz**2

    def side(a, axis):      # sum of the two neighbours of a face/cell along axis
        n = a.shape[axis]
        return lax.slice_in_dim(a, 0, n - 1, axis=axis) + lax.slice_in_dim(a, 1, n, axis=axis)

    n = [sum(_lo_hi(Wn, ax)) for ax in range(3)]
    d = (n[0] * hx + side(Wxy, 1) * hy + side(Wxz, 2) * hz,
         n[1] * hy + side(Wxy, 0) * hx + side(Wyz, 2) * hz,
         n[2] * hz + side(Wxz, 0) * hx + side(Wyz, 1) * hy)
    off = (-Wxz[..., 1:-1] * hz, -Wyz[..., 1:-1] * hz, -Wn * hz)  # between k and k+1
    out = []
    for a, dd, o in zip(act, d, off):
        o = jnp.where(a[..., :-1] & a[..., 1:], o, 0.0)
        dd = jnp.where(a, dd, 1.0)
        dd = jnp.where(dd > 0, dd, 1.0)
        out.append((_pad_z(o, 1, 0), dd, _pad_z(o, 0, 1)))
    return out


def _pad_z(a, lo, hi):
    return jnp.pad(a, ((0, 0), (0, 0), (lo, hi)))


class Flow(NamedTuple):
    vel: Vel
    p: jax.Array
    iterations: jax.Array
    residual: jax.Array      # relative, momentum and continuity together
    pcg_iterations: jax.Array


@partial(jax.jit, static_argnames=("g", "memory", "maxiter", "pcg_maxiter"))
def solve_stokes(cavity, full, eta, q, g: Spacing, vel0: Vel | None = None, p0=None, *, storage=None, held=None, p_held=0.0, force: Vel | None = None,
                 tol=1e-6, maxiter=200, memory=20, pcg_tol=2e-2, pcg_maxiter=60) -> Flow:
    """q is the volume source per unit volume (1/s) in full cells, e.g. the gate. Truncated GCR on (velocity, pressure).

    storage (1/Pa/s): compressible step, div u + storage (p - p0) = q; needs p0. held: cells that act as a reservoir at the pressure
    p_held. They push on their neighbours like the melt front does, with a pressure instead of zero, and have no viscous stress themselves.
    force: extra force on the faces (N), see stress_force.
    pcg_tol: with a loose value (0.1) the smooth part of the pressure can be missed again and again, and the outer iteration stalls.
    """
    if held is not None:
        full = full & ~held             # from here on `full` marks the cells whose pressure is unknown
    act = active_faces(cavity, full)
    W = _weights(cavity, full, eta, g)
    lines = _line_operator(act, W, g)
    mask = lambda v: Vel(*(jnp.where(a, x, 0.0) for a, x in zip(act, v)))
    B = lambda v: _strain(v, g)
    zero = Vel(*(jnp.zeros(a.shape) for a in act))
    BT = jax.linear_transpose(B, zero)

    def visc(v):
        e = B(v)
        m = 0.0 if storage is None else (e[0] + e[1] + e[2]) / 3.0      # pure compression gives no viscous stress
        return mask(BT((W[0] * (e[0] - m), W[0] * (e[1] - m), W[0] * (e[2] - m), *(w * a for w, a in zip(W[1:], e[3:]))))[0])

    div = lambda v: jnp.where(full, divergence(v, g) * g.vol, 0.0)
    grad = lambda p: mask(Vel(*(-_d(jnp.where(full, p, 0.0), ax, h) * g.vol for ax, h in enumerate(g[:3]))))
    # The preconditioner works in single precision: consumer GPUs are far slower in double, and it only has to be roughly right.
    # Its pressure equation is scaled to order one, so squares do not underflow.
    lines = [tuple(a.astype(PRE) for a in L) for L in lines]
    line_solve = lambda r: mask(Vel(*(_tridiag(*L, x.astype(PRE)) for L, x in zip(lines, mask(r)))))
    mob = line_solve(Vel(*(a.astype(PRE) for a in act)))
    c = [m.astype(eta.dtype) * (g.vol / h) ** 2 for m, h in zip(mob, g[:3])]
    c_max = jnp.max(jnp.stack([jnp.max(a) for a in c]))
    c = [(a / c_max).astype(PRE) for a in c]
    plan = _plan(full.shape, g[:3])
    # The mobilities assume a pressure that is constant across the gap. One that varies from cell to cell squeezes the cells instead, which
    # resists like a pressure of 2 eta (4/3 eta if compressible) times the rate. Without this local term the iterations grow with the
    # square of the number of cells across the gap. In cubic cells the pressure equation already contains part of it, and the full 2 eta
    # can stall the iteration; a quarter of it does nearly as well in thin cells and does no harm in cubic ones.
    S = None if storage is None else jnp.where(full, storage * g.vol, 0.0)
    local = (0.5 if S is None else 4.0 / 3.0) * jnp.where(full, eta, 0.0) / g.vol
    if S is not None:                       # in series with the flow through the gap this only changes the storage: still one pressure equation
        damp = 1.0 / (1.0 + S * local)
    levels = _hierarchy(_finest(c, full, jnp.zeros(()) if S is None else S * damp / c_max), plan)

    # K (v, p) = (A v - D^T p, D v), with D^T p = -grad p * vol = grad(p) as defined above
    K = lambda v, p: (Vel(*(a - b for a, b in zip(visc(v), grad(p)))), div(v) if S is None else div(v) + S * p)

    def precond(rv, rp, ptol):
        v1 = line_solve(rv)
        b = rest = rp - div(v1)
        if S is not None:
            b = damp * b
        b_max = jnp.maximum(jnp.max(jnp.abs(b)), 1e-300)
        phi, n = _pressure_solve(levels, plan, full, (b / b_max).astype(PRE), ptol, pcg_maxiter)
        phi = phi.astype(b.dtype) * (b_max / c_max)
        v = Vel(*(a + m * b for a, m, b in zip(v1, mob, grad(phi))))
        return v, phi + (local * rest if S is None else local * damp * (rest - S * phi)), n

    b_p = jnp.where(full, q * g.vol, 0.0)
    b_v, size_p = zero, jnp.linalg.norm(b_p)
    if held is not None:
        fixed = jnp.where(held, p_held, 0.0)
        b_v = mask(Vel(*(-_d(fixed, ax, h) * g.vol for ax, h in enumerate(g[:3]))))
    if force is not None:
        b_v = mask(Vel(*(a + b for a, b in zip(b_v, force))))
    if S is not None or held is not None:   # flow that the starting pressure would drive, as a second measure of size
        drive = Vel(*(a + b for a, b in zip(b_v, grad(p0)))) if p0 is not None else b_v
        size_p = size_p + jnp.linalg.norm(div(line_solve(drive)))
        if S is not None:
            size_p, b_p = jnp.maximum(size_p, 1e-5 * jnp.linalg.norm(S * p0)), b_p + S * p0
    x_v, x_p, n0 = precond(b_v, b_p, 1e-5)  # generalised Hele-Shaw solution, also sets the scales
    norm = lambda v: jnp.sqrt(sum(jnp.vdot(a, a) for a in v))
    # When nothing flows, the pressure balances the outer forces exactly and only those are left to measure by.
    s_v = 1.0 / jnp.maximum(norm(Vel(*(a + b for a, b in zip(grad(x_p), b_v)))), 1e-5 * norm(b_v))
    s_p = 1.0 / size_p
    if vel0 is not None:
        x_v, x_p = mask(vel0), jnp.where(full, p0, 0.0)

    flat = lambda v, p: jnp.concatenate([*(a.ravel() * s_v for a in v), p.ravel() * s_p])
    k_v, k_p = K(x_v, x_p)
    r_v, r_p = Vel(*(b - a for a, b in zip(k_v, b_v))), b_p - k_p
    N = sum(a.size for a in act) + full.size
    size = [a.size for a in act]

    def split(z):
        out, i = [], 0
        for a, n in zip(act, size):
            out.append(z[i:i + n].reshape(a.shape))
            i += n
        return Vel(*out), z[i:].reshape(full.shape)

    # Steps along M r alone can break down: when K M r is orthogonal to r the step is zero, r stays the same, and so does every later direction.
    # After a step that hardly helped, the space is therefore extended with M q of the last direction q, as GMRES does.
    def body(s):
        xz, r, Z, Q, j, pit, q, stuck = s
        rv, rp = split(jnp.where(stuck, q, r))
        zv, zp, n = precond(Vel(*(a / s_v for a in rv)), rp / s_p, pcg_tol)
        qk = flat(*K(zv, zp))
        z = jnp.concatenate([*(a.ravel() for a in zv), zp.ravel()])
        for _ in range(2):  # orthogonalise twice against the kept directions
            h = Q @ qk
            qk, z = qk - h @ Q, z - h @ Z
        nrm = jnp.linalg.norm(qk)
        qk, z = qk / nrm, z / nrm
        a = jnp.vdot(qk, r)
        k = j % memory
        return xz + a * z, r - a * qk, Z.at[k].set(z), Q.at[k].set(qk), j + 1, pit + n, qk, a**2 < STUCK * jnp.vdot(r, r)

    x0 = jnp.concatenate([*(a.ravel() for a in x_v), x_p.ravel()])
    s = lax.while_loop(lambda s: (jnp.linalg.norm(s[1]) > tol) & (s[4] < maxiter), body,
                       (x0, flat(r_v, r_p), jnp.zeros((memory, N)), jnp.zeros((memory, N)), 0, n0, jnp.zeros(N), jnp.asarray(False)))
    v, p = split(s[0])
    kv, kp = K(v, p)     # true residual, not the recursive one
    res = jnp.linalg.norm(flat(Vel(*(b - a for a, b in zip(kv, b_v))), b_p - kp))
    return Flow(v, p if held is None else p + fixed, s[4], res, s[5])


def solve_flow(cavity, full, q, T, viscosity, g: Spacing, start: Flow | None = None, *, picard=30, picard_tol=1e-5, tol=1e-6, **kw):
    """Shear-thinning flow by successive substitution. Returns (flow, viscosity field, Picard iterations)."""
    rate = shear_rate(start.vel, cavity, full, g) if start is not None else jnp.ones(cavity.shape)
    eta, flow = viscosity(rate, T), start
    for i in range(picard):
        new = solve_stokes(cavity, full, eta, q, g, *((flow.vel, flow.p) if flow is not None else (None, None)), tol=tol, **kw)
        eta_new = viscosity(shear_rate(new.vel, cavity, full, g), T)
        change = float(jnp.max(jnp.where(full, jnp.abs(eta_new / eta - 1), 0.0)))
        flow, eta = new, eta_new
        if change < picard_tol:
            break
    return flow, eta, i + 1

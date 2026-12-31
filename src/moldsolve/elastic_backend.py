"""Warpage and residual stress of a free part: one linear-elastic equilibrium step on the voxel mesh, with JAX-FEM.

The part is given a stress-free strain (shrinkage) and, optionally, the stress it carried in the mould. After release it
deforms until it is in equilibrium. JAX-FEM supplies the elements and their stiffness; the assembled system is solved by
smoothed-aggregation multigrid (pyamg), which knows the rigid-body modes.
"""
from __future__ import annotations

import sys
import types
from typing import NamedTuple

import numpy as np
import scipy.sparse as sp

from .flow3d import Spacing


def _jax_fem():
    """JAX-FEM imports petsc4py at load time, but nothing used here needs it. A stand-in says so if that ever changes."""
    try:
        import petsc4py  # noqa: F401
    except ImportError:
        class Missing(types.ModuleType):
            def __getattr__(self, name):
                if name.startswith("__"):
                    raise AttributeError(name)
                raise RuntimeError("this JAX-FEM function needs petsc4py, which is not installed")

        pkg = types.ModuleType("petsc4py")
        pkg.PETSc = Missing("petsc4py.PETSc")
        sys.modules.update({"petsc4py": pkg, "petsc4py.PETSc": pkg.PETSc})
    import logging
    import jax_fem
    jax_fem.logger.setLevel(logging.WARNING)
    from jax_fem.generate_mesh import Mesh
    from jax_fem.problem import Problem
    return Mesh, Problem


class Warpage(NamedTuple):
    nodes: np.ndarray           # (N, 3), m
    cells: np.ndarray           # (M, 8), node numbers of each filled voxel (HEX8 order)
    displacement: np.ndarray    # (N, 3), m; rigid motion removed
    stress: np.ndarray          # (M, 3, 3), Pa, cell mean
    iterations: int
    residual: float


def voxel_mesh(part, g: Spacing):
    """HEX8 mesh of the True voxels: nodes, connectivity, and the (i, j, k) index of each cell."""
    n = np.array(part.shape) + 1
    ijk = np.argwhere(part)
    corner = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]])
    c = ijk[:, None] + corner
    used, cells = np.unique((c[..., 0] * n[1] + c[..., 1]) * n[2] + c[..., 2], return_inverse=True)
    nodes = np.stack([used // (n[1] * n[2]), used // n[2] % n[1], used % n[2]], 1) * np.array(g[:3])
    return nodes, cells.reshape(-1, 8), ijk


def _slopes(part, a, ijk, sym):
    """Change of `a` across each voxel along x, y and z, (3, M, ...), from the neighbours that belong to the part. The neighbour across a
    symmetry plane has the same value."""
    out = []
    for ax in range(3):
        cut = lambda v, lo, hi: v[tuple(slice(lo, hi) if i == ax else slice(None) for i in range(3))]
        both = cut(part, 1, None) & cut(part, None, -1)
        d = np.where(both.reshape(both.shape + (1,) * (a.ndim - 3)), np.diff(a, axis=ax), 0.0)
        pad = lambda v, lo, hi: np.pad(v, [(lo, hi) if i == ax else (0, 0) for i in range(v.ndim)])[tuple(ijk.T)]
        count = pad(both.astype(int), 1, 0) + pad(both.astype(int), 0, 1)
        count = count + (sym[2 * ax] & (ijk[:, ax] == 0)) + (sym[2 * ax + 1] & (ijk[:, ax] == part.shape[ax] - 1))
        out.append((pad(d, 1, 0) + pad(d, 0, 1)) / np.maximum(count, 1).reshape((-1,) + (1,) * (a.ndim - 3)))
    return np.stack(out)


def rigid_modes(x):
    x = x - x.mean(0)
    B = np.zeros((x.size, 6))
    for a in range(3):
        B[a::3, a] = 1.0
    for m, (a, b) in enumerate(((0, 1), (1, 2), (2, 0))):
        B[a::3, 3 + m], B[b::3, 3 + m] = -x[:, b], x[:, a]
    return np.linalg.qr(B)[0]


def _null(C):
    """Orthonormal basis of the null space of a matrix with six columns."""
    if not len(C):
        return np.eye(C.shape[1])
    _, s, V = np.linalg.svd(C.T @ C)
    return V[s < 1e-10 * max(s.max(), 1e-300)].T


def _solve_along_lines(ml, nodes, g: Spacing, most=64):
    """Let the finest level of the multigrid solve all nodes on a line in the direction of the smallest cell side together. In flat cells these are tied so
    stiffly that smoothing node by node hardly helps: a free strip with cells 160 times as wide as thick had not converged after 2000 iterations; with lines it takes 160."""
    from pyamg.relaxation.smoothing import change_smoothers
    ax = int(np.argmin(g[:3]))
    k = np.rint(nodes / np.array(g[:3])).astype(np.int64)
    a, b = (i for i in range(3) if i != ax)
    order = np.lexsort((k[:, ax], k[:, b], k[:, a]))
    k = k[order]
    first = np.r_[0, np.flatnonzero((np.diff(k[:, a]) != 0) | (np.diff(k[:, b]) != 0)) + 1, len(k)]
    first = np.unique(np.concatenate([np.arange(lo, hi, most) for lo, hi in zip(first[:-1], first[1:])] + [[len(k)]]))
    ml.levels[0].A = ml.levels[0].A.tocsr()
    lines = ("schwarz", {"subdomain": (3 * order[:, None] + np.arange(3)).ravel().astype(np.int32), "subdomain_ptr": (3 * first).astype(np.int32), "sweep": "symmetric"})
    rest = ("block_gauss_seidel", {"sweep": "symmetric"})
    change_smoothers(ml, [lines, rest], [lines, rest])


def warp(part, g: Spacing, shrinkage, *, E, nu, stress0=None, tol=1e-8, maxiter=2000) -> Warpage:
    """part: bool voxels. shrinkage: stress-free linear strain per voxel (negative = contraction), array of the same shape.
    stress0: optional in-mould stress per voxel, (nx, ny, nz, 3, 3). E, nu: scalars or per-voxel arrays.
    Nodes on the symmetry planes of g do not move across them; the result then covers the modelled fraction of the part.
    """
    import jax
    import jax.numpy as jnp
    import pyamg
    Mesh, Problem = _jax_fem()
    part = np.asarray(part, bool)
    nodes, cells, ijk = voxel_mesh(part, g)
    if sp.csgraph.connected_components(sp.coo_matrix((np.ones(cells.size), (np.repeat(np.arange(len(cells)), 8), cells.ravel() + len(cells))), shape=(len(cells) + len(nodes),) * 2), directed=False)[0] > 1:
        raise ValueError("the part has separate pieces")
    pick = lambda a: np.broadcast_to(np.asarray(a, float), part.shape)[tuple(ijk.T)]
    E, nu, e0 = pick(E), pick(nu), pick(shrinkage)
    lam, mu = E * nu / ((1 + nu) * (1 - 2 * nu)), E / (2 * (1 + nu))
    s0 = -(3 * lam + 2 * mu)[:, None, None] * e0[:, None, None] * np.eye(3)
    slope = (-(3 * lam + 2 * mu) * _slopes(part, np.broadcast_to(np.asarray(shrinkage, float), part.shape), ijk, g.sym))[..., None, None] * np.eye(3)
    if stress0 is not None:
        s0 = s0 + np.asarray(stress0)[tuple(ijk.T)]
        slope = slope + _slopes(part, np.asarray(stress0), ijk, g.sym)

    class Elastic(Problem):
        """Trilinear bricks lock in bending: when the brick should curve, it shears instead. Taking each shear strain at the
        middle of its own two directions removes that false shear (assumed-strain element); it still varies along the third.
        Each normal strain also gets a mode that is linear along its own axis, so that the thickness can follow Poisson
        contraction in bending (enhanced strain). Those modes are eliminated inside the element in closed form."""

        def custom_init(self):
            q = np.asarray(self.physical_quad_points[0])
            side = q > q.mean(0)
            self.xi = jnp.asarray(np.where(side, 1.0, -1.0))
            self.average = {(a, b): jnp.asarray((side[:, None, 3 - a - b] == side[None, :, 3 - a - b]) / 4.0) for a, b in ((0, 1), (0, 2), (1, 2))}

        def get_universal_kernel(self):
            def energy(u_flat, grads, JxW, lam, mu, s0):
                du = jnp.einsum("ni,qnj->qij", self.unflatten_fn_dof(u_flat)[0], grads)
                e = 0.5 * (du + du.swapaxes(1, 2))
                for (a, b), M in self.average.items():
                    m = M @ e[:, a, b]
                    e = e.at[:, a, b].set(m).at[:, b, a].set(m)
                n = jnp.diagonal(e, axis1=1, axis2=2)
                force = lam[:, None] * n.sum(1, keepdims=True) + 2 * mu[:, None] * n + jnp.diagonal(s0, axis1=1, axis2=2)
                amp = -jnp.sum(JxW[:, None] * self.xi * force, 0) / jnp.sum(JxW[:, None] * (lam + 2 * mu)[:, None], 0)
                e = e + (self.xi * amp)[:, :, None] * jnp.eye(3)
                tr = jnp.trace(e, axis1=1, axis2=2)
                return jnp.sum(JxW * (0.5 * lam * tr**2 + mu * jnp.sum(e * e, (1, 2)) + jnp.sum(s0 * e, (1, 2))))

            return lambda u_flat, x, grads, JxW, v_grads_JxW, *a: jax.grad(energy)(u_flat, grads, JxW[0], *a)

    prob = Elastic(Mesh(nodes, cells, ele_type="HEX8"), vec=3, dim=3, ele_type="HEX8")
    nq = prob.fes[0].num_quads
    per_quad = lambda a: jnp.repeat(jnp.asarray(a)[:, None], nq, axis=1)
    s0_q = per_quad(s0) + jnp.einsum("acij,qa->cqij", jnp.asarray(slope), prob.xi / (2 * np.sqrt(3)))      # linear inside each voxel
    prob.internal_vars = [per_quad(lam), per_quad(mu), s0_q]
    b = -np.asarray(prob.newton_update([jnp.zeros((len(nodes), 3))])[0]).ravel()     # linear, so one Newton step is the solution
    A = sp.csr_matrix((np.asarray(prob.V), (prob.I, prob.J)), shape=(b.size, b.size)).tobsr((3, 3))
    B = rigid_modes(nodes)
    fixed = np.zeros((len(nodes), 3), bool)
    for ax in range(3):
        for side, end in ((2 * ax, 0.0), (2 * ax + 1, part.shape[ax] * g[ax])):
            fixed[:, ax] |= g.sym[side] & (np.abs(nodes[:, ax] - end) < 1e-6 * g[ax])
    fixed = fixed.ravel()
    near, B = B, B @ _null(B[fixed])                                                 # rigid motions that the planes still allow
    if fixed.any():
        keep = sp.diags((~fixed).astype(float))
        A = (keep @ A.tocsr() @ keep + sp.diags(fixed * A.diagonal())).tobsr((3, 3))
        b = np.where(fixed, 0.0, b)
        near = np.where(fixed[:, None], 0.0, near)
    if np.linalg.norm(B.T @ b) > 1e-6 * np.linalg.norm(b) * np.sqrt(6) and np.linalg.norm(b) > 0:
        raise RuntimeError("the load is not self-equilibrated")
    u, its = np.zeros(b.size), []
    if np.linalg.norm(b) > 0:
        # The free rigid motions are zero modes of the coarsest matrix, up to rounding (1e-13 of the largest with a million unknowns; the smallest true
        # one is about 1e-3). The default cut-off of pinv lies within that rounding and now and then inverted one of them.
        ml = pyamg.smoothed_aggregation_solver(A, B=near, symmetry="symmetric", strength=("symmetric", {"theta": 0.0}), max_coarse=300, coarse_solver=("pinv", {"rtol": 1e-10}))
        if max(g[:3]) > 4 * min(g[:3]) and len(ml.levels) > 1:
            _solve_along_lines(ml, nodes, g)
        u = ml.solve(b, tol=tol, maxiter=maxiter, accel="cg", residuals=its)
        u -= B @ (B.T @ u)                                                           # the system only fixes u up to a rigid motion
    res = np.linalg.norm(b - A @ u) / max(np.linalg.norm(b), 1e-300)
    if res > 100 * tol and np.linalg.norm(b) > 0:
        raise RuntimeError(f"elastic solve did not converge: relative residual {res:.1e}")
    u = u.reshape(-1, 3)
    grads = np.einsum("cni,cqnj->cqij", u[cells], np.asarray(prob.fes[0].shape_grads))
    e = 0.5 * (grads + grads.swapaxes(-1, -2)).mean(1)
    sig = lam[:, None, None] * np.trace(e, axis1=1, axis2=2)[:, None, None] * np.eye(3) + 2 * mu[:, None, None] * e + s0
    return Warpage(nodes, cells, u, sig, len(its), float(res))


def release(part, g: Spacing, packed, eos, glass, T_room, *, give=0.0, **kw) -> Warpage:
    """Ejection and cooling to T_room of a part packed with a glass (pack3d.pack): one elastic step from the stress and the mass of every voxel.
    The part must be cold at ejection, because nothing relaxes any more here. Voxels keep their deviatoric stress; how much they shrink follows
    from the volume that their mass has without pressure at T_room. Displacements count from the cavity, so what the part had already come off the wall is included."""
    K, G = 1.0 / float(eos.compressibility(0.0, T_room)), sum(glass.G)
    slack = np.zeros((*part.shape, 3, 3)) if packed.slack is None else packed.slack
    gone = np.trace(slack, axis1=-2, axis2=-1)
    solid_volume = packed.mass / g.vol * float(eos.v(0.0, T_room)) / ((1.0 - packed.void) * (1.0 + give * np.maximum(packed.p, 0.0)) * (1.0 - gone))
    shrink = np.where(part, np.cbrt(np.where(part, solid_volume, 1.0)) - 1.0, 0.0)
    stress = packed.stress + (K - 2 * G / 3) * gone[..., None, None] * np.eye(3) + 2 * G * slack
    return warp(part, g, shrink, E=9 * K * G / (3 * K + G), nu=(3 * K - 2 * G) / (2 * (3 * K + G)), stress0=stress, **kw)


def form_error(w, g):
    """Displacement left after the best rigid motion and uniform scaling: what a mould cut larger by one factor cannot correct.
    Nodes on a symmetry plane count for half. Returns the factor, the rest, and the weights."""
    n, free = np.ones(len(w.nodes)), []
    for ax in range(3):
        if g.sym[2 * ax]:
            n = n * np.where(w.nodes[:, ax] < 1e-3 * g[ax], 0.5, 1.0)
        else:
            free.append(ax)
    x = w.nodes - np.array([(n * w.nodes[:, i]).sum() / n.sum() if i in free else 0.0 for i in range(3)])
    modes = [x / np.abs(x).max()] + [np.eye(3)[i] * np.ones((len(x), 1)) for i in free]
    for i in free:
        for j in free:
            if i < j:                                       # rotation in the plane of two directions without symmetry
                r = np.zeros_like(x)
                r[:, i], r[:, j] = -x[:, j], x[:, i]
                modes.append(r / np.abs(x).max())
    A, sq = np.stack([m.ravel() for m in modes], 1), np.repeat(np.sqrt(n), 3)
    c = np.linalg.lstsq(A * sq[:, None], w.displacement.ravel() * sq, rcond=None)[0]
    return c[0] / np.abs(x).max(), w.displacement - (A @ c).reshape(-1, 3), n

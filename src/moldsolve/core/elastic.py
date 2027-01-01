"""Linear-elastic equilibrium of a free part on its voxels: conjugate gradients with geometric multigrid.

The element is the one of moldsolve.reference.jaxfem: a trilinear brick whose shear strains are taken at the middle of their own two directions, and whose normal strains
have one more mode each, linear along its own axis and eliminated inside the element. Every coarse brick is made of up to eight (or, for flat cells, two or four) finer ones,
and its stiffness is theirs, seen through the interpolation. The coarsest level is factorised.
"""
import math
from typing import NamedTuple

import numpy as np
import scipy.linalg
import scipy.ndimage
import scipy.sparse as sp
import scipy.sparse.linalg as spl
import warp as wp

from .device import Device

F, D = wp.float32, wp.float64
V3, V3D = wp.vec3f, wp.vec3d
AI, AB = wp.array(dtype=int), wp.array(dtype=wp.uint8)
AV, AVD, AM, AMD, AD = wp.array(dtype=V3), wp.array(dtype=V3D), wp.array(dtype=wp.mat33f), wp.array(dtype=wp.mat33d), wp.array(dtype=D)
BITS = np.array([[a & 1, a >> 1 & 1, a >> 2 & 1] for a in range(8)])        # corner a of a brick: upper side along x, y, z
PAIRS = ((0, 1), (0, 2), (1, 2))
COARSEST = 6000             # nodes that are left to the direct solver


def isotropic(E, nu):
    """Stiffness (..., 6, 6) for strains xx, yy, zz, xy, xz, yz with the shear angles."""
    E, nu = np.broadcast_arrays(np.asarray(E, float), np.asarray(nu, float))
    lam, mu = E * nu / ((1 + nu) * (1 - 2 * nu)), E / (2 * (1 + nu))
    C = np.zeros((*E.shape, 6, 6))
    C[..., :3, :3] = lam[..., None, None]
    for i in range(6):
        C[..., i, i] += 2 * mu if i < 3 else mu
    return C


def shapes(h):
    """Strain of a brick at its eight Gauss points, (8, 6, 24), and the positions of these points, -1 or 1."""
    at, s = 2.0 * BITS - 1, 2.0 * BITS - 1
    N = [(1 + s[None, :, a] * at[:, None, a] / math.sqrt(3)) / 2 for a in range(3)]
    grad = np.stack([s[:, a] / h[a] * np.prod([N[b] for b in range(3) if b != a], 0) for a in range(3)], -1)      # (point, corner, direction)
    B = np.zeros((8, 6, 8, 3))
    for a in range(3):
        B[:, a, :, a] = grad[..., a]
    for k, (a, b) in enumerate(PAIRS):
        c = 3 - a - b
        same = (at[:, None, c] == at[None, :, c]) / 4.0
        B[:, 3 + k, :, a], B[:, 3 + k, :, b] = same @ grad[..., b], same @ grad[..., a]
    return B.reshape(8, 6, 24), at


def bricks(h, C):
    """Stiffness (m, 24, 24) for materials C (m, 6, 6), and the forces (m, 24, 4, 6) on the corners from a stress: its mean, and its change across the brick along x, y, z."""
    B, at = shapes(h)
    w, V = np.prod(h) / 8, np.prod(h)
    CB = np.einsum("mij,qjk->mqik", C, B)
    G = w * np.einsum("qn,mqnk->mnk", at, CB[:, :, :3])
    stiff = V * np.einsum("mnn->mn", C[:, :3, :3])
    K = w * np.einsum("qik,mqil->mkl", B, CB) - np.einsum("mnk,mn,mnl->mkl", G, 1 / stiff, G)
    part = np.concatenate([np.ones((8, 1)), at / (2 * math.sqrt(3))], 1)                                         # stress at point q = part[q] @ (mean, slopes)
    L = np.broadcast_to(w * np.einsum("qik,qs->ksi", B, part), (len(C), 24, 4, 6)).copy()
    for n in range(3):
        L[:, :, 1 + n, n] -= G[:, n] / stiff[:, n, None] * V / (2 * math.sqrt(3))
    return K, L


class Level(NamedTuple):
    box: np.ndarray         # bool, bricks
    h: tuple
    node: np.ndarray        # (n + 1 per axis) number of every node, -1 for none
    at: np.ndarray          # (N, 3) position of the nodes
    corner: np.ndarray      # (M, 8) nodes of the bricks
    around: np.ndarray      # (N, 8) brick of which the node is corner k, or -1
    fixed: np.ndarray       # (N, 3) bool


def level(box, h, sym, whole) -> Level:
    """whole: size of the modelled box along each axis. Nodes on its planes of symmetry do not move across them."""
    p = np.pad(box, 1)
    near = np.zeros(tuple(n + 1 for n in box.shape), bool)
    cut = lambda b: tuple(slice(1 - i, p.shape[a] - i) for a, i in enumerate(b))
    for b in BITS:
        near |= p[cut(b)]
    node = np.where(near, np.cumsum(near).reshape(near.shape) - 1, -1).astype(np.int32)
    brick = np.pad(np.where(box, np.cumsum(box).reshape(box.shape) - 1, -1), 1, constant_values=-1).astype(np.int32)
    at, ijk = np.argwhere(near).astype(np.int32), np.argwhere(box)
    corner = np.stack([node[tuple((ijk + b).T)] for b in BITS], 1)
    around = np.stack([brick[cut(b)][near] for b in BITS], 1)
    fixed = np.zeros((len(at), 3), bool)
    for a in range(3):
        x = at[:, a] * h[a]
        fixed[:, a] = (sym[2 * a] & (at[:, a] == 0)) | (sym[2 * a + 1] & (np.abs(x - whole[a]) < 1e-6 * h[a]))
    return Level(box, tuple(h), node, at, corner, around, fixed)


def halve(a: Level, axes):
    """The next coarser bricks."""
    box = a.box
    for ax in range(3):
        if axes[ax]:
            b = np.pad(box, [(0, box.shape[ax] % 2) if i == ax else (0, 0) for i in range(3)])
            box = np.take(b, range(0, b.shape[ax], 2), ax) | np.take(b, range(1, b.shape[ax], 2), ax)
    return box, tuple(h * (2 if on else 1) for h, on in zip(a.h, axes))


def family(axes):
    """For a finer brick at every position inside a coarser one: its corners from the corners of the coarse one, (8, 24, 24). Positions along axes that are not halved do not occur."""
    P = np.zeros((8, 8, 8))
    for p, at in enumerate(BITS):
        for c, b in enumerate(BITS):
            x = [(at[i] + b[i]) / 2 if axes[i] else b[i] for i in range(3)]
            for k, d in enumerate(BITS):
                P[p, c, k] = np.prod([x[i] if d[i] else 1 - x[i] for i in range(3)])
    return np.einsum("pck,ij->pcikj", P, np.eye(3)).reshape(8, 24, 24)


def links(fine: Level, coarse: Level, axes):
    """parents: (N, 8) coarse nodes of which a fine node is the mean (the same one more than once where it lies on it). children: (n, 27) the other way round, -1 for none."""
    lo = np.where(axes, fine.at // 2, fine.at)
    hi = np.where(axes, (fine.at + 1) // 2, fine.at)
    parents = np.stack([coarse.node[tuple(np.where(b, hi, lo).T)] for b in BITS], 1)
    pad = np.pad(fine.node, 1, constant_values=-1)
    steps = [(i, j, k) for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)]
    middle = np.where(axes, 2 * coarse.at, coarse.at)
    children, weight = np.full((len(coarse.at), 27), -1, np.int32), np.zeros(27, np.float32)
    for m, s in enumerate(steps):
        if all(on or d == 0 for on, d in zip(axes, s)):
            q = middle + np.array(s) + 1
            ok = (q < pad.shape).all(1)
            children[ok, m] = pad[tuple(q[ok].T)]
            weight[m] = 0.5 ** sum(map(abs, s))
    return parents.astype(np.int32), children, weight


@wp.kernel(enable_backward=False)
def multiply(o: int, corner: AI, around: AI, kind: AI, K: AM, fixed: AB, x: AV, y: AV):
    """y = A x. kind: number of the stiffness of a brick."""
    i = o + wp.tid()
    s = V3()
    for k in range(8):
        e = around[8 * i + k]
        if e >= 0:
            m = 64 * kind[e] + 8 * k
            for b in range(8):
                s += K[m + b] * x[corner[8 * e + b]]
    y[i] = free(fixed[i], s)


@wp.kernel(enable_backward=False)
def multiply_64(o: int, corner: AI, around: AI, kind: AI, K: AMD, fixed: AB, x: AVD, y: AVD):
    i = o + wp.tid()
    s = V3D()
    for k in range(8):
        e = around[8 * i + k]
        if e >= 0:
            m = 64 * kind[e] + 8 * k
            for b in range(8):
                s += K[m + b] * x[corner[8 * e + b]]
    f = int(fixed[i])
    for a in range(3):
        if (f >> a) & 1 == 1:
            s[a] = D(0.0)
    y[i] = s


@wp.func
def free(fixed: wp.uint8, v: V3) -> V3:
    f = int(fixed)
    w = V3(v)
    for a in range(3):
        if (f >> a) & 1 == 1:
            w[a] = F(0.0)
    return w


@wp.kernel(enable_backward=False)
def smooth_first(o: int, di: AM, c: F, r: AV, d: AV, x: AV, fresh: int):
    """First step of a Chebyshev polynomial."""
    i = o + wp.tid()
    v = c * (di[i] * r[i])
    d[i] = v
    if fresh == 1:
        x[i] = v
    else:
        x[i] = x[i] + v


@wp.kernel(enable_backward=False)
def smooth_next(o: int, di: AM, a: F, c: F, Ad: AV, r: AV, d: AV, x: AV):
    i = o + wp.tid()
    q = r[i] - Ad[i]
    r[i] = q
    v = a * d[i] + c * (di[i] * q)
    d[i] = v
    x[i] = x[i] + v


@wp.kernel(enable_backward=False)
def minus(o: int, b: AV, Ax: AV, r: AV):
    i = o + wp.tid()
    r[i] = b[i] - Ax[i]


@wp.kernel(enable_backward=False)
def restrict(o: int, children: AI, weight: wp.array(dtype=F), fixed: AB, r: AV, b: AV):
    i = o + wp.tid()
    s = V3()
    for m in range(27):
        c = children[27 * i + m]
        if c >= 0:
            s += weight[m] * r[c]
    b[i] = free(fixed[i], s)


@wp.kernel(enable_backward=False)
def prolong(o: int, parents: AI, fixed: AB, e: AV, x: AV):
    i = o + wp.tid()
    s = V3()
    for m in range(8):
        s += e[parents[8 * i + m]]
    x[i] = x[i] + free(fixed[i], F(0.125) * s)


@wp.kernel(enable_backward=False)
def dots(o: int, n: int, size: int, a: AVD, b: AVD, c: AVD, out: AVD):
    """Sums over blocks: a.b, a.a, a.c"""
    j = o + wp.tid()
    s = V3D()
    for i in range(j * size, wp.min((j + 1) * size, n)):
        s += V3D(wp.dot(a[i], b[i]), wp.dot(a[i], a[i]), wp.dot(a[i], c[i]))
    out[j] = s


@wp.kernel(enable_backward=False)
def advance(o: int, par: AD, p: AVD, q: AVD, x: AVD, r: AVD, last: AVD, r4: AV):
    """par[0]: length of the step."""
    i = o + wp.tid()
    x[i] = x[i] + par[0] * p[i]
    last[i] = r[i]
    v = r[i] - par[0] * q[i]
    r[i] = v
    r4[i] = V3(F(v[0] * par[2]), F(v[1] * par[2]), F(v[2] * par[2]))


@wp.kernel(enable_backward=False)
def widen(o: int, z4: AV, z: AVD):
    i = o + wp.tid()
    z[i] = V3D(D(z4[i][0]), D(z4[i][1]), D(z4[i][2]))


@wp.kernel(enable_backward=False)
def turn(o: int, par: AD, z: AVD, p: AVD):
    i = o + wp.tid()
    p[i] = z[i] + par[1] * p[i]


def rigid(x):
    x = x - x.mean(0)
    B = np.zeros((x.size, 6))
    for a in range(3):
        B[a::3, a] = 1.0
    for m, (a, b) in enumerate(((0, 1), (1, 2), (2, 0))):
        B[a::3, 3 + m], B[b::3, 3 + m] = -x[:, b], x[:, a]
    return B


def allowed(B, fixed):
    """Orthonormal basis of the rigid motions that leave the fixed components at rest."""
    B = np.linalg.qr(B)[0]
    if fixed.any():
        _, s, V = np.linalg.svd(B[fixed].T @ B[fixed])
        B = B @ V[s < 1e-10 * max(s.max(), 1e-300)].T
    return B


class Elastic:
    """Stiffness of a part and the means to solve with it. C: (m, 6, 6) materials, kind: box of the material of every brick (None: all 0)."""

    def __init__(self, part, h, sym, C, kind=None, *, device=None, degree=2, coarsest=COARSEST):
        dev = self.dev = device or Device()
        whole = [n * a for n, a in zip(part.shape, h)]
        top = self.top = level(np.asarray(part, bool), h, sym, whole)
        self.K, self.L = bricks(h, C)
        self.kind = np.zeros(len(top.corner), np.int32) if kind is None else np.asarray(kind, np.int32)[top.box]
        self.levels, self.parts, self.axes = [top], [], []
        K, number = self.K, self.kind
        mats = [(K, number)]
        while len(self.levels[-1].at) > coarsest:
            a = self.levels[-1]
            axes = [x < 1.9 * min(a.h) and n > 1 for x, n in zip(a.h, a.box.shape)]
            if not any(axes):                                   # one layer of flat cells
                axes = [x < 1.9 * min(y for y, n in zip(a.h, a.box.shape) if n > 1) and n > 1 for x, n in zip(a.h, a.box.shape)]
            box, hc = halve(a, axes)
            b = level(box, hc, sym, whole)
            ijk = np.argwhere(a.box)
            up = np.where(axes, ijk // 2, ijk)
            index = np.where(box, np.cumsum(box).reshape(box.shape) - 1, -1)
            parent, pos = index[tuple(up.T)], (np.where(axes, ijk % 2, 0) * [1, 2, 4]).sum(1)
            P = family(axes)
            new = np.zeros((len(b.corner), 24, 24), np.float32)
            if len(K) * 8 < 4096:                               # few different bricks: combine their images
                seen = np.einsum("pki,mkl,plj->mpij", P, K, P, optimize=True).reshape(-1, 576)
                which = sp.csr_matrix((np.ones(len(parent)), (parent, 8 * number + pos)), shape=(len(new), len(seen)))
                new = (which @ seen).reshape(-1, 24, 24)
            else:
                for p in range(8):
                    m = pos == p
                    if m.any():                                 # at most one child at each position
                        new[parent[m]] += P[p].T.astype(np.float32) @ K[number[m]].astype(np.float32) @ P[p].astype(np.float32)
            K, number = new, np.arange(len(new), dtype=np.int32)
            mats.append((K, number))
            self.levels.append(b), self.axes.append(axes)
        self.mats, self.degree = mats, degree
        self._direct(*mats[-1])
        self._upload()

    def _direct(self, K, number):
        a = self.levels[-1]
        dof = (3 * a.corner[:, :, None] + np.arange(3)).reshape(len(a.corner), 24)
        n, fixed = 3 * len(a.at), a.fixed.ravel()
        A = sp.coo_matrix((np.asarray(K, float)[number].ravel(), (np.repeat(dof, 24, 1).ravel(), np.tile(dof, (1, 24)).ravel())), shape=(n, n)).tocsr()
        B = allowed(rigid(a.at * np.array(a.h)), fixed)
        hold = fixed.copy()
        if B.shape[1]:                                          # as many components held as there are free rigid motions; a balanced load gives no force there
            hold[scipy.linalg.qr(np.where(hold[:, None], 0.0, B).T, pivoting=True, mode="r")[1][:B.shape[1]]] = True
        keep = np.flatnonzero(~hold)
        lu = spl.splu(A[keep][:, keep].tocsc(), permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0, options={"SymmetricMode": True})

        def solve(b):
            b = np.asarray(b, float).ravel()
            b = b - B @ (B.T @ b)
            x = np.zeros(n)
            x[keep] = lu.solve(b[keep])
            return (x - B @ (B.T @ x)).reshape(-1, 3)
        self.direct = solve

    def _upload(self):
        dev = self.dev
        blocks = lambda K: K.reshape(-1, 8, 3, 8, 3).transpose(0, 1, 3, 2, 4).reshape(-1, 3, 3)
        self.data = []
        for i, (a, (K, number)) in enumerate(zip(self.levels, self.mats)):
            n, bits = len(a.at), (a.fixed * [1, 2, 4]).sum(1).astype(np.uint8)
            d = {"n": n, "corner": dev.array(a.corner.ravel(), int), "around": dev.array(a.around.ravel(), int), "kind": dev.array(number, int), "fixed": dev.array(bits, wp.uint8)}
            if i == 0:
                d["K8"] = dev.array(blocks(K), wp.mat33d)
            if i < len(self.levels) - 1:
                d["K"] = dev.array(blocks(K).astype(np.float32), wp.mat33f)
                diag = np.zeros((n, 3, 3))
                own = np.asarray(K).reshape(-1, 8, 3, 8, 3)[:, range(8), :, range(8)]       # (8, m, 3, 3)
                for k in range(8):
                    m = a.around[:, k] >= 0
                    diag[m] += own[k][number[a.around[m, k]]]
                free_ = (~a.fixed).astype(float)
                diag = diag * free_[:, :, None] * free_[:, None, :] + np.eye(3) * (1 - free_)[:, None, :] * np.trace(diag, axis1=1, axis2=2)[:, None, None]
                d["di"] = dev.array((np.linalg.inv(diag) * free_[:, :, None]).astype(np.float32), wp.mat33f)
                parents, children, weight = links(a, self.levels[i + 1], self.axes[i])
                d |= {"parents": dev.array(parents.ravel(), int), "children": dev.array(children.ravel(), int), "weight": dev.array(weight, F)}
            d |= {k: dev.zeros(n, V3) for k in ("x", "b", "r", "d", "Ad")}
            self.data.append(d)
        for d in self.data[:-1]:
            self._bounds(d)
        if len(self.data) > 1:
            self.down, self.up = dev.program(self._down), dev.program(self._up)
        n = self.data[0]["n"]
        self.block = 1024
        self.sums = dev.zeros(math.ceil(n / self.block), V3D)
        self.v = {k: dev.zeros(n, V3D) for k in ("x", "r", "last", "z", "p", "q")}
        self.par = dev.zeros(3)
        a, v, run = self.data[0], self.v, dev.run
        self.do = {"Ap": dev.program(lambda: (run(multiply_64, n, [a["corner"], a["around"], a["kind"], a["K8"], a["fixed"], v["p"]], [v["q"]]), dev.blocks(dots, n, self.block, [v["p"], v["q"], v["q"]], [self.sums]))),
                   "step": dev.program(lambda: run(advance, n, [self.par, v["p"], v["q"]], [v["x"], v["r"], v["last"], a["b"]])),
                   "rz": dev.program(lambda: (run(widen, n, [a["x"]], [v["z"]]), dev.blocks(dots, n, self.block, [v["r"], v["z"], v["z"]], [self.sums]))),
                   "lz": dev.program(lambda: dev.blocks(dots, n, self.block, [v["z"], v["last"], v["last"]], [self.sums])),
                   "rr": dev.program(lambda: dev.blocks(dots, n, self.block, [v["r"], v["r"], v["r"]], [self.sums])),
                   "turn": dev.program(lambda: run(turn, n, [self.par, v["z"]], [v["p"]]))}

    def _times(self, d, x, y):
        self.dev.run(multiply, d["n"], [d["corner"], d["around"], d["kind"], d["K"], d["fixed"], x], [y])

    def _bounds(self, d):
        """Largest eigenvalue of the matrix times the inverse of its diagonal blocks."""
        rng = np.random.default_rng(0)
        d["d"].assign(rng.standard_normal((d["n"], 3)).astype(np.float32))

        def once():
            self._times(d, d["d"], d["Ad"])
            self.dev.run(smooth_first, d["n"], [d["di"], 1.0, d["Ad"]], [d["r"], d["x"], 1])
        step, top = self.dev.program(once), 1.0
        for _ in range(12):
            step()
            x = d["x"].numpy()
            top = float(np.linalg.norm(x) / max(np.linalg.norm(d["d"].numpy()), 1e-30))
            d["d"].assign(x / max(np.abs(x).max(), 1e-30))
        d["top"] = 1.15 * top

    def _smooth(self, d, fresh):
        """Polynomial that damps the upper part of the spectrum; symmetric in the energy of the matrix."""
        run, n, hi, lo = self.dev.run, d["n"], d["top"], d["top"] / 8
        mid, half = (hi + lo) / 2, (hi - lo) / 2
        s = mid / half
        rho = 1 / s
        run(smooth_first, n, [d["di"], 1 / mid, d["r"]], [d["d"], d["x"], int(fresh)])
        for _ in range(self.degree - 1):
            new = 1 / (2 * s - rho)
            self._times(d, d["d"], d["Ad"])
            run(smooth_next, n, [d["di"], new * rho, 2 * new / half, d["Ad"]], [d["r"], d["d"], d["x"]])
            rho = new

    def _rest(self, d):
        self._times(d, d["x"], d["Ad"])
        self.dev.run(minus, d["n"], [d["b"], d["Ad"]], [d["r"]])

    def _down(self):
        for d, e in zip(self.data, self.data[1:]):
            self.dev.copy(d["r"], d["b"])
            self._smooth(d, True)
            self._rest(d)
            self.dev.run(restrict, e["n"], [d["children"], d["weight"], e["fixed"], d["r"]], [e["b"]])

    def _up(self):
        for d, e in list(zip(self.data, self.data[1:]))[::-1]:
            self.dev.run(prolong, d["n"], [d["parents"], d["fixed"], e["x"]], [d["x"]])
            self._rest(d)
            self._smooth(d, False)

    def _precondition(self):
        """data[0]: x from b."""
        last = self.data[-1]
        if len(self.data) > 1:
            self.down()
        last["x"].assign(self.direct(last["b"].numpy()).astype(np.float32))
        if len(self.data) > 1:
            self.up()

    def solve(self, b, tol=1e-8, maxiter=500):
        """Displacements (N, 3) for the forces b, without rigid motion; iterations; relative residual."""
        b = np.where(self.top.fixed, 0.0, b)
        B = allowed(rigid(self.top.at * np.array(self.top.h)), self.top.fixed.ravel())
        size = float(np.linalg.norm(b))
        if size == 0:
            return np.zeros_like(b), 0, 0.0
        if np.linalg.norm(B.T @ b.ravel()) > 1e-6 * size * math.sqrt(6):
            raise RuntimeError("the load is not self-equilibrated")
        v, do, par = self.v, self.do, np.zeros(3)
        v["x"].zero_(), v["p"].zero_(), v["r"].assign(b), v["last"].assign(b)
        par[2] = 1 / np.abs(b).max()
        self.data[0]["b"].assign((b * par[2]).astype(np.float32))
        old, it, res = 1.0, 0, 1.0
        total = lambda: self.sums.numpy().sum(0)
        while it < maxiter:
            self._precondition()
            do["rz"]()
            rz, rr, _ = total()
            if it:
                do["lz"]()
                par[1] = (rz - total()[0]) / old                # the preconditioner works in single precision, so it is not quite the same every time
            old = rz
            self.par.assign(par)
            do["turn"](), do["Ap"]()
            par[0] = rz / total()[0]
            self.par.assign(par)
            do["step"](), do["rr"]()
            it, res = it + 1, math.sqrt(total()[1]) / size
            if not res > tol:
                break
        u = v["x"].numpy().astype(float)
        u = u - (B @ (B.T @ u.ravel())).reshape(-1, 3)
        return u, it, res


HEX8 = [0, 1, 3, 2, 4, 5, 7, 6]             # corners in the order of files and of moldsolve.reference.jaxfem


def warp(part, g, shrinkage, *, E=None, nu=None, stiffness=None, stress0=None, tol=1e-8, maxiter=2000, device=None):
    """The same as moldsolve.reference.jaxfem.warp, without JAX-FEM. stiffness, instead of E and nu: materials (m, 6, 6) and the box of the number of every cell's material."""
    from ..warpage import Warpage, slopes
    part = np.asarray(part, bool)
    if scipy.ndimage.label(part)[1] > 1:
        raise ValueError("the part has separate pieces")
    ijk = np.argwhere(part)
    pick = lambda a: np.broadcast_to(np.asarray(a, float), part.shape)[part]
    if stiffness is not None:
        C, kind = stiffness
    elif np.ndim(E) or np.ndim(nu):
        kinds, number = np.unique(np.stack([pick(E), pick(nu)], 1), axis=0, return_inverse=True)
        kind = np.zeros(part.shape, np.int32)
        kind[part] = number.ravel()
    else:
        kinds, kind = np.array([[E, nu]], float), None
    if stiffness is None:
        C = isotropic(*kinds.T)
    S = Elastic(part, g[:3], g.sym, C, kind, device=device)
    e0 = np.zeros((*part.shape, 6))
    e0[..., :3] = np.broadcast_to(np.asarray(shrinkage, float), part.shape)[..., None]
    voigt = lambda a: np.stack([a[..., i, j] for i, j in ((0, 0), (1, 1), (2, 2), *PAIRS)], -1)
    fields = lambda q: np.concatenate([q[part][:, None], slopes(part, q, ijk, g.sym).transpose(1, 0, 2)], 1)      # mean, and change across the brick
    a = fields(e0)
    a = a @ -C[0] if kind is None else -np.einsum("eij,ekj->eki", C[S.kind], a)
    if stress0 is not None:
        a = a + fields(voigt(np.asarray(stress0, float)))
    f = np.zeros((len(ijk), 24))
    order = np.argsort(S.kind, kind="stable")
    for on in np.split(order, np.flatnonzero(np.diff(S.kind[order])) + 1):            # the cells of one material
        f[on] = a[on].reshape(-1, 24) @ S.L[S.kind[on[0]]].reshape(24, 24).T
    corner, n = S.top.corner, len(S.top.at)
    b = -np.stack([np.bincount(corner.ravel(), f[:, i::3].ravel(), minlength=n) for i in range(3)], 1)
    u, its, res = S.solve(b, tol, maxiter)
    if res > 100 * tol:
        raise RuntimeError(f"elastic solve did not converge: relative residual {res:.1e}")
    e = u[corner].reshape(-1, 24) @ shapes(g[:3])[0].mean(0).T
    sig = a[:, 0] + (e @ C[0] if kind is None else np.einsum("eij,ej->ei", C[S.kind], e))
    full = np.zeros((len(ijk), 3, 3))
    for k, (i, j) in enumerate(((0, 0), (1, 1), (2, 2), *PAIRS)):
        full[:, i, j] = full[:, j, i] = sig[:, k]
    return Warpage(S.top.at * np.array(g[:3]), corner[:, HEX8], u, full, its, res)

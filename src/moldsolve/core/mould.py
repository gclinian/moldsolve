"""Temperature of the mould over repeated cycles, on a GPU or on all cores of a CPU. moldsolve.mould makes the grid.

In every cycle the part appears at melt temperature, gives its heat to the steel, and is taken out; the mould then stays open. The field that repeats from cycle to cycle is found by
correcting the start field with the steady state of the cycle average, which removes the slow warming-up of the mould in a few cycles instead of dozens.

The temperature is kept in double precision; every time step solves for a correction in single precision, by conjugate gradients. Small steps need only the diagonal as
preconditioner, long ones and the steady corrections between the cycles a multigrid cycle. The first cycles take long time steps, because all they have to do is to warm up the steel.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import warp as wp

from ..mould import PART, STEEL, Mould, conductances, time_steps
from .grid import CAVITY, coarsen, number
from .multigrid import KERNELS, Multigrid

F, D = wp.float32, wp.float64
V3, V2 = wp.vec3f, wp.vec2d
AF, AD, AI, AV3, A2 = wp.array(dtype=F), wp.array(dtype=D), wp.array(dtype=wp.int32), wp.array(dtype=V3), wp.array(dtype=V2)
C4 = KERNELS[1][1]
AC = wp.array(dtype=C4)
FAR = 100.0             # condition number from which a multigrid cycle pays
# Scalars that the kernels share: 1 / time step (0: steady), r.z, p.q, beta, sum of r^2, largest r in kelvin
RATE, RZ, PQ, BETA, SQUARES, LARGEST = range(6)


# ---------------------------------------------------------------- conjugate gradients


@wp.kernel(enable_backward=False)
def load(o: int, k: AV3, film: AF, cap: AF, par: AD, c: AC, s: AF):
    i = o + wp.tid()
    s[i] = film[i] + cap[i] * F(par[RATE])
    c[i] = C4(k[i][0], k[i][1], k[i][2], F(0.0))


@wp.func
def beside(nb: AI, i: int, n: int, side: int) -> int:
    return nb[i + side * n]


@wp.func
def around(i: int, n: int, c: AC, nb: AI, x: AF) -> F:
    a, b, e = nb[i + n], nb[i + 3 * n], nb[i + 5 * n]
    return c[i][0] * x[nb[i]] + c[a][0] * x[a] + c[i][1] * x[nb[i + 2 * n]] + c[b][1] * x[b] + c[i][2] * x[nb[i + 4 * n]] + c[e][2] * x[e]


@wp.kernel(enable_backward=False)
def residual(o: int, n: int, c: AC, film: AF, pull: AF, cap: AF, extra: AF, nb: AI, par: AD, T: AD, old: AD, r: AF):
    """Heat that flows into every cell, less what its warming takes up."""
    i = o + wp.tid()
    q = D(0.0)
    if c[i][3] > F(0.0):
        t = T[i]
        q = D(pull[i]) + D(extra[i]) - D(film[i]) * t - D(cap[i]) * par[RATE] * (t - old[i])
        for ax in range(3):
            lo, hi = beside(nb, i, n, 2 * ax), beside(nb, i, n, 2 * ax + 1)
            q += D(c[i][ax]) * (T[lo] - t) + D(c[hi][ax]) * (T[hi] - t)
    r[i] = F(q)


@wp.func
def in_kelvin(r: F, cap: F, rate: D) -> D:
    if cap <= F(0.0) or rate <= D(0.0):
        return D(0.0)
    return D(wp.abs(r)) / (D(cap) * rate)


@wp.kernel(enable_backward=False)
def measure(o: int, n: int, size: int, r: AF, cap: AF, par: AD, out: A2):
    j = o + wp.tid()
    a, b = D(0.0), D(0.0)
    for i in range(j * size, wp.min((j + 1) * size, n)):
        a += D(r[i]) * D(r[i])
        b = wp.max(b, in_kelvin(r[i], cap[i], par[RATE]))
    out[j] = V2(a, b)


@wp.kernel(enable_backward=False)
def product(o: int, n: int, size: int, r: AF, z: AF, out: A2):
    j = o + wp.tid()
    a = D(0.0)
    for i in range(j * size, wp.min((j + 1) * size, n)):
        a += D(r[i]) * D(z[i])
    out[j] = V2(a, D(0.0))


@wp.kernel(enable_backward=False)
def divide(o: int, c: AC, r: AF, z: AF):
    i = o + wp.tid()
    z[i] = F(0.0)
    if c[i][3] > F(0.0):
        z[i] = r[i] / c[i][3]


@wp.kernel(enable_backward=False)
def multiply(o: int, n: int, size: int, c: AC, nb: AI, p: AF, q: AF, out: A2):
    j = o + wp.tid()
    a = D(0.0)
    for i in range(j * size, wp.min((j + 1) * size, n)):
        if c[i][3] > F(0.0):
            y = c[i][3] * p[i] - around(i, n, c, nb, p)
            q[i] = y
            a += D(y) * D(p[i])
    out[j] = V2(a, D(0.0))


@wp.kernel(enable_backward=False)
def advance(o: int, n: int, size: int, c: AC, cap: AF, par: AD, p: AF, q: AF, x: AF, r: AF, out: A2):
    j = o + wp.tid()
    al = F(0.0)
    if par[PQ] > D(0.0):
        al = F(par[RZ] / par[PQ])
    a, b = D(0.0), D(0.0)
    for i in range(j * size, wp.min((j + 1) * size, n)):
        if c[i][3] > F(0.0):
            x[i] = x[i] + al * p[i]
            y = r[i] - al * q[i]
            r[i] = y
            a += D(y) * D(y)
            b = wp.max(b, in_kelvin(y, cap[i], par[RATE]))
    out[j] = V2(a, b)


@wp.kernel(enable_backward=False)
def turn(o: int, par: AD, z: AF, p: AF):
    i = o + wp.tid()
    p[i] = z[i] + F(par[BETA]) * p[i]


@wp.kernel(enable_backward=False)
def total2(o: int, n: int, size: int, a: A2, out: A2):
    j = o + wp.tid()
    s, m = D(0.0), D(0.0)
    for i in range(j * size, wp.min((j + 1) * size, n)):
        s += a[i][0]
        m = wp.max(m, a[i][1])
    out[j] = V2(s, m)


@wp.kernel(enable_backward=False)
def keep(o: int, what: int, s: A2, par: AD):
    if what == RZ:
        par[BETA] = D(0.0)
        if par[RZ] > D(0.0):
            par[BETA] = s[0][0] / par[RZ]
        par[RZ] = s[0][0]
    elif what == PQ:
        par[PQ] = s[0][0]
    else:
        par[SQUARES] = s[0][0]
        par[LARGEST] = s[0][1]


@wp.kernel(enable_backward=False)
def correct(o: int, dT: AF, T: AD):
    i = o + wp.tid()
    T[i] = T[i] + D(dT[i])


# ---------------------------------------------------------------- the cycle


@wp.kernel(enable_backward=False)
def start_step(o: int, par: AD, slope: AF, left: AF, T: AD, old: AD):
    """First guess: the temperature goes on changing as in the last step. Heat that the last step did not account for is added now: these remainders
    have the same sign in step after step, and a block of steel with a time constant of many cycles would sum them up."""
    i = o + wp.tid()
    old[i] = T[i] + D(left[i])
    T[i] = old[i] + D(slope[i]) / par[RATE]


@wp.kernel(enable_backward=False)
def end_step(o: int, n: int, size: int, steel: AF, film: AF, pull: AF, cap: AF, par: AD, r: AF, T: AD, old: AD, slope: AF, left: AF, mean: AD, out: A2):
    """Slope, heat not accounted for (in kelvin), mean over the cycle (not yet divided by its length), heat given off to coolant and air."""
    j = o + wp.tid()
    a = D(0.0)
    for i in range(j * size, wp.min((j + 1) * size, n)):
        slope[i] = F((T[i] - old[i]) * par[RATE])
        mean[i] = mean[i] + D(steel[i]) * T[i] / par[RATE]
        left[i] = F(0.0)
        if cap[i] > F(0.0):
            left[i] = steel[i] * r[i] / (cap[i] * F(par[RATE]))
            a += D(film[i]) * T[i] - D(pull[i])
    out[j] = V2(a / par[RATE], D(0.0))


@wp.kernel(enable_backward=False)
def collect(o: int, s: A2, off: AD):
    off[0] = off[0] + s[0][0]


@wp.kernel(enable_backward=False)
def take_heat(o: int, n: int, at: AI, k: AV3, nb: AI, steel: AF, par: AD, T: AD, got: AD):
    """Heat from the part into the cells of steel next to it."""
    i = at[o + wp.tid()]
    q = D(0.0)
    for ax in range(3):
        lo, hi = beside(nb, i, n, 2 * ax), beside(nb, i, n, 2 * ax + 1)
        if lo > 0 and steel[lo] == F(0.0):
            q += D(k[i][ax]) * (T[lo] - T[i])
        if hi > 0 and steel[hi] == F(0.0):
            q += D(k[hi][ax]) * (T[hi] - T[i])
    got[i] = got[i] + q / par[RATE]


@wp.kernel(enable_backward=False)
def surface(o: int, n: int, at: AI, k: AV3, half: AV3, nb: AI, steel: AF, T: AD, out: AF):
    """Temperature of the steel where it touches a cell of the part. half: resistance of half a cell of steel, K/W."""
    j = o + wp.tid()
    i = at[j]
    s, w = D(0.0), D(0.0)
    for ax in range(3):
        for side in range(2):
            q = beside(nb, i, n, 2 * ax + side)
            if q > 0 and steel[q] > F(0.0):
                c = D(k[i][ax])
                if side == 1:
                    c = D(k[q][ax])
                s += c * (T[q] + c * (T[i] - T[q]) * D(half[q][ax]))
                w += c
    out[j] = F(s / wp.max(w, D(1e-300)))


@wp.kernel(enable_backward=False)
def put_melt(o: int, steel: AF, melt: AD, T: AD, start: AD, mean: AD, got: AD):
    i = o + wp.tid()
    start[i] = T[i]
    mean[i] = D(0.0)
    got[i] = D(0.0)
    if steel[i] == F(0.0):
        T[i] = melt[i]


@wp.kernel(enable_backward=False)
def close_cycle(o: int, n: int, size: int, steel: AF, per: D, start: AD, got: AD, T: AD, mean: AD, extra: AF, out: A2):
    """Mean field, mean heat flow as the source of the steady correction, heat taken up, and the change since the start of the cycle."""
    j = o + wp.tid()
    a, b = D(0.0), D(0.0)
    for i in range(j * size, wp.min((j + 1) * size, n)):
        a += got[i]
        mean[i] = mean[i] * per
        extra[i] = F(got[i] * per)
        if steel[i] > F(0.0):
            b = wp.max(b, wp.abs(T[i] - start[i]))
        else:
            T[i] = D(0.0)
    out[j] = V2(a, b)


def _coarse_levels(num, edges, smallest=200):
    """The directions with the smallest cells are halved first. Cells grow towards the outside, so their sizes are followed in every direction."""
    at, inside, out = num.cell, num.kind == CAVITY, []
    size = [np.diff(e) for e in edges]
    while int(inside.sum()) > smallest:
        can = [a for a in range(3) if len(size[a]) > 1]
        if not can:
            break
        typical = {a: float(np.median(size[a])) for a in can}
        axes = tuple(a for a in can if typical[a] < 1.6 * min(typical.values()))
        out.append(coarsen(np.maximum(at, 0), inside, axes))
        for a in axes:
            size[a] = np.add.reduceat(size[a], np.arange(0, len(size[a]), 2))
        at, inside = out[-1].at, np.arange(out[-1].n) > 0
    return out


class Matrix:
    """Conduction in the closed or in the empty mould."""

    def __init__(self, tool, kx, ky, kz, film, pull, cap):
        dev, near = tool.dev, tool.num.near
        self.k = dev.array(np.stack([kx, ky, kz], 1).astype(np.float32), V3)
        self.film, self.pull, self.cap = (dev.array(a.astype(np.float32), F) for a in (film, pull, cap))
        on, d = cap > 0, kx + ky + kz + kx[near[1]] + ky[near[3]] + kz[near[5]]
        self.stiff = float((d[on] / cap[on]).max())             # 1/s: the condition number of a step is about 1 + 2 dt times this


class Tool:
    """A mould on a device. part: k_part, rhocp_part, h_contact."""

    def __init__(self, m: Mould, dev, **part):
        self.m, self.dev = m, dev
        num = self.num = number((m.kind == PART) | (m.kind == STEEL))
        n, z, run = num.n, dev.zeros, dev.run
        self.kind = num.pack(m.kind, -1)
        self.mg = Multigrid(dev, num.near, _coarse_levels(num, m.edges), 1)
        L = self.L = self.mg.fine
        self.empty = Matrix(self, *(num.pack(a) for a in conductances(m)))
        self.closed = Matrix(self, *(num.pack(a) for a in conductances(m, **part))) if part else None
        self.T, self.old, self.start, self.mean, self.got = (z(n) for _ in range(5))
        self.dT, self.r, self.z, self.p, self.q, self.slope, self.left, self.extra, self.none, self.cap = (z(n, F) for _ in range(10))
        self.par, self.off = z(6), z(1)
        self.steel = dev.array((self.kind == STEEL).astype(np.float32), F)
        self.sizes = [n, -(-n // dev.block)]
        while self.sizes[-1] > 1:
            self.sizes.append(-(-self.sizes[-1] // dev.block))
        self.sums = [z(k, V2) for k in self.sizes[1:]]
        self.programs = {}

        def direction(multi):
            if multi:
                self.mg.cycle(self.r, self.z)
            else:
                run(divide, n, [L.c, self.r], [self.z])
            self._sum(product, [self.r, self.z], [], RZ)
            run(turn, n, [self.par, self.z], [self.p])

        def iteration(multi):
            self._sum(multiply, [L.c, L.nb, self.p], [self.q], PQ)
            self._sum(advance, [L.c, self.cap, self.par, self.p, self.q], [self.dT, self.r], SQUARES)
            direction(multi)
        self.first = [dev.program(lambda m=m: direction(m)) for m in (False, True)]
        self.iteration = [dev.program(lambda m=m: iteration(m)) for m in (False, True)]
        self.take = dev.program(lambda: run(correct, n, [self.dT], [self.T]))
        self.begin_step = dev.program(lambda: run(start_step, n, [self.par, self.slope, self.left], [self.T, self.old]))

    def _sum(self, kernel, args, outputs, what=None):
        dev = self.dev
        dev.blocks(kernel, self.num.n, dev.block, args, [*outputs, self.sums[0]])
        for a, b, k in zip(self.sums, self.sums[1:], self.sizes[1:]):
            dev.blocks(total2, k, dev.block, [a], [b])
        if what is not None:
            dev.run(keep, 1, [what, self.sums[-1]], [self.par])

    def _program(self, name, M, f):
        key = (name, id(M))
        if key not in self.programs:
            self.programs[key] = self.dev.program(f)
        return self.programs[key]

    def _load(self, M, multi):
        def f():
            run, L = self.dev.run, self.L
            run(load, self.num.n, [M.k, M.film, M.cap, self.par], [L.c, L.s])
            if multi:
                self.mg.setup()
            else:
                run(self.mg.k["sum_up"], self.num.n, [self.num.n, L.c, L.s, L.nb], [L.c])
            self.dev.copy(self.cap, M.cap)
        self._program(f"load{multi}", M, f)()

    def _residual(self, M, T, extra):
        def f():
            self.dev.run(residual, self.num.n, [self.num.n, self.L.c, M.film, M.pull, M.cap, extra, self.L.nb, self.par, T, self.old], [self.r])
            self._sum(measure, [self.r, self.cap, self.par], [], SQUARES)
        self._program(("residual", id(T), id(extra)), M, f)()
        return self.par.numpy()

    def _solve(self, multi, done, most=300):
        """Correction dT for the present residual. done(par): small enough?"""
        self.dT.zero_(), self.p.zero_()
        self.first[multi]()
        for i in range(most):
            self.iteration[multi]()
            par = self.par.numpy()
            if done(par) or not np.isfinite(par[SQUARES]):
                break
        return i + 1

    def steady(self, M, field, to, tol, rounds=1):
        """Adds to `to` what `field` lacks to be the steady temperature with the sources `extra`."""
        self.par.zero_()
        self._load(M, True)
        its, first = 0, None
        for _ in range(rounds):
            self.par.zero_()
            size = self._residual(M, field, self.extra)[SQUARES]
            first = first or size
            if size <= tol**2 * first and its:
                return its
            its += self._solve(True, lambda par: par[SQUARES] <= (0.5 * tol) ** 2 * first)
            self.dev.run(correct, self.num.n, [self.dT], [to])
            if field is not to:
                break
        if not self.par.numpy()[SQUARES] <= tol**2 * first:
            raise RuntimeError(f"the steady heat conduction did not converge in {its} iterations")
        return its

    def step(self, M, dt, tol):
        """One implicit step. No temperature is further off than `tol` kelvin, because (storage + K)^-1 storage never amplifies the largest value."""
        multi, its = 1 + 2 * dt * M.stiff > FAR, 0
        self.par.assign([1 / dt, 0, 0, 0, 0, 0])
        self.begin_step()
        self._load(M, multi)
        for _ in range(5):
            size = self._residual(M, self.T, self.none)[LARGEST]
            if size <= tol:
                break
            self.par.assign([1 / dt, 0, 0, 0, 0, 0])
            its += self._solve(multi, lambda par: par[LARGEST] <= 0.7 * tol)
            self.take()
        else:
            raise RuntimeError(f"heat conduction did not converge: residual {size:.2e} K after {its} iterations, wanted {tol:.2e}")

        def finish():
            self._sum(end_step, [self.steel, M.film, M.pull, M.cap, self.par, self.r, self.T, self.old], [self.slope, self.left, self.mean])
            self.dev.run(collect, 1, [self.sums[-1]], [self.off])
            if M is self.closed:
                self.dev.run(take_heat, len(self.hot), [self.num.n, self.hot, M.k, self.L.nb, self.steel, self.par, self.T], [self.got])
                self.dev.run(surface, len(self.skin), [self.num.n, self.skin, M.k, self.half, self.L.nb, self.steel, self.T], [self.wall])
        self._program("finish", M, finish)()
        return its

    def touch(self, melt):
        """The cells on both sides of the wall, and the melt (K, per cell)."""
        m, num, dev = self.m, self.num, self.dev
        beside = lambda a, b: np.flatnonzero((self.kind == a) & ((self.kind[num.near] == b) & (num.near > 0)).any(0)).astype(np.int32)
        hot, self.at_wall = beside(STEEL, PART), beside(PART, STEEL)
        d, half = [np.diff(e).reshape([-1 if i == ax else 1 for i in range(3)]) for ax, e in enumerate(m.edges)], []
        for ax in range(3):
            a, b = (i for i in range(3) if i != ax)
            half.append(num.pack(np.broadcast_to(0.5 * d[ax] / m.k / (d[a] * d[b]), m.kind.shape)))
        self.half = dev.array(np.stack(half, 1).astype(np.float32), V3)
        self.hot, self.skin, self.wall, self.melt = dev.array(hot, wp.int32), dev.array(self.at_wall, wp.int32), dev.zeros(len(self.at_wall), F), dev.array(melt, D)

    def begin_cycle(self):
        self.off.zero_()
        self.dev.run(put_melt, self.num.n, [self.steel, self.melt], [self.T, self.start, self.mean, self.got])
        self.dev.run(surface, len(self.skin), [self.num.n, self.skin, self.closed.k, self.half, self.L.nb, self.steel, self.T], [self.wall])

    def end_cycle(self, length):
        """Heat taken up, heat given off, largest change."""
        self._sum(close_cycle, [self.steel, 1.0 / length, self.start, self.got], [self.T, self.mean, self.extra])
        a = self.sums[-1].numpy()[0]
        return float(a[0]), float(self.off.numpy()[0]), float(a[1])


class Mixing:
    """The start field of the next cycle from those of the cycles before (Anderson 1965). The start of a cycle follows linearly from the start of the one before,
    so the combination that would have changed least is also the best guess."""

    def __init__(self, depth=8):
        self.depth, self.pairs, self.last = depth, [], None

    def __call__(self, x, g):
        """x: start of a cycle, g: start of the next one that follows from it."""
        f = g - x
        if self.last is not None:
            self.pairs = [*self.pairs, (x - self.last[0], f - self.last[1])][-self.depth:]
        self.last = x, f
        if not self.pairs:
            return g
        A = np.array([[a[1] @ b[1] for b in self.pairs] for a in self.pairs])
        c = np.linalg.lstsq(A, np.array([a[1] @ f for a in self.pairs]), rcond=1e-12)[0]
        return g - sum(ci * (dx + df) for ci, (dx, df) in zip(c, self.pairs))


@dataclass
class Cycle:
    """The cycle that repeats itself. The temperatures of the wall are kept only for the cells of the part that touch the mould."""

    T_start: np.ndarray         # K, mould when the melt arrives (nan in cavity and channels)
    T_mean: np.ndarray          # K, average over the cycle
    T_part: np.ndarray          # K, part at ejection, on the cavity grid
    times: np.ndarray           # s after the melt arrives
    skin: np.ndarray            # cells of the cavity grid that touch the mould (mask)
    at_skin: np.ndarray         # K, (times, cells of skin): surface of the steel
    heat_in: float              # J per cycle, from the part
    heat_out: float             # J per cycle, to coolant and air
    drift: list                 # K, largest change of the start field, per cycle
    iterations: int

    def skin_at(self, t):
        t = min(max(t, self.times[0]), self.times[-1])
        i = min(max(int(np.searchsorted(self.times, t)), 1), len(self.times) - 1)
        w = np.float32((t - self.times[i - 1]) / (self.times[i] - self.times[i - 1]))
        return (1 - w) * self.at_skin[i - 1] + w * self.at_skin[i]

    def wall_at(self, t):
        """Steel surface temperature on the cavity grid at time t (s after the melt arrives); away from the walls the mean."""
        a = self.skin_at(t)
        out = np.full(self.skin.shape, a.mean(), np.float32)
        out[self.skin] = a
        return out


def steady(m: Mould, source=0.0, *, tol=1e-6, device=None):
    """Steady temperature of the mould (K) with the cavity empty and `source` (W per steel cell)."""
    from .device import Device
    tool = Tool(m, device or Device())
    tool.T.assign(np.where(tool.kind == STEEL, m.channels[0].T if m.channels else m.T_air, 0.0))
    tool.extra.assign(tool.num.pack(np.broadcast_to(np.where(m.kind == STEEL, source, 0.0), m.kind.shape)).astype(np.float32))
    its = tool.steady(tool.empty, tool.T, tool.T, tol, rounds=5)
    return np.where(m.kind == STEEL, tool.num.unpack(tool.T.numpy()), np.nan), its


def run_cycles(m: Mould, *, T_part, k_part, rhocp_part, h_contact, t_closed, t_open, dt0=2e-3, growth=1.2, dt_max=0.5, max_cycles=40, tol=2e-3, accelerate=True, T_start=None, step_tol=1e-3,
               progress=None, device=None, rough=True) -> Cycle:
    """Repeat cycles until the temperature of the mould at the start changes by less than `tol` kelvin.

    T_part: temperature of the melt when it touches the mould (value, or array on the cavity grid). t_closed: contact time, t_open: rest of the cycle. rough: begin with long time steps.
    step_tol: allowed temperature error of a time step in kelvin, in every cell; what is left over goes into the next step. Compare heat_in with heat_out."""
    from .device import Device
    tool = Tool(m, device or Device(), k_part=k_part, rhocp_part=rhocp_part, h_contact=h_contact)
    num, steel, iterations = tool.num, tool.kind == STEEL, 0
    if T_start is None:
        tool.T.assign(np.where(steel, m.channels[0].T if m.channels else m.T_air, 0.0))
        iterations += tool.steady(tool.empty, tool.T, tool.T, 1e-3)
    else:
        tool.T.assign(np.where(steel, num.pack(np.nan_to_num(T_start, nan=m.T_air).astype(float)), 0.0))
    melt = np.zeros(m.kind.shape)
    melt[m.core] = np.broadcast_to(np.asarray(T_part, float), melt[m.core].shape)
    tool.touch(num.pack(melt))
    fine = [time_steps(t, dt0, growth, dt_max) for t in (t_closed, t_open)]
    long = [time_steps(t, 10 * dt0, growth**2, 4 * dt_max) for t in (t_closed, t_open)]
    rough, drift, mix = rough and accelerate and max_cycles > 1, [], Mixing()
    for cycle in range(max_cycles):
        tool.begin_cycle()
        times, walls = [0.0], [tool.wall.numpy().copy()]
        for M, steps in zip((tool.closed, tool.empty), long if rough else fine):
            tool.slope.zero_()
            for dt in steps:
                iterations += tool.step(M, dt, step_tol * (10 if rough else 1))
                if M is tool.closed:
                    times.append(times[-1] + dt)
                    walls.append(tool.wall.numpy().copy())
            if M is tool.closed:
                T_eject = num.unpack(tool.T.numpy())[m.core]
        got, off, change = tool.end_cycle(t_closed + t_open)
        drift.append(change)
        if progress:
            progress(cycle, change)
        if change < tol and not rough:
            break
        if accelerate and cycle < max_cycles - 1:
            # If this heat came in every cycle, the mean field would have to balance it. Solve for the difference only, so that it vanishes in the end.
            iterations += tool.steady(tool.empty, tool.mean, tool.T, 1e-3)
            tool.T.assign(mix(tool.start.numpy() * steel, tool.T.numpy()))
        if rough and change <= 100 * tol:
            rough, mix.last = False, None                      # other time steps give another field: do not compare across this change
    else:
        raise RuntimeError(f"the mould temperature still changes by {drift[-1]:.2g} K per cycle after {max_cycles} cycles; the limit is {tol:g} K")
    show = lambda a: np.where(m.kind == STEEL, num.unpack(a.numpy()), np.nan)
    skin = np.zeros(num.n, bool)
    skin[tool.at_wall] = True
    return Cycle(show(tool.start), show(tool.mean), T_eject, np.array(times), num.unpack(skin)[m.core], np.array(walls), got, off, drift, iterations)

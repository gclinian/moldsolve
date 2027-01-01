"""Runner network: sprue, runners and gates as channels in one dimension, from the nozzle of the machine to the gates of the cavities.

A channel is cut along its length into pieces, and every piece from its middle to its wall into layers with a temperature each. No formula for the pressure drop is fitted: the shear
stress grows linearly from the middle to the wall, the viscosity law gives the shear rate that belongs to it, and integrals over the layers give velocity, flow and the heat of shearing.

    stress = G r / (m + 1) ,   mean velocity = 1/H^(m+1)  integral_0^H  r^(m+1) rate(stress, T, p) dr          G: pressure gradient, m = 1: round, m = 0: flat

The channels form a tree. With a tangent for every piece, the flow into a branch is a linear function of the pressure at its beginning; going from the gates to the nozzle and back gives
all pressures and flows in one pass, and a few passes solve the nonlinear network. Flows are totals over all equal channels of the mould. SI units.
"""
from __future__ import annotations

import math
from typing import Any, Callable, NamedTuple

import numpy as np

RINGS, FINER = 24, 1.5          # layers, and how much thinner they get towards the wall
FULL = 1 - 1e-4                 # filled share at which a piece counts as full
SOFT = 1e-3                     # below zero pressure a piece gives way this much more easily: a void opens
NEAR = 5e-5                     # m, ends closer than this are at the same place


class Section(NamedTuple):
    """m: 1 round, 0 flat. half: radius, or half the height. area: m^2. ease: mean velocity compared with a round or an endless flat channel."""
    m: int
    half: float
    area: float
    ease: float = 1.0


def round_(d: float) -> Section:
    return Section(1, d / 2, math.pi * d**2 / 4)


def trapezoid(width: float, height: float, bottom: float | None = None) -> Section:
    """Rectangle, or a trapezoid with another width at the bottom. Flat ones are layers between two walls; others a round channel with the same ratio of area to wall. The factor for the velocity
    makes the pressure drop of a Newtonian liquid that of a rectangle of the same mean width (Shah and London's formula)."""
    b = width if bottom is None else bottom
    mean, wall = (width + b) / 2, width + b + 2 * math.hypot(height, (width - b) / 2)
    a, area = min(mean, height) / max(mean, height), mean * height
    if a < 0.4:
        return Section(0, min(mean, height) / 2, area, 1 - 192 * a / math.pi**5 * math.tanh(math.pi / (2 * a)))
    return Section(1, 2 * area / wall, area, 64 / (96 * (1 - 1.3553 * a + 1.9467 * a**2 - 1.7012 * a**3 + 0.9564 * a**4 - 0.2537 * a**5)))


class Channel(NamedTuple):
    """One channel between two places where the network ends or branches, in the direction away from the nozzle."""
    path: np.ndarray                # (n, 3), m
    section: tuple                  # at its beginning and at its end
    parent: int = -1                # the channel it comes from; -1: the nozzle
    count: float = 1.0              # how many equal ones the mould has
    heated: float | None = None     # K: a hot runner, full of melt from the start
    gate: int | None = None         # the gate at its end
    given: int = 0                  # its number in the case file


class Problem(ValueError):
    """A network that cannot be right. channel: its number in the list, or None."""

    def __init__(self, text, channel=None):
        super().__init__(text)
        self.channel = channel


def _along(path):
    return np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]


def _cut(path, s0, s1):
    """The part of a line between two lengths along it."""
    s = _along(path)
    at = lambda x: np.array([np.interp(x, s, path[:, i]) for i in range(3)])
    return np.array([at(s0), *path[(s > s0 + NEAR) & (s < s1 - NEAR)], at(s1)])


def _closest(path, p):
    """Distance of a point from a line, and the length along the line there."""
    a, d = path[:-1], np.diff(path, axis=0)
    w = np.clip(((p - a) * d).sum(1) / (d**2).sum(1), 0, 1)
    far = np.linalg.norm(a + w[:, None] * d - p, axis=1)
    i = int(far.argmin())
    return float(far[i]), float(_along(path)[i] + w[i] * np.linalg.norm(d[i]))


def _between(a: Section, b: Section, w: float) -> Section:
    if a == b:
        return a
    return round_(2 * (a.half + (b.half - a.half) * w))


def tree(lines, nozzle) -> list[Channel]:
    """Channels from the nozzle outwards, every one after the one it comes from. lines: [(path, (section, section), count, heated)] in any order and direction; the end of one may lie anywhere
    on another, which then branches there."""
    nozzle, mm = np.asarray(nozzle, float), lambda p: "(" + ", ".join(f"{1e3 * x:.4g}" for x in p) + ") mm"
    parts = []
    for i, (path, sections, count, heated) in enumerate(lines):
        path, s = np.asarray(path, float), _along(path)
        stops = {0.0, s[-1]}
        for k, other in enumerate(lines):
            for end in (other[0][0], other[0][-1], nozzle):
                if k != i or end is nozzle:
                    far, at = _closest(path, np.asarray(end, float))
                    if far < NEAR and NEAR < at < s[-1] - NEAR:
                        stops.add(at)
        stops = sorted(stops)
        stops = [x for j, x in enumerate(stops) if j == 0 or x - stops[j - 1] > NEAR]
        for a, b in zip(stops, stops[1:]):
            parts.append((_cut(path, a, b), (_between(*sections, a / s[-1]), _between(*sections, b / s[-1])), count, heated, i))
    out, left, heads = [], list(range(len(parts))), [(-1, nozzle)]
    while heads:
        parent, at = heads.pop(0)
        for k in [k for k in left]:
            path, sections, count, heated, i = parts[k]
            first, last = (np.linalg.norm(path[j] - at) < NEAR for j in (0, -1))
            if not (first or last):
                continue
            left.remove(k)
            if first and last:
                raise Problem("the channel leads back to where it begins", i)
            if last:
                path, sections = path[::-1], sections[::-1]
            if np.linalg.norm(path[-1] - nozzle) < NEAR or any(np.linalg.norm(c.path[-1] - path[-1]) < NEAR for c in out):
                raise Problem(f"two ways lead from the nozzle to {mm(path[-1])}: a network may branch, but not join again", i)
            if parent >= 0 and heated is not None and out[parent].heated is None:
                raise Problem("a heated channel cannot come after a cold one", i)
            if parent >= 0 and (count < out[parent].count or count % out[parent].count):
                raise Problem(f"there are {count:g} of it in the mould, and {out[parent].count:g} of the channel it comes from: every channel must branch into the same number of equal ones", i)
            out.append(Channel(path, sections, parent, count, heated, None, i))
            heads.append((len(out) - 1, path[-1]))
    if not out:
        near = min(((min(_closest(p[0], nozzle)[0] for p in parts if p[4] == i), i) for i in range(len(lines))))
        raise Problem(f"no channel begins at the nozzle {mm(nozzle)}; channel {near[1]} passes it at a distance of {1e3 * near[0]:.3g} mm")
    if left:
        path, *_, i = parts[left[0]]
        far = min((_closest(c.path, path[j])[0], j) for c in out for j in (0, -1))
        raise Problem(f"it is not connected to the nozzle. Its end at {mm(path[far[1]])} is {1e3 * far[0]:.3g} mm away from the nearest channel that is", i)
    return out


def ends(channels) -> list[int]:
    """Channels from which no other one goes on."""
    return sorted(set(range(len(channels))) - {c.parent for c in channels})


class Plastic(NamedTuple):
    """What the network needs to know of the material; arrays in, arrays out. law: core.law.Law. T_solid(p): K. crystals: crystal.Crystallisation, then k and cp are pairs (melt, crystallised)."""
    law: Any
    v: Callable                     # m^3/kg of (p, T, crystallised share)
    T_solid: Callable
    k: Any
    cp: Any
    crystals: Any = None


def plastic(law, eos, k, cp, crystals=None) -> Plastic:
    v = (lambda p, T, x: eos.v_partly(p, T, x)) if crystals else (lambda p, T, x: eos.v(p, T))
    return Plastic(law, v, eos.T_solid, k, cp, crystals)


class _Tables:
    """core.law on the host."""

    def __init__(self, law):
        from .core import law as L
        self.S0, self.DS, self.T0, self.DT = L.S0, L.DS, L.T0, L.DT
        self.a, self.b, self.g = (np.asarray(t.numpy(), float) for t in (law.a, law.b, law.g))
        self.tau, self.cap = float(law.ln_tau), float(law.ln_cap)

    @staticmethod
    def _at(t, x):
        x = np.clip(x, 0.0, len(t) - 1.001)
        i = x.astype(np.int64)
        lo = t[i]
        rise = t[i + 1] - lo
        return lo + (x - i) * rise, rise

    def ln_eta0(self, T):
        """At no pressure, and its rise per pascal."""
        x = (T - self.T0) / self.DT
        return self._at(self.a, x)[0], self._at(self.b, x)[0]

    def driven(self, ln_stress):
        """ln(eta0 rate) for the logarithm of a stress, and the slope."""
        y, rise = self._at(self.g, (ln_stress - self.tau - self.S0) / self.DS)
        return y + self.tau, rise / self.DS


class Network:
    """State of the channels and their melt. per: how many times the model of the cavity is in the mould, so flows at a gate of the model times `per` are those of the network.
    film: heat transfer to the wall, W/m^2K, a value or rows (Pa, W/m^2K). rho: density while filling, the one of the cavity. T_wall: K, one value or one per channel, for those that are not heated."""

    def __init__(self, channels: list[Channel], plastic: Plastic, *, T_melt: float, T_wall, film, rho: float, per: float = 1.0, rings: int = RINGS, piece: float = 1.25):
        self.channels, self.stuff, self.T_melt, self.rho, self.per, self.law = channels, plastic, float(T_melt), float(rho), float(per), _Tables(plastic.law)
        cold = np.broadcast_to(np.asarray(T_wall, float), len(channels))
        rows, last = [], {}
        for i, c in enumerate(channels):
            s, (a, b) = _along(c.path), c.section
            width = 2 * (a.half + b.half) / 2
            n = int(np.clip(math.ceil(s[-1] / (piece * width)), 4 if a == b else 8, 60))
            for j in range(n):
                x, up = _between(a, b, (j + 0.5) / n), last[c.parent] if j == 0 and c.parent >= 0 else len(rows) - 1 if j else -1
                rows.append((up, s[-1] / n, x.half, x.m, x.area * c.count, x.ease, cold[i] if c.heated is None else c.heated, c.heated is not None, i, c.gate if j == n - 1 and c.gate is not None else -1, x.area * x.half))
            last[i] = len(rows) - 1
        up, L, H, m, A, ease, Tw, hot, of, gate, _ = (np.array(x) for x in zip(*rows))
        self.up, self.L, self.H, self.A, self.ease, self.Tw, self.hot, self.of, self.gate = up.tolist(), L, H, A, ease, Tw.astype(float), hot.astype(bool), of.astype(int), gate.astype(int)
        N = self.N = len(L)
        self.V, self.m = A * L, m.astype(int)
        self.below = [[] for _ in range(N)]
        for i, a in enumerate(self.up):
            if a >= 0:
                self.below[a].append(i)
        self.end_of = {int(g): i for i, g in enumerate(self.gate) if g >= 0}                     # gate: its piece
        # layers from the middle to the wall, in parts of `half`; two points in each at which the integrals are taken
        s = self.s = 1 - (1 - np.arange(rings + 1) / rings) ** FINER
        mid, d = (s[1:] + s[:-1]) / 2, np.diff(s)
        x = (mid[:, None] + d[:, None] / 2 * np.array([-1, 1]) / math.sqrt(3)).ravel()
        self.x, self.dx, e = x, np.repeat(d / 2, 2), self.m[:, None] + 1
        self.w = s[1:] ** e - s[:-1] ** e                                                       # share of every layer in the area
        self.low, self.ln_arm = s[:-1] ** e, np.log(H[:, None] * x / e)                         # stress = gradient * exp(ln_arm)
        self.sum, self.part = x**e * self.dx * H[:, None], (x**e - np.repeat(self.low, 2, 1)) * self.dx * H[:, None]
        # temperature at these points: on a line between the middles of the layers, and from the last one to the wall
        at = np.r_[mid, 1.0]
        j = np.clip(np.searchsorted(at, x) - 1, 0, rings - 1)
        self.j, self.to = j, np.maximum((x - at[j]) / (at[j + 1] - at[j]), 0.0)
        self.face = np.where(self.m[:, None] == 1, s[1:-1], 1.0) / np.diff(mid)                 # between layers
        self.edge = 1 - mid[-1]
        self.film = np.atleast_2d(np.asarray(film, float)) if np.ndim(film) else np.array([[0.0, float(film)]])
        Tt = np.arange(200.0, 802.0)
        table = lambda f: np.broadcast_to(np.asarray(f(Tt) if callable(f) else f, float), Tt.shape).copy()
        self.k, self.cp = ([table(f) for f in (q if isinstance(q, tuple) else (q, q))] for q in (plastic.k, plastic.cp))
        self.T = np.full((N, rings), self.T_melt)
        self.T[self.hot] = self.Tw[self.hot][:, None]
        self.y, self.solid = np.zeros((N, rings, 3)) if plastic.crystals else None, np.zeros((N, rings), bool)
        self.f, self.p, self.q, self.ln_G = np.where(self.hot, 1.0, 0.0), np.zeros(N), np.zeros(N), np.full(N, 10.0)
        self.P, self.M, self.mass, self.at = 0.0, np.zeros(N), None, {}                         # at the nozzle; mass flows; mass of every piece; gate: (pressure, flow, its rise with pressure)
        self.before = np.zeros(N)                                                               # pressures at the beginning of the step at hand, not below zero
        self.given = (None, None)                                                                # flow and pressure at the nozzle in the step at hand
        self.open, self.shut = set(), np.zeros(N, bool)
        nan = lambda: np.full(N, np.nan)
        self.when, self.frozen, self.rate_max, self.T_front = nan(), nan(), np.zeros(N), nan()
        self.when[self.hot] = 0.0
        self.t, self.shape = 0.0, None
        self._warm()

    # ------------------------------------------------------------------ one piece

    def _warm(self):
        """What depends on the temperatures alone."""
        T = self.T
        h = np.interp(np.maximum(self.p, 0.0), *self.film.T)
        k = self._k(T[:, -1:], self._share()[:, -1:])[:, 0] / (self.H * self.edge)
        skin = (k * T[:, -1] + h * self.Tw) / (k + h)
        both = np.c_[T, skin]
        Tx = both[:, self.j] * (1 - self.to) + both[:, self.j + 1] * self.to
        self.a, self.b = self.law.ln_eta0(Tx)
        Ts = self.stuff.T_solid(np.maximum(self.p, 0.0))[:, None]
        if self.stuff.crystals is None:
            self.solid = T < Ts
        else:
            c, x = self.stuff.crystals, self._share()
            self.solid = x >= c.solid_at
            f, hh, mm, most = c.thickening
            w = np.maximum(most * x, 1e-3)
            self.a = np.where(np.repeat(self.solid, 2, 1), 80.0, self.a + np.repeat(np.where(most * x > 1e-3, np.log1p(f * np.exp(-hh / w**mm)), 0.0), 2, 1))
        self.shut = self.solid[:, 0] & (self.f >= FULL)
        self.e = None

    def _share(self):
        return np.zeros(self.T.shape) if self.y is None else -np.expm1(-np.minimum(self.y[..., 2], 50.0))

    def _mix(self, t, T, x):
        at = lambda a: np.interp(T, np.arange(200.0, 802.0), a)
        return at(t[0]) if t[0] is t[1] or self.y is None else (1 - x) * at(t[0]) + x * at(t[1])

    def _k(self, T, x):
        return self._mix(self.k, T, x)

    def _flow(self, ln_G, profile=False):
        """Flow for the logarithm of the pressure gradient, and how steeply ln(flow) rises with it. profile: also the flow in every layer, the heat of shearing in it per volume, and the largest rate."""
        ln, slope = self.law.driven(ln_G[:, None] + self.ln_arm)
        rate = np.exp(np.minimum(ln - self.e, 60.0))
        per = self.sum * rate
        u = per.sum(1)
        q, steep = self.A * self.ease * u, (per * slope).sum(1) / u
        if not profile:
            return q, steep
        pairs = lambda a: a[:, ::2] + a[:, 1::2]
        own = pairs(rate * self.dx) * self.H[:, None]
        outside = np.cumsum(own[:, ::-1], 1)[:, ::-1] - own                                     # velocity at the outer edge of a layer
        share = self.w * outside + pairs(self.part * rate)
        return q, steep, share / u[:, None], np.exp(ln_G)[:, None] * self.ease[:, None] * pairs(per) / self.w, rate.max(1)

    def _gradient(self, q):
        """Logarithm of the pressure gradient for a flow above zero, and the slope there."""
        x, want = self.ln_G.copy(), np.log(q)
        for _ in range(60):
            have, steep = self._flow(x)
            d = np.where(self.shut, 0.0, want - np.log(have))
            x = x + np.clip(d / steep, -20.0, 20.0)
            if np.abs(d).max() < 1e-7:
                break
        self.ln_G = x
        return x, steep

    # ------------------------------------------------------------------ the network

    def reached(self, gate: int) -> bool:
        return self.f[self.end_of[gate]] >= FULL

    def _active(self):
        on = np.zeros(self.N, bool)
        for i, a in enumerate(self.up):
            on[i] = a < 0 or (on[a] and self.f[a] >= FULL)
        return on

    def solve(self, *, Q=None, P=None, limit=math.inf, dt=None, fixed=None, tol=1e-5, most=60):
        """Pressures and flows. Q: flow at the nozzle, or P: pressure there; with Q and a limit the smaller of both. What the open gates take is linear around the last state of the cavity (`at`),
        or, with `fixed` {gate: mass flow}, given. dt: then the plastic is compressible, and Q counts as a mass flow. Returns the number of passes."""
        on = self._active()
        front = on & (self.f < FULL)
        shut = ~on | self.shut
        L, dense = self.L * np.where(front, np.maximum(self.f, 0.05), 1.0), np.ones(self.N) if dt is None else self._density()[0]
        scale = self._scale(Q, P, on, L) / (1.0 if dt is None else self.rho)
        q = np.where(np.abs(self.q) > 1e-9 * scale, self.q, 0.0)
        if not q[on & ~shut].all():                                                             # a new piece: what its neighbour upstream has, shared out
            for i, a in enumerate(self.up):
                if on[i] and q[i] == 0.0:
                    n = [j for j in (range(self.N) if a < 0 else self.below[a]) if self.up[j] == a and on[j]]
                    q[i] = (scale if a < 0 else q[a]) / len(n)
        given = P
        for it in range(most):
            self.e = np.minimum(self.a + self.b * np.maximum(self.p, 0.0)[:, None], self.law.cap)
            size, sign = np.maximum(np.abs(q), 1e-9 * scale), np.where(q < 0, -1.0, 1.0)
            ln_G, steep = self._gradient(size)
            d0 = np.exp(ln_G) * L
            k = np.where(shut, 0.0, size * steep / d0)
            e = np.where(shut, 0.0, sign * size - k * sign * d0)                                # flow = e + k * (pressure above - pressure below)
            k, e = k * dense, e * dense
            A, B = self._storage(dt) if dt else (np.zeros(self.N), np.zeros(self.N))
            for g in self.open:
                i = self.end_of[g]
                if fixed is not None:
                    A[i] += fixed.get(g, 0.0)
                else:
                    a, b = self._load(g, k[i], dense[i])
                    A[i], B[i] = A[i] + a, B[i] + b
            self.line = k, e, A, B
            p, M, at = self._pass(k, e, A, B, front, Q, given)
            if Q is not None and given is None and at > limit:
                given = limit
                p, M, at = self._pass(k, e, A, B, front, None, given)
            elif Q is not None and P is None and given is not None and M[[i for i, a in enumerate(self.up) if a < 0]].sum() > Q * (1 + 1e-9):
                given = None
                continue
            new = np.where(shut, 0.0, M / dense)
            d = np.array([(at if a < 0 else p[a]) for a in self.up]) - p
            change = np.abs(np.where(shut, 0.0, new - q)).max() / scale
            fall = np.abs(d) < d0                                                               # the tangent would go too far down: there the power law of its slope
            flip = d * sign < 0
            q = np.where(shut, 0.0, np.where(fall | flip, np.where(flip, -sign, sign) * size * np.minimum(np.abs(d) / d0, 1.0) ** steep, new))
            moved = np.abs(p - self.p).max()
            self.p, self.P = p, at
            if change < tol and (moved < 1e-4 * max(abs(at), 1e5)):
                break
        self.q, self.M, self.limited, self.front = np.where(shut, 0.0, M / dense), np.where(shut, 0.0, M), Q is not None and given is not None, front
        self.shape = self._flow(self.ln_G, True)
        self.rate_max = np.maximum(self.rate_max, np.where(on & ~self.shut & (np.abs(self.q) > 1e-6 * scale), self.shape[4], 0.0))
        return it + 1

    def _scale(self, Q, P, on, L):
        """A flow to compare with."""
        if Q:
            return abs(Q)
        have = np.abs(self.q).max() * (1.0 if self.mass is None else self.rho)
        if have > 0:
            return have
        self.e = np.minimum(self.a, self.law.cap)
        return float(self._flow(np.full(self.N, math.log(max(P or 0.0, 1e5) / L[on].sum())))[0][on].min()) * (1.0 if self.mass is None else self.rho) or 1e-12

    def _pass(self, k, e, A, B, front, Q, P):
        """One solution of the linear network: pressures at the lower ends, flows, pressure at the nozzle."""
        N, up = self.N, self.up
        k, e, a, b, free = k.tolist(), e.tolist(), A.tolist(), B.tolist(), front.tolist()
        ga, gb, a0, b0 = [0.0] * N, [0.0] * N, 0.0, 0.0                                        # flow into a piece = ga + gb * pressure above it
        for i in range(N - 1, -1, -1):
            if free[i]:
                ga[i], gb[i] = e[i], k[i]
            elif k[i] + b[i] > 0.0:
                s = 1.0 / (k[i] + b[i])
                ga[i], gb[i] = (a[i] * k[i] + b[i] * e[i]) * s, b[i] * k[i] * s
            else:
                ga[i] = 0.0
            if up[i] < 0:
                a0, b0 = a0 + ga[i], b0 + gb[i]
            else:
                a[up[i]] += ga[i]
                b[up[i]] += gb[i]
        if P is None:
            if b0 <= 0.0:                                                                       # everything is shut
                P = self.P
            else:
                P = (Q - a0) / b0
        p, M = [0.0] * N, [0.0] * N
        for i in range(N):
            above = P if up[i] < 0 else p[up[i]]
            M[i] = ga[i] + gb[i] * above
            if not free[i] and k[i] + b[i] > 0.0:
                p[i] = (k[i] * above + e[i] - a[i]) / (k[i] + b[i])
        return np.array(p), np.array(M), P

    def _load(self, g, k, dense):
        """What a gate takes, as a + b * pressure, in the units of the network."""
        if g not in self.at:                                                                    # the melt has just arrived and finds no resistance yet
            return 0.0, 1e3 * k if k > 0 else 1e-20
        p, q, b = self.at[g]
        b = max(b, 0.0)
        return q - b * p, b

    def supply(self, g) -> tuple[float, float]:
        """What the network offers a gate: flow = Y * (pressure - pressure at the gate), with the pressure at the last branching point taken as it is. Returns pressure and Y, in the units of
        the network."""
        way, i = [], self.end_of[g]
        while i >= 0:
            way.append(i)
            i = self.up[i]
            if i >= 0 and len(self.below[i]) > 1:
                break
        P, Y = self.P if i < 0 else self.p[i], math.inf
        for i in way[::-1]:
            k, e, A, B = (a[i] for a in self.line)
            if g in self.open and i == way[0]:
                a, b = self._load(g, k, 1.0)
                A, B = A - a, B - b
            if k <= 0.0:
                return 0.0, 0.0
            P, Y = P + e / k, k / (1 + k / Y)
            P, Y = (Y * P - A) / (Y + B), Y + B
        return P, Y

    def outlet(self, g) -> float:
        """Temperature of the melt that leaves at a gate, K: mean over the flow."""
        i = self.end_of[g]
        v = self.w[i] if self.shape is None else self.shape[2][i]
        return float((v * self.T[i]).sum() / v.sum())

    def bulk(self):
        """Temperature of the melt that flows out of every piece, K: mean over the flow."""
        v = self.w if self.shape is None else self.shape[2]
        return (v * self.T).sum(1) / v.sum(1)

    # ------------------------------------------------------------------ time

    def limit(self) -> float:
        """Time until the melt fronts have filled their pieces; a front may also pass the one after it, if the channel does not end or branch there."""
        t = math.inf
        for i in np.flatnonzero(self.front & (self.q > 0)):
            room, nxt = (1 - self.f[i]) * self.V[i], self.below[i]
            t = min(t, (room + (0.9 * self.V[nxt[0]] if len(nxt) == 1 else 0.0)) / self.q[i])
        return float(t)

    def heat(self, dt):
        """Conduction from layer to layer and into the wall, and the heat of shearing of the last flow."""
        on = self.f > 1e-6
        if not on.any():
            return
        T, x = self.T, self._share()
        h = np.interp(np.maximum(self.p, 0.0), *self.film.T)
        rho = self.rho if self.mass is None else 1 / self.stuff.v(np.maximum(self.p, 0.0)[:, None], T, x)
        source = self.shape[3] * (np.abs(self.q) > 0)[:, None] if self.shape is not None else 0.0
        made = np.zeros_like(T)
        if self.y is not None:
            made = self._crystallise(T, dt) * rho                                               # J/m^3
        k = self._k(T, x)
        H2 = self.H[:, None] ** 2 / (self.m[:, None] + 1)
        g = self.face * 2 * k[:, 1:] * k[:, :-1] / (k[:, 1:] + k[:, :-1])
        wall = self.H / (1 / h + self.H * self.edge / k[:, -1])
        new = T
        for _ in range(2):                                                                      # heat capacity at the mean of the old and the new temperature
            C = rho * self._mix(self.cp, (T + new) / 2, x) * self.w * H2 / dt
            b = C * T + (source + made / dt) * self.w * H2
            d = C.copy()
            d[:, :-1] += g
            d[:, 1:] += g
            d[:, -1] += wall
            b[:, -1] += wall * self.Tw
            n = T.shape[1]
            for j in range(1, n):
                w = g[:, j - 1] / d[:, j - 1]
                d[:, j] -= w * g[:, j - 1]
                b[:, j] += w * b[:, j - 1]
            new = np.empty_like(T)
            new[:, -1] = b[:, -1] / d[:, -1]
            for j in range(n - 2, -1, -1):
                new[:, j] = (b[:, j] + g[:, j] * new[:, j + 1]) / d[:, j]
        self.T = np.where(on[:, None], new, T)

    def _crystallise(self, T, dt):
        """Goes on with the crystals and returns the heat they give off, J/kg."""
        c, y, was = self.stuff.crystals, self.y, self._share()
        t = T - c.shift * np.maximum(self.p, 0.0)[:, None]
        K, lnN = np.where(t < c.T_end, np.exp(c.ln_growth(t)), 0.0), c.ln_nuclei(t)
        for _ in range(8):
            g = dt / 8 * K * np.exp(-c.slow * -np.expm1(-np.minimum(y[..., 2], 50.0)))
            if c.order:
                a = y[..., 0] + g
                y = np.stack([a, y[..., 1], a**c.order], -1)
            else:
                n = 8 * np.pi * np.exp(np.minimum(lnN, 300.0)) * g
                y = np.stack([y[..., 0] + n, y[..., 1] + g * (y[..., 0] + n / 2), y[..., 2] + g * (y[..., 1] + g * (y[..., 0] / 2 + n / 6))], -1)
        y[t >= c.T_end] = 0.0
        self.y = y
        L = c.latent(T) if callable(c.latent) else c.latent
        return L * (self._share() - was)

    def _profile(self, i):
        """Cumulated share of the flow and of its heat over the layers of a piece."""
        v = self.shape[2][i]
        return np.r_[0.0, np.cumsum(v)], np.r_[0.0, np.cumsum(v * self.T[i])]

    def move(self, dt, back=None):
        """The melt goes on for a time step: temperatures move with it, each layer along its stream line, and the fronts advance. back: {gate: K} of melt that comes back out of the cavity."""
        M, V = (self.q * dt, self.V) if self.mass is None else (self.M * dt, self.mass)         # volumes, or masses
        p, T = self.p, self.T
        flows = np.flatnonzero(M != 0)
        order = sorted(range(self.N), key=lambda i: -p[i]) if (M[flows] < 0).any() or back else flows.tolist()
        v, rings = self.shape[2], T.shape[1]
        cum = np.cumsum(v, 1)
        for i in order:
            if self.front[i]:
                continue
            gain, heat, a = 0.0, 0.0, self.up[i]
            if M[i] > 0:
                gain = M[i] * v[i]
                if a < 0:
                    heat = gain * self.T_melt
                else:
                    c = np.r_[0.0, cum[a]]
                    heat = M[i] * np.diff(np.interp(np.r_[0.0, cum[i]], c, np.r_[0.0, np.cumsum(v[a] * T[a])]))
            for j in self.below[i]:
                if M[j] < 0:
                    c = np.r_[0.0, cum[j]]
                    gain, heat = gain - M[j] * v[i], heat - M[j] * np.diff(np.interp(np.r_[0.0, cum[i]], c, np.r_[0.0, np.cumsum(v[j] * T[j])]))
            g = self.gate[i]
            if back and g in back:
                gain, heat = gain + back[g][0] * dt * v[i], heat + back[g][0] * dt * v[i] * back[g][1]
            if np.ndim(gain):
                own = V[i] * self.w[i]
                T[i] = (own * T[i] + heat) / (own + gain)
        self.t += dt
        for i in np.flatnonzero(self.front & (M > 0)):
            a = self.up[i]
            size = M[i] if self.mass is None else M[i] * float((self.w[i] * self.stuff.v(0.0, T[i], 0.0)).sum())
            self._pour(i, size, self.T_melt if a < 0 else float((v[a] * T[a]).sum()))
        self._warm()
        new = self.shut & np.isnan(self.frozen)
        self.frozen[new] = self.t
        self.frozen[~self.shut] = np.nan

    def _pour(self, i, volume, T):
        room = (1 - self.f[i]) * self.V[i]
        take = min(volume, room)
        if self.f[i] == 0.0:
            self.T_front[i] = T
        self.T[i] = (self.f[i] * self.V[i] * self.T[i] + take * T) / max(self.f[i] * self.V[i] + take, 1e-300)
        self.f[i] += take / self.V[i]
        if self.f[i] >= FULL:
            self.f[i], self.when[i] = 1.0, self.t
            nxt, rest = self.below[i], volume - take
            if rest > 0 and nxt:
                for j in nxt:
                    self._pour(j, rest * self.A[j] / self.A[nxt].sum(), T)

    # ------------------------------------------------------------------ compressible

    def _density(self):
        """Mean density of every piece at its pressure, and how it grows with pressure. A void opens below zero pressure."""
        p, x = self.p[:, None], self._share()
        at, h = np.maximum(p, 0.0), 1e5
        lo, hi = (1 / self.stuff.v(a, self.T, x) for a in (at, at + h))
        r, d = (self.w * lo).sum(1), (self.w * (hi - lo)).sum(1) / h
        d = np.where(self.p < 0, d / SOFT, d)
        return r + np.minimum(self.p, 0.0) * d, d

    def start_packing(self):
        r, _ = self._density()
        self.mass = self.V * self.f * r
        self.M = self.q * r

    def _storage(self, dt):
        r, d = self._density()
        C = self.V * d / dt
        full = self.f >= FULL
        return np.where(full, (self.V * r - self.mass) / dt - C * self.p, 0.0), np.where(full, C, 0.0)

    def pack(self, dt, taken: dict):
        """Ends a time step of packing, in which the gates have taken these masses (kg, in the whole mould): flows that fit to them exactly, then masses and temperatures."""
        self.solve(Q=self.given[0], P=self.given[1], dt=dt, fixed={g: a[0] / dt for g, a in taken.items()})
        back = {g: (-a[0] / dt, a[1]) for g, a in taken.items() if a[0] < 0}
        self.move(dt, back)
        for i in range(self.N):
            if self.f[i] >= FULL and not self.front[i]:
                self.mass[i] += dt * (self.M[i] - sum(self.M[j] for j in self.below[i])) - (taken[self.gate[i]][0] if self.gate[i] in taken else 0.0)
        for i in np.flatnonzero(self.front):
            self.mass[i] = self.V[i] * self.f[i] * float((self.w[i] / self.stuff.v(0.0, self.T[i], 0.0)).sum())
        # compression warms: dT = T (dv/dT) / cp dp
        x, now = self._share(), np.maximum(self.p, 0.0)
        v = [self.stuff.v(now[:, None], self.T + a, x) for a in (-1.0, 1.0)]
        full = (self.f >= FULL) & ~self.front
        self.T = self.T + np.where(full[:, None], self.T * (v[1] - v[0]) / 2 / self._mix(self.cp, self.T, x) * (now - self.before)[:, None], 0.0)

    # ------------------------------------------------------------------ results

    def way(self, g) -> list[int]:
        """Pieces from the nozzle to a gate."""
        out, i = [], self.end_of[g]
        while i >= 0:
            out.append(i)
            i = self.up[i]
        return out[::-1]

    def sealed(self, g) -> float | None:
        """When the way from the nozzle to a gate had frozen somewhere."""
        t = self.frozen[self.way(g)]
        return float(np.nanmin(t)) if np.isfinite(t).any() else None

    def pieces(self):
        """Ends of every piece, (N, 2, 3), m."""
        out = []
        for i, c in enumerate(self.channels):
            s, n = _along(c.path), int((self.of == i).sum())
            at = np.stack([np.interp(np.linspace(0, s[-1], n + 1), s, c.path[:, k]) for k in range(3)], 1)
            out.append(np.stack([at[:-1], at[1:]], 1))
        return np.concatenate(out)

"""Couples a runner network to the cavity: every gate has a pressure, a flow and a melt temperature of its own.

At a gate the network looks like a source of pressure P behind a conductance Y. Both go into the equations of the cavity as they are: the cells of the gate take up
y (P - p), where y is their share of Y, in the same place where the compressibility of the melt stands. So the gate never gets a wrong pressure that a later step has to correct by more
than it was wrong, and the flow is solved once per pass. With the pressures and flows that come out, the network is solved again. What still differs are the pressures at the places where
the runners branch; that difference gets smaller with every pass and every time step. While the flow rate is given, the flow of the cavity is scaled to it, so the volume is exact.
"""
import math

import numpy as np
import warp as wp

from .stokes import AB, AD, AF, AV, FULL, PART, Grid, div_at, has

F, D = wp.float32, wp.float64
AI = wp.array(dtype=int)
V6 = wp.types.vector(length=6, dtype=wp.float64)
PORT = 16               # bit of `state`: melt comes in here from a runner; the pressure is unknown, as in any full cell
STIFF = 0.2, 20.0       # the conductance between a gate and its runner stays within these limits, times flow / pressure of the whole mould: beyond, the solver of the cavity would lose digits
CLOSE = 0.01            # difference of the pressures on both sides of a gate, relative to that at the nozzle, at which a time step is good enough
PASSES = 8


@wp.kernel(enable_backward=False)
def offer(o: int, at: AI, y: AD, P: AD, T: AF, fresh: int, p0: AD, S: AF, q: AD, inlet: AF):
    i = o + wp.tid()
    c = at[i]
    if fresh != 0:
        S[c] = F(y[i])
        q[c] = y[i] * P[i]
    else:
        S[c] = S[c] + F(y[i])
        q[c] = q[c] + y[i] * (P[i] - p0[c])
    inlet[c] = T[i]


@wp.kernel(enable_backward=False)
def look(o: int, at: AI, g: Grid, st: AB, x: AV, T: AF, a: AD, b: AD, out: wp.array(dtype=V6)):
    i = o + wp.tid()
    c = at[i]
    out[i] = V6(x[c][3], div_at(g, x, c), D(T[c]), a[c], b[c], D(int(st[c])))


@wp.kernel(enable_backward=False)
def pour(o: int, at: AI, into: AD, m: AD, par: AD, feed: AD):
    """Mass that comes in per substep."""
    i = o + wp.tid()
    feed[at[i]] = into[i] * par[0] / par[1] * m[at[i]]


@wp.kernel(enable_backward=False)
def open_up(o: int, fed: AB, solid: int, st: AB, held: AD):
    """State of the cells for packing: which ones are gates that are open and not frozen."""
    c = o + wp.tid()
    b = int(st[c]) & solid
    if (int(st[c]) & PART) != 0:
        if fed[c] != wp.uint8(0) and b == 0:
            b = b | PORT
        b = b | PART | FULL
    st[c] = wp.uint8(b)
    held[c] = D(0.0)


class Feed:
    """The gates of a core.fill.Filling and the runner.Network that they hang on. share: how many times the model is in the part."""

    def __init__(self, fill, net, share: float = 1.0):
        self.fill, self.net, self.share = fill, net, float(share)
        dev, n = fill.dev, len(fill.gates)
        where = [np.flatnonzero(a) for a in fill.gates]
        self.at, self.of, self.n = np.concatenate(where), np.repeat(np.arange(n), [len(a) for a in where]), n
        m = len(self.at)
        self.cells = dev.array(self.at.astype(np.int32), int)
        self.y, self.P, self.T, self.into, self.out, self.zero = dev.zeros(m), dev.zeros(m), dev.zeros(m, F), dev.zeros(m), dev.zeros(m, V6), dev.zeros(fill.num.n)
        self.fed = dev.zeros(fill.num.n, wp.uint8)
        self.rows = []                                                  # (t, pressure at the nozzle, flow there, [pressure at every gate], [flow], [temperature])
        self.which, self.packing = [False] * n, None
        self.seen, self.volume, self.rate_max = None, np.zeros(n), None         # the network when 95 % were filled; volume through every gate and highest shear rates during filling
        f = fill.flow
        self.ask = dev.program(lambda: dev.run(look, m, [self.cells, f.g, f.state, f.x, fill.T, fill.f, fill.f], [self.out]))
        self.tell = dev.program(lambda: dev.run(offer, m, [self.cells, self.y, self.P, self.T, 1, self.zero], [f.S, f.q, fill.inlet_T]))

    def _gates(self, a, how=np.add):
        out = np.zeros(self.n)
        how.at(out, self.of, a)
        return out

    def _set(self, dt=None):
        """P and Y of every gate into its open cells. The model has one part in `per` of the flows of the network."""
        net, m, (on, rho) = self.net, len(self.at), self.live
        y, P, T = np.zeros(m), np.zeros(m), np.full(m, net.T_melt)
        count = self._gates(on.astype(float))
        flow = sum(abs(net.q[i]) for i, a in enumerate(net.up) if a < 0) / max(abs(net.P), 1e5)
        if dt is not None:                                              # and what the plastic in the cavity takes up under pressure
            flow += 1e-9 * net.per * self.fill.num.n * self.fill.flow.vol / dt
        least, most = (a * flow / net.per for a in STIFF)
        for g in range(self.n):
            if not (self.which[g] and count[g]):
                continue
            here = self.of == g
            p, Y = net.supply(g)
            dense = 1.0 if dt is None else rho[here & on].mean()
            Y = Y / (net.per * dense)
            if g in net.at:
                mine, q, b = net.at[g]
                i, near = net.end_of[g], min(max(Y, least), most)
                if Y != near and Y > 0:                                 # the same flow at the pressure that the network has here
                    now = (q + b * (net.p[i] - mine)) / (net.per * dense)
                    p, Y = net.p[i] + now / near, near
            y[here & on], P[here], T[here] = Y / (count[g] * self.fill.flow.vol), p, net.outlet(g)
        self.y.assign(y), self.P.assign(P), self.T.assign(T.astype(np.float32))

    # ------------------------------------------------------------------ filling

    def open(self, which):
        """Gates that the melt has reached and whose valve is open take part. Returns the volume of their cells that was empty."""
        now = [bool(w and self.net.reached(g)) for g, w in enumerate(which)]
        if now == self.which:
            return 0.0
        fill, new = self.fill, np.array(now)[self.of]
        st, f, T, when = (a.numpy().copy() for a in (fill.flow.state, fill.f, fill.T, fill.when))
        st[self.at] = np.where(new, PART | FULL | PORT, np.where(st[self.at] & PORT, PART | FULL, st[self.at]))
        on = self.at[new]
        added = float((1 - np.minimum(f[on], 1)).sum()) * fill.flow.vol
        for g in range(self.n):
            if now[g] and not self.which[g]:
                here = self.at[self.of == g]
                T[here[f[here] < 1]] = self.net.outlet(g)
        f[on] = np.maximum(f[on], 1.0)
        when[on[np.isnan(when[on])]] = fill.time.numpy()[0]
        if fill.fibres:
            A = fill.A.numpy().copy()
            A[on] = fill.inlet.numpy()[on]
            fill.A.assign(A)
        fill.flow.state.assign(st), fill.f.assign(f), fill.T.assign(T), fill.when.assign(when)
        fill.flow.S.zero_(), fill.flow.q.zero_()
        self.which, self.live = now, (new, None)
        self.net.open = {g for g in range(self.n) if now[g]}
        self.net.at = {g: a for g, a in self.net.at.items() if now[g]}
        return added

    def aim(self, Q, limit, P=None):
        """Before a flow solve of the filling. Q: m^3/s into the model; P: the pressure at the nozzle, if that is given instead."""
        self.want = dict(P=P) if P is not None else dict(Q=Q * self.share, limit=limit)
        self.net.solve(**self.want)
        if any(self.which):
            self._set()
            self.tell()

    def idle(self, Q) -> bool:
        """Did no open gate take anything when last asked? Then their cavities are full, and the pressure in them is that of the melt at rest."""
        net = self.net
        if any(abs(a[1]) > 1e-6 * Q * self.share for a in net.at.values()):
            return False
        at = [net.end_of[g] for g in range(self.n)]
        net.at = {g: (net.p[at[g]], 0.0, 0.0) for g in net.at}
        self.state = np.array([net.p[i] if w else 0.0 for i, w in zip(at, self.which)]), np.zeros(self.n)
        return True

    def match(self):
        """After a flow solve: the factor for the flow of the cavity, the volume that enters it per second, and how far the pressures of both sides are apart."""
        net = self.net
        self.ask()
        r, vol = self.out.numpy(), self.fill.flow.vol
        on = self.live[0]
        count = np.maximum(self._gates(on.astype(float)), 1)
        p, q = self._gates(r[:, 0] * on) / count, self._gates(r[:, 1] * on) * vol
        a, total = 1.0, float(q.sum())
        if "Q" in self.want and not net.limited and total > 0:
            have = self.want["Q"] / net.per / total
            a = have if not net.front.any() else min(1.0, have)
        p, q = p * a, q * a
        net.at = {g: (p[g], q[g] * net.per, abs(q[g]) * net.per / max(p[g], 1.0)) for g in range(self.n) if self.which[g]}
        net.solve(**self.want)
        miss = max((abs(net.p[net.end_of[g]] - p[g]) for g in range(self.n) if self.which[g]), default=0.0) / max(abs(net.P), 1.0)
        self.state = p, q
        return a, total * a, miss

    def enters(self):
        """Flow at the nozzle per model, m^3/s."""
        return float(sum(self.net.q[i] for i, a in enumerate(self.net.up) if a < 0)) / self.share

    def note(self, t):
        p, q = self.state if any(self.which) else (np.zeros(self.n), np.zeros(self.n))
        net = self.net
        self.rows.append((t, net.P, self.enters() * self.share, [float(x) if w else None for x, w in zip(p, self.which)], [float(x) * net.per for x in q], [net.outlet(g) if w else None for g, w in enumerate(self.which)]))

    def advance(self, dt):
        self.net.heat(dt)
        self.net.move(dt)
        if any(self.which):
            self.volume += self.state[1] * dt * self.net.per

    def keep(self):
        """Keeps what the results say of the filling."""
        net = self.net
        self.seen = {"P": net.P, "p": net.p.copy(), "f": net.f.copy(), "T": net.bulk(), "which": list(self.which)}

    # ------------------------------------------------------------------ packing

    def start_packing(self, pack, t0, valves):
        """valves(t): for every gate whether it is open, t counted from the beginning of packing."""
        fill, dev, f, m = self.fill, self.fill.dev, pack.flow, len(self.at)
        self.packing, self.valves, self.which, self.t0 = pack, valves, [None] * self.n, t0
        self.net.start_packing()
        self.net.at = {g: (p, q * self.net.rho, b * self.net.rho) for g, (p, q, b) in self.net.at.items()}
        from .pack import SOLID
        n = fill.num.n
        self.ask = dev.program(lambda: dev.run(look, m, [self.cells, f.g, f.state, f.x, fill.T, pack.m, pack.got], [self.out]))
        self.tell = dev.program(lambda: dev.run(offer, m, [self.cells, self.y, self.P, self.T, 0, f.p0], [f.S, f.q, fill.inlet_T]))
        self.states = dev.program(lambda: dev.run(open_up, n, [self.fed, SOLID], [f.state, f.held]))
        self.add = dev.program(lambda: dev.run(pour, m, [self.cells, self.into, pack.m, pack.par], [pack.feed]))

    def begin(self, t, dt, target):
        """Start of a time step. target: pressure at the nozzle, or None once it is shut."""
        now = [bool(w and self.net.reached(g)) for g, w in enumerate(self.valves(t))]
        if now != self.which:
            self.which = now
            fed = np.zeros(self.fill.num.n, np.uint8)
            fed[self.at[np.array(now)[self.of]]] = 1
            self.fed.assign(fed)
        self.states()
        self.ask()
        r = self.out.numpy()
        self.live = (r[:, 5].astype(int) & PORT) > 0, r[:, 3]
        alive = self._gates(self.live[0].astype(float)) > 0
        net = self.net
        net.open = {g for g in range(self.n) if alive[g]}
        net.at = {g: a for g, a in net.at.items() if alive[g]}
        net.given = (0.0, None) if target is None else (None, float(target))
        self.dt, net.before = dt, np.maximum(net.p, 0.0)
        net.heat(dt)
        net._warm()
        self.solve()

    def solve(self):
        Q, P = self.net.given
        self.net.solve(Q=Q, P=P, dt=self.dt)

    def aim_pack(self):
        self._set(self.dt)
        self.tell()

    def match_pack(self):
        """How far the pressures of both sides are apart after a flow solve, relative to that at the nozzle."""
        net, (on, rho) = self.net, self.live
        self.ask()
        r, vol = self.out.numpy(), self.fill.flow.vol
        into = self.y.numpy() * (self.P.numpy() - r[:, 0])
        self.into.assign(into)
        count = np.maximum(self._gates(on.astype(float)), 1)
        p, q = self._gates(r[:, 0] * on) / count, self._gates(into * rho * on) * vol
        rise = np.zeros(self.n)
        for g in net.open:
            old = net.at.get(g)
            # how much more the cavity would take per pascal: what it has just shown, or what its flow says
            shown = (q[g] * net.per - old[1]) / (p[g] - old[0]) if old and abs(p[g] - old[0]) > 1e-3 * max(abs(p[g]), 1e5) else 0.0
            rise[g] = max(shown, abs(q[g]) * net.per / max(abs(p[g]), 1e5))
        net.at = {g: (p[g], q[g] * net.per, rise[g]) for g in net.open}
        self.solve()
        self.state = p, q
        return max((abs(net.p[net.end_of[g]] - p[g]) for g in net.open), default=0.0) / max(abs(net.P), 1e6)

    def end(self, t):
        """After the plastic has moved: the network gives exactly what the cavity has got."""
        self.ask()
        r, vol = self.out.numpy(), self.fill.flow.vol
        mass, T = self._gates(r[:, 4]) * vol, self._gates(r[:, 2]) / self._gates(np.ones(len(self.at)))
        net = self.net
        net.pack(self.dt, {g: (float(mass[g]) * net.per, float(T[g])) for g in range(self.n) if g in net.open})
        p, q = self.state if net.open else (np.zeros(self.n), np.zeros(self.n))
        inflow = float(sum(net.M[i] for i, a in enumerate(net.up) if a < 0))
        self.rows.append((self.t0 + t, net.P, inflow / net.rho, [float(p[g]) if g in net.open else None for g in range(self.n)], [float(mass[g]) * net.per / self.dt / net.rho for g in range(self.n)], [net.outlet(g) if g in net.open else None for g in range(self.n)]))

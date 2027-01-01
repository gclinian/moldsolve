"""Viscosity of the melt as tables that the kernels read, for every law of the form

    stress = tau* F( eta0(T, p) rate / tau* ) ,        ln eta0 = a(T) + b(T) p

Cross, Carreau-Yasuda, power-law and Newtonian melts all have it. Written this way the law can be turned round: the rate at a given stress is
another table, the same for all temperatures. That is what the average over a cell needs (see rheo.py).
"""
import numpy as np
import warp as wp

F = wp.float32
S0, DS, NS = -30.0, 0.1, 1001           # ln of the reduced rate or stress: -30 to 70
T0, DT, NT = 200.0, 0.5, 1201           # K: 200 to 800


@wp.struct
class Law:
    ln_tau: F               # ln tau*
    ln_cap: F               # ln of the largest eta0
    a: wp.array(dtype=F)
    b: wp.array(dtype=F)
    f: wp.array(dtype=F)    # ln(F(s) / s) over ln s
    g: wp.array(dtype=F)    # ln s over ln F


@wp.func
def look_up(t: wp.array(dtype=F), x: F, x0: F, dx: F, n: int) -> F:
    y = wp.clamp((x - x0) / dx, F(0.0), F(n - 1) - F(0.001))
    i = int(y)
    w = y - F(i)
    return t[i] * (F(1.0) - w) + t[i + 1] * w


@wp.func
def ln_eta0(l: Law, T: F, p: F) -> F:
    return wp.min(look_up(l.a, T, F(T0), F(DT), NT) + look_up(l.b, T, F(T0), F(DT), NT) * wp.max(p, F(0.0)), l.ln_cap)


@wp.func
def viscosity_from(l: Law, rate: F, e: F) -> F:
    """e: ln eta0"""
    return wp.exp(e + look_up(l.f, e + wp.log(wp.max(rate, F(1e-12))) - l.ln_tau, F(S0), F(DS), NS))


@wp.func
def viscosity(l: Law, rate: F, T: F, p: F) -> F:
    return viscosity_from(l, rate, ln_eta0(l, T, p))


@wp.func
def ln_driven(l: Law, stress: F) -> F:
    """ln(eta0 rate) for the rate that belongs to a stress. It is the same at every temperature."""
    return look_up(l.g, wp.log(wp.max(stress, F(1e-20))) - l.ln_tau, F(S0), F(DS), NS) + l.ln_tau


CAP = 1e12                               # Pa s. Solid. Much lower values let a frozen layer creep, because the law thins it at high stress


def make(dev, ln_F, ln_eta0_of, tau_star, cap=CAP) -> Law:
    """ln_F(ln s) and ln_eta0_of(T, p) are functions of numpy arrays."""
    x = S0 + DS * np.arange(NS)
    y = ln_F(x)
    if not (np.diff(y) > 0).all():
        raise ValueError("the stress must grow with the rate")
    T = T0 + DT * np.arange(NT)
    a = np.minimum(ln_eta0_of(T, 0.0), 80.0)
    b = (np.minimum(ln_eta0_of(T, 1e6), 80.0) - a) / 1e6
    # beyond the table of F the last slope goes on
    fine = np.linspace(S0 - 400, S0 + DS * (NS - 1) + 2000, 400001)
    lo, hi = (y[1] - y[0]) / DS, (y[-1] - y[-2]) / DS
    yf = np.where(fine < x[0], y[0] + lo * (fine - x[0]), np.where(fine > x[-1], y[-1] + hi * (fine - x[-1]), np.interp(fine, x, y)))
    l = Law()
    l.ln_tau, l.ln_cap = float(np.log(tau_star)), float(np.log(cap))
    l.a, l.b, l.f, l.g = (dev.array(np.asarray(q, np.float32), F) for q in (a, b, y - x, np.interp(x, yf, fine)))
    return l


def viscosity_at(l: Law, rate, T, p=0.0) -> float:
    """One value, on the host."""
    table = lambda t, x, x0, dx: float(np.interp((x - x0) / dx, np.arange(len(t)), t.numpy()))
    e = min(table(l.a, T, T0, DT) + table(l.b, T, T0, DT) * max(p, 0.0), l.ln_cap)
    return float(np.exp(e + table(l.f, e + np.log(rate) - l.ln_tau, S0, DS)))


def cross(n):
    return lambda x: x - np.logaddexp(0.0, (1.0 - n) * x)


def carreau(n, a=2.0):
    return lambda x: x + (n - 1.0) / a * np.logaddexp(0.0, a * x)


def newtonian():
    return lambda x: x


def wlf(D1, D2, A1, A2, D3=0.0):
    """Cross-WLF as commercial data sheets give it: eta0 = D1 exp(-A1 (T - T*) / (A2 + T - T*)), T* = D2 + D3 p and A2 = A2~ + D3 p. Solid below D2."""
    def f(T, p):
        d = T - D2
        return np.where(d > 0, np.log(D1) - A1 * (d - D3 * p) / np.maximum(A2 + d, 1.0), 80.0)
    return f


def wlf_shift(H, T0_, c1, c2, s):
    """eta0 = H exp(-c1 (T - T0 - s p) / (c2 + T - T0)), also below T0."""
    return lambda T, p: np.log(H) - np.maximum(c1 * (T - T0_ - s * p) / np.maximum(c2 + T - T0_, 1.0), -50.0)


def arrhenius(B, Tb, beta=0.0, T_stop=0.0):
    """eta0 = B exp(Tb / T + beta p). This never becomes solid by itself: T_stop is the temperature below which the melt does not flow."""
    return lambda T, p: np.where(T < T_stop, 80.0, np.log(B) + Tb / T + beta * p)


def from_function(dev, viscosity, T_ref, cap=CAP) -> Law:
    """From viscosity(rate, T, p), if that has the form above. T_ref: where the shape of the curve is read off, a melt temperature in K."""
    low = 1e-9                                              # 1/s, slow enough for the plateau
    eta0 = lambda T, p: np.asarray(viscosity(np.full(np.shape(T), low), np.asarray(T, float), np.full(np.shape(T), p)), float)
    e = float(eta0(np.array([T_ref]), 0.0)[0])
    F_ = lambda x: x + np.log(np.maximum(np.asarray(viscosity(np.maximum(np.exp(x) / e, low), np.full(x.shape, float(T_ref)), np.zeros(x.shape)), float), 1e-300) / e)
    return make(dev, F_, lambda T, p: np.log(eta0(T, p)), 1.0, cap)


def from_yaml(dev, doc, cap=CAP) -> Law:
    """The law that the material file has data for."""
    from ..materials import value
    P = doc["params"]
    v = lambda *names: [value(doc, "cross_" + k) for k in names]
    if "cross_D1" in P:
        D1, D2, A1, A2 = v("D1", "D2", "A1", "A2")
        return make(dev, cross(v("n")[0]), wlf(D1, D2, A1, A2, value(doc, "cross_D3") if "cross_D3" in P else 0.0), v("tau")[0], cap)
    if "cross_H" in P:
        n, tau, *w = v("n", "tau", "H", "T0", "c1", "c2", "s")
        return make(dev, cross(n), wlf_shift(*w), tau, cap)
    if "cross_B" in P:
        n, tau, B, Tb = v("n", "tau", "B", "Tb")
        return make(dev, cross(n), arrhenius(B, Tb, value(doc, "cross_beta") if "cross_beta" in P else 0.0, value(doc, "b5") if "b5" in P else 0.0), tau, cap)
    raise KeyError(f"{doc['name']}: no viscosity data (cross_...) in the material file")

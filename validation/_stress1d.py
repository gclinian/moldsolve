"""Residual stress through the thickness of a plate for a GIVEN cavity pressure, and what layer removal would measure on it.

Written separately from the 3-D solver (numpy, graded grid, one column) as a check on it, and to try assumptions in half a second. The plate sticks to the mould until ejection
(no strain in the plane), carries the cavity pressure across its thickness, and is free afterwards. Layers follow the two-domain Tait equation in volume and Maxwell modes in shear.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.linalg import solve_banded


def _volume(eos, p, T):
    d, q = T - eos.b5, np.maximum(p, -1e8)
    branch = lambda b1, b2, b3, b4: (b1 + b2 * d) * (1 - eos.C * np.log1p(q / (b3 * np.exp(-b4 * d))))
    w = 1 / (1 + np.exp(-np.clip((d - eos.b6 * np.maximum(p, 0)) / eos.width, -60, 60)))
    return w * branch(eos.b1L, eos.b2L, eos.b3L, eos.b4L) + (1 - w) * branch(eos.b1S, eos.b2S, eos.b3S, eos.b4S)


def _log_a(glass, T, p):
    d = T - glass.Tr - glass.s * np.maximum(p, 0)
    up = np.maximum(d, 0)
    return np.where(d > 0, -math.log(10) * glass.C1 * up / (glass.C2 + up), np.minimum(-glass.C3 * d, 180.0))


def elastic(eos, glass, T_room):
    """Young's modulus and Poisson's ratio of the cold glass, as in elastic_backend.release."""
    K, G = 1 / float(eos.compressibility(0.0, T_room)), sum(glass.G)
    return 9 * K * G / (3 * K + G), (3 * K - 2 * G) / (2 * (3 * K + G))


def stress(eos, glass, pressure, h, *, T_melt, T_wall, t_eject, k, cp_melt, cp_glass, h_wall=3000.0, T_room=296.0, n=100, dt=0.02, storage=86400.0, bath=None):
    """pressure(t): Pa, t seconds after the melt touches the wall. T_wall: K, or (low side, high side) for uneven cooling. storage: s at T_room before the measurement. bath: (heat transfer, s), what the free plate is dipped in first; otherwise still air.
    Returns z / half thickness, the stress in the plane (MPa), the shrinkage (%) and the curvature of the free plate (1/m, positive = hollow on the low side)."""
    half = np.isscalar(T_wall)
    e = h / 2 * np.sin(np.linspace(0, np.pi / 2, n + 1)) if half else h * (1 - np.cos(np.linspace(0, np.pi, n + 1))) / 2
    zc, w = 0.5 * (e[1:] + e[:-1]), np.diff(e)
    z = zc if half else zc - h / 2
    G, tau = np.array(glass.G)[:, None], np.array(glass.tau)[:, None]
    birth = np.full(n, np.inf)
    T, P, s, t, length, bow = np.full(n, float(T_melt)), np.full(n, pressure(0.0)), np.zeros((len(G), n)), 0.0, 0.0, 0.0
    V = _volume(eos, P, T)
    while t < t_eject + storage - 1e-9:
        inside = t < t_eject - 1e-9
        step = min(dt, t_eject - t) if inside else min(dt + 0.02 * (t - t_eject), t_eject + storage - t)
        # conduction
        c = w * np.where(T > eos.b5, cp_melt, cp_glass) / _volume(eos, np.maximum(P, 0), T) / step
        inner = k / np.diff(zc)
        film = h_wall if inside else bath[0] if bath and t < t_eject + bath[1] else 10.0
        walls = (T_wall if inside else T_room, None) if half else (T_wall if inside else (T_room, T_room))
        hot, cold = (1 / ((e[-1] - zc[-1]) / k + 1 / film), 0.0 if half else 1 / ((zc[0] - e[0]) / k + 1 / film))
        d, r = c.copy(), c * T
        d[:-1] += inner
        d[1:] += inner
        d[-1], d[0] = d[-1] + hot, d[0] + cold
        r[-1] += hot * (walls[0] if half else walls[1])
        r[0] += 0.0 if half else cold * walls[0]
        T = solve_banded((1, 1), np.stack([np.r_[0, -inner], d, np.r_[-inner, 0]]), r)
        t += step
        push = pressure(t) if inside else 0.0
        # stress: xx deviator s = left * old + 2 Ge (de_plane - de_z) / 3, hydrostatic part from the volume, sigma_zz = -push
        u = np.exp(np.clip(math.log(step) - _log_a(glass, T, P), -700, 50))
        if glass.ageing:
            one, decade, least, beat = glass.ageing
            set_ = T < np.maximum(glass.T_set(np.maximum(P, 0)), eos.b5 + eos.b6 * np.maximum(P, 0))
            birth = np.where(set_, np.minimum(birth, t - step), np.inf)
            old_, now = np.where(set_, t - step - birth, 1.0) + 0.1, np.where(set_, t - birth, 1.0) + 0.1                 # age before and after the step
            u = np.maximum(u, np.where(set_, beat * np.maximum(least, 10 ** np.minimum((T - one) / decade, 2.0)) * np.log(now / old_), 0.0))
        x = np.clip(u / tau, 0, 1e20)
        left, Ge = np.exp(-x), G * np.where(x < 1e-6, 1 - x / 2, -np.expm1(-x) / np.maximum(x, 1e-300))
        old, stiff = (left * s).sum(0), Ge.sum(0)
        melt = stiff < 1e4                                      # no memory, and flow brings or takes any mass

        def layers(de):
            across = lambda q: de - 3 * ((push - q) / 2 - old) / (2 * np.maximum(stiff, 1e-30))
            miss = lambda q: np.log(_volume(eos, q, T) / V) - 2 * de - across(q)
            q = P.copy()
            for _ in range(50):
                f = miss(q)
                move = np.clip(-f * 1e3 / (miss(q + 1e3) - f), -2e7, 2e7)
                q = q + move
                if np.abs(move).max() < 1.0:
                    break
            return np.where(melt, push, q), across(q)

        de = np.zeros(n)
        if not inside:
            bend = not half
            force = lambda a, b: (lambda q: np.array([(((push - q) / 2 * ~melt - q) * w).sum(), (((push - q) / 2 * ~melt - q) * z * w).sum() / h]))(layers(a + b * z / h)[0])
            a = b = 0.0
            for _ in range(10):
                f0, tiny = force(a, b), 1e-7
                ja = (force(a + tiny, b) - f0) / tiny
                move = np.linalg.solve(np.stack([ja, (force(a, b + tiny) - f0) / tiny], 1), -f0) if bend else np.array([-f0[0] / ja[0], 0.0])
                a, b = a + move[0], b + move[1]
                if np.abs(move).max() < 1e-11:
                    break
            de, length, bow = a + b * z / h, length + a, bow + b / h
        P, dz = layers(de)
        s = left * s + np.where(melt, 0.0, 2 * Ge * (de - dz) / 3)
        V = np.where(melt, _volume(eos, P, T), V * np.exp(2 * de + dz))
    return {"z": z / (h / 2), "stress_MPa": (s.sum(0) - P) / 1e6, "shrinkage_percent": -100 * length, "curvature_per_m": bow}


def layer_removal(z, stress_MPa, h, E, nu, curvature=0.0):
    """Curvature of a bar while one side is milled away, positive = hollow on the milled side: the measurement of Treuting and Read, run forwards.
    z: heights / half thickness; values from 0 upwards only mean a symmetric profile. curvature: of the whole bar, positive = hollow on the low side.
    Returns heights x, the curvature with x..1 kept (milled from the low side), and with -1..x kept (milled from the high side)."""
    x = np.linspace(-1, 1, 4001)
    s = 1e6 * np.interp(np.abs(x) if np.min(z) >= 0 else x, z, stress_MPa)
    total = lambda f: np.r_[0, np.cumsum(0.5 * (f[1:] + f[:-1]) * np.diff(x))]
    s = s - total(s)[-1] / 2
    s = s - 1.5 * total(s * x)[-1] * x                            # a free bar has no net force and no moment
    N, M = total(s) * h / 2, total(s * x) * (h / 2) ** 2          # force and moment of what lies below x, per width
    with np.errstate(divide="ignore", invalid="ignore"):
        low_kept = 12 * (1 - nu) * (M - N * (x - 1) * h / 4) / (E * ((x + 1) * h / 2) ** 3)
        high_kept = 12 * (1 - nu) * (M - N * (x + 1) * h / 4) / (E * ((1 - x) * h / 2) ** 3)
    return x, high_kept + curvature, low_kept - curvature

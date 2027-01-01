"""Metal parts that lie in the mould and are moulded in (inserts): what they do to the temperature of the plastic around them, and how they hold the part afterwards.

An insert has a temperature of its own in every cell, calculated implicitly. Towards the plastic and the mould it has the contact h. The heat that the plastic gives off to it in a time step
is the heat that it takes up, so nothing is lost; the plastic sees the surface temperature at the beginning of the step.
"""
from __future__ import annotations

from typing import NamedTuple

import numpy as np
from scipy import sparse

from .core.grid import CAVITY
from .materials import value


class Inserts:
    """kind: box of ints, 0 outside of the inserts, i for the i-th one. k, rhocp, T0: one value for each. h_mould: contact with the mould, W/m^2/K, one value for each or for all."""

    def __init__(self, kind, num, h, sym, *, k, rhocp, T0, h_mould):
        kind = np.asarray(kind)
        self.num, self.h, self.vol = num, np.asarray(h, float), float(np.prod(h))
        self.at = np.argwhere(kind > 0)
        n = len(self.at)
        index = np.full(tuple(s + 2 for s in kind.shape), -1)
        index[tuple(self.at.T + 1)] = np.arange(n)
        which = kind[tuple(self.at.T)] - 1
        self.which = which
        self.k, self.rhocp, self.T = (np.asarray(a, float)[which] for a in (k, rhocp, T0))
        h_mould = np.broadcast_to(np.asarray(h_mould, float), len(k))[which]
        plastic = np.pad(num.index, 1)                                  # number of the cell of the part, 0 elsewhere
        rows, cols, off, loss = [], [], [], np.zeros(n)
        faces = {"mine": [], "theirs": [], "area": [], "half": []}
        for ax in range(3):
            area = self.vol / self.h[ax]
            for side in range(2):
                q = self.at + 1
                q[:, ax] += 2 * side - 1
                other, cell = index[tuple(q.T)], plastic[tuple(q.T)]
                edge = (self.at[:, ax] == (kind.shape[ax] - 1 if side else 0)) & bool(sym[2 * ax + side])
                a = np.flatnonzero(other >= 0)
                b = other[a]
                rows.append(a), cols.append(b), off.append(area / (0.5 * self.h[ax] * (1 / self.k[a] + 1 / self.k[b])))
                steel = (other < 0) & (cell == 0) & ~edge
                loss[steel] += area / (1 / h_mould[steel] + 0.5 * self.h[ax] / self.k[steel])
                a = np.flatnonzero(cell > 0)
                for name, v in (("mine", a), ("theirs", cell[a]), ("area", np.full(len(a), area)), ("half", 0.5 * self.h[ax] / self.k[a])):
                    faces[name].append(v)
        rows, cols, off = (np.concatenate(a) for a in (rows, cols, off))
        self.loss = loss                                                # W/K, to the mould
        self.A = sparse.csr_matrix((np.concatenate([-off, np.bincount(rows, off, n) + loss]), (np.concatenate([rows, np.arange(n)]), np.concatenate([cols, np.arange(n)]))), (n, n))
        self.mine, self.theirs, self.area, self.half = (np.concatenate(faces[k]) for k in ("mine", "theirs", "area", "half"))
        size = np.zeros(num.n)
        for ax in range(3):
            for side in range(2):
                size += self.vol / self.h[ax] * ((num.walls >> (2 * ax + side)) & 1) * (num.kind == CAVITY)
        self.share = self.area / size[self.theirs]                      # of the wall of a cell of the part that is this face
        self.surface = self.T[self.mine].copy()
        self.peak = np.array(T0, float)                                 # K, highest temperature of the surface so far, for each
        self.T_mould, self.heat_in, self.heat_out = float(np.mean(T0)), 0.0, 0.0                # J, from the plastic and to the mould, modelled fraction

    def over(self, T):
        """Temperature of what is next to every cell of the part: T of the mould, and the surface of the insert where there is one. Cells that touch both have the mean by area."""
        T = np.array(np.broadcast_to(np.asarray(T, np.float32), self.num.n))
        self.T_mould = float(T[self.num.kind == CAVITY].mean())
        T += np.bincount(self.theirs, self.share * (self.surface - T[self.theirs]), self.num.n).astype(np.float32)
        return T

    def exchange(self, dt, gain, T, T_wall):
        """One time step. gain: heat transfer from every cell of the part to its walls, W/m^3/K; T, T_wall: temperature of the cell and of what is next to it, as the part was calculated with."""
        q = (gain[self.theirs] * (T[self.theirs] - T_wall[self.theirs])).astype(float) * self.vol * self.share                 # W through each face
        C = self.rhocp * self.vol / dt
        rhs = C * self.T + np.bincount(self.mine, q, len(self.T)) + self.loss * self.T_mould
        self.T = _solve(self.A + sparse.diags(C), rhs, self.T)
        self.heat_in += dt * float(q.sum())
        self.heat_out += dt * float((self.loss * (self.T - self.T_mould)).sum())
        self.surface = self.T[self.mine] + q / self.area * self.half
        np.maximum.at(self.peak, self.which[self.mine], self.surface)

    def mean(self):
        """K, for each."""
        return np.bincount(self.which, self.T, len(self.peak)) / np.maximum(np.bincount(self.which, minlength=len(self.peak)), 1)

    def box(self):
        """K, nan outside."""
        a = np.full(self.num.index.shape, np.nan)
        a[tuple(self.at.T)] = self.T
        return a

    def content(self, T0):
        """Heat that the inserts hold above their temperature at the start, J."""
        return float((self.rhocp * self.vol * (self.T - T0)).sum())


class Metal(NamedTuple):
    """The inserts in the elastic step, on the grid of the part."""
    at: np.ndarray              # bool
    E: np.ndarray               # Pa, per cell
    nu: np.ndarray
    strain: np.ndarray          # from ejection to room temperature, if it were free


def metal(kind, docs, T, T_room) -> Metal:
    """docs: the material file of each insert. T: K, its temperature at ejection, per cell."""
    kind = np.asarray(kind)
    each = {k: np.array([0.0, *(value(d, k) for d in docs)])[kind] for k in ("E", "nu", "alpha")}
    return Metal(kind > 0, each["E"], each["nu"], np.where(kind > 0, each["alpha"] * (T_room - np.nan_to_num(T)), 0.0))


def _solve(A, b, x, tol=1e-7, most=2000):
    """Conjugate gradients, diagonally scaled, until the residual is below tol times b. Without `@` between vectors: BLAS would start a thread on every core for it, which wait for each other on a busy computer."""
    dot = lambda u, v: float(np.einsum("i,i->", u, v))
    M, r = 1 / A.diagonal(), b - A @ x
    z = M * r
    p, rz, enough = z, dot(r, z), tol**2 * dot(b, b)
    for _ in range(most):
        if dot(r, r) <= enough:
            return x
        q = A @ p
        a = rz / dot(p, q)
        x, r = x + a * p, r - a * q
        z = M * r
        rz, before = dot(r, z), rz
        p = z + rz / before * p
    raise RuntimeError("the temperature of the inserts did not converge")

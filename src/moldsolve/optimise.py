"""The settings of a case for which a result is best, with few runs. A Gaussian process is fitted to the runs so far, for the goal and for every requirement; the next runs are those from which most
improvement can be expected, given how likely they are to meet the requirements (Jones, Schonlau and Welch 1998, https://doi.org/10.1023/A:1008306431147; with requirements: Gelbart, Snoek and Adams 2014, https://arxiv.org/abs/1403.5607)."""
from __future__ import annotations

import json
import time

import numpy as np
from scipy import linalg, optimize, stats

from .query import _round
from .schema import unit_of
from .study import SIGNS, Runs, asked, limit, shared_remarks, units


class Surface:
    """Gaussian process through the points x (n, d) in the unit cube with values y: constant mean, Matern 5/2 covariance with a length for every axis, and a little noise, because a fine change of the input
    moves the results in small steps."""

    def __init__(self, x, y):
        self.x, self.mean, self.size = np.asarray(x, float), float(np.mean(y)), float(np.std(y)) or 1.0
        self.y = (np.asarray(y, float) - self.mean) / self.size
        d = self.x.shape[1]
        starts = [np.r_[np.full(d, np.log(s)), np.log(1e-2)] for s in (0.3, 1.0)]
        best = min((optimize.minimize(self._cost, s, method="L-BFGS-B", bounds=[(np.log(0.05), np.log(10.0))] * d + [(np.log(1e-4), np.log(0.3))]) for s in starts), key=lambda r: r.fun)
        self._fit(best.x)

    def _cov(self, a, b, length):
        r = np.sqrt(5 * np.maximum((((a[:, None] - b[None]) / length) ** 2).sum(-1), 0))
        return (1 + r + r**2 / 3) * np.exp(-r)

    def _fit(self, p):
        self.length, noise = np.exp(p[:-1]), np.exp(p[-1])
        K = self._cov(self.x, self.x, self.length) + (noise**2 + 1e-8) * np.eye(len(self.x))
        self.L = linalg.cholesky(K, lower=True)
        self.a = linalg.cho_solve((self.L, True), self.y)
        self.scale = max(float(self.y @ self.a) / len(self.y), 1e-12)
        return K

    def _cost(self, p):
        """Minus the logarithm of the likelihood, with the best scale; long lengths are a little more likely from the start."""
        try:
            self._fit(p)
        except linalg.LinAlgError:
            return 1e10
        return 0.5 * len(self.y) * np.log(self.scale) + np.log(np.diag(self.L)).sum() + 0.05 * (p[:-1] ** 2).sum()

    def __call__(self, x):
        """Mean and standard deviation at the points x."""
        k = self._cov(np.atleast_2d(x), self.x, self.length)
        v = linalg.solve_triangular(self.L, k.T, lower=True)
        return self.mean + self.size * (k @ self.a), self.size * np.sqrt(self.scale * np.maximum(1 - (v**2).sum(0), 1e-12))


def _not_met(v, most, ran):
    """Values of a requirement, with one that is clearly too large in place of nan where the run itself was fine."""
    known = v[np.isfinite(v)]
    worst = max([most, *known])
    return np.where(ran & ~np.isfinite(v), worst + max(float(np.std(known)) if len(known) else 0.0, 0.1 * abs(worst), 1e-12), v)


def propose(x, goal, limits, n, rng):
    """The next n points. goal: to be small, nan where a run gave none. limits: [(values, largest one that is allowed)], nan as before; nan where the goal is known: not met,
    because the run has no such result, e.g. no time of freezing when it was not frozen at ejection."""
    x, goal, out = np.asarray(x, float), np.asarray(goal, float), []
    x, goal, limits = x.copy(), goal.copy(), [(_not_met(np.asarray(v, float), most, np.isfinite(goal)), most) for v, most in limits]
    for _ in range(n):
        ran = np.isfinite(goal)
        if ran.sum() < 2:
            out.append(rng.random(x.shape[1]))
        else:
            want, need = Surface(x[ran], goal[ran]), [(Surface(x[ran], v[ran]), most) for v, most in limits]
            good = ran & np.logical_and.reduce([np.ones(len(x), bool), *(v <= most for v, most in limits)])
            works = Surface(x, ran.astype(float)) if not ran.all() else None

            def chance(q):
                p = np.ones(len(np.atleast_2d(q)))
                for s, most in need:
                    m, sd = s(q)
                    p *= stats.norm.cdf((most - m) / sd)
                return p * np.clip(works(q)[0], 0.0, 1.0) if works else p

            def gain(q):
                if not good.any():                                                      # first find settings that are allowed at all
                    return chance(q)
                m, sd = want(q)
                z = (goal[good].min() - m) / sd
                return sd * (z * stats.norm.cdf(z) + stats.norm.pdf(z)) * chance(q)
            at = x[np.flatnonzero(good)[goal[good].argmin()]] if good.any() else x[ran][0]
            tries = np.clip(np.concatenate([rng.random((2000, x.shape[1])), at + rng.normal(0, 0.05, (500, x.shape[1]))]), 0, 1)
            g = gain(tries)
            q = tries[g.argmax()]
            found = optimize.minimize(lambda p: -np.log(gain(p)[0] + 1e-300), q, method="L-BFGS-B", bounds=[(0, 1)] * x.shape[1])
            out.append(np.clip(found.x, 0, 1) if np.isfinite(found.fun) and gain(found.x)[0] > g.max() else q)
            x, goal = np.vstack([x, out[-1]]), np.append(goal, want(out[-1])[0])         # runs of the same round: as if this one had given what is expected
            limits = [(np.append(v, s(out[-1])[0]), most) for (v, most), (s, _) in zip(limits, need)]
            continue
        x, goal, limits = np.vstack([x, out[-1]]), np.append(goal, np.nan), [(np.append(v, np.nan), most) for v, most in limits]
    return np.array(out)


def optimise(path, between: dict[str, list], goal: str, *, require=(), runs=None, change=None, jobs=None, device=None, threads=None, output=None, log=print) -> dict:
    """Search `between` ({entry: [low, high]}) for the lowest `goal` ("-name": highest) among runs that fill the part and meet `require`. runs: how many at most, by default 10 and 6 more for each entry.
    Runs that are there already are used, so a search that was stopped goes on."""
    limits, sign, name = [limit(r) for r in require], -1.0 if goal.startswith("-") else 1.0, goal.removeprefix("-")
    if unit_of(name) is None:
        raise ValueError(f"no result {name!r}; `moldsolve schema --results` lists them")
    if not between or any(not isinstance(v, list) or len(v) != 2 or not all(isinstance(q, (int, float)) for q in v) or not v[0] < v[1] for v in between.values()):
        raise ValueError("write the range of each entry as entry=[low, high], e.g. melt_C=[210, 240]")
    keys, lo, hi = list(between), *np.array(list(between.values()), float).T
    runs, rng = runs or 10 + 6 * len(keys), np.random.default_rng(1)
    want = lambda u: {k: float(f"{v:.4g}") for k, v in zip(keys, lo + u * (hi - lo))}
    R = Runs(path, change=change, device=device, jobs=jobs, threads=threads, output=output, log=log, total=runs)
    ends = R.plan([{k: float(f"{v:.4g}") for k, v in zip(keys, x)} for x in (lo, hi)])            # both ends must be possible before anything runs
    asked(ends[0]["given"], [name, *(k for k, _, _ in limits)])
    target = R.place / f"{R.name}_optimum.json"
    rows, points, began = [], [], time.time()

    def number(r, k):
        v = r.get(k)
        return float(v) if isinstance(v, (int, float)) and r.get("status") == "ok" else np.nan

    def allowed(r):
        return np.isfinite(number(r, name)) and all(SIGNS[s](number(r, n), v) for n, s, v in limits)

    def answer():
        common, shown = shared_remarks(rows)
        fit = [r for r in shown if allowed(r)]
        best = min(fit, key=lambda r: sign * r[name]) if fit else None
        out = {"case": str(path), "goal": ("highest " if sign < 0 else "lowest ") + name, "between": between, "require": list(require), "runs": len(rows), "best": best, "remarks_on_all": common}
        notes = []
        if best is None:
            notes.append("no run fills the part and meets all requirements")
        else:
            at_edge = [f"{k} ({'lowest' if best['change'][k] < (a + b) / 2 else 'highest'} value)" for k, a, b in zip(keys, lo, hi) if min(best["change"][k] - a, b - best["change"][k]) < 0.02 * (b - a)]
            if at_edge:
                notes.append(f"the best run lies at the edge of the range of {', '.join(at_edge)}: a wider range may give a better one, if it is possible in practice")
            ok = np.array([np.isfinite(number(r, name)) for r in rows])
            if ok.sum() >= len(keys) + 3:
                x, y = np.array(points)[ok], np.array([sign * number(r, name) for r in rows])[ok]
                s, u = Surface(x, y), (np.array([best["change"][k] for k in keys]) - lo) / (hi - lo)
                line = np.linspace(0, 1, 101)
                spread = max(float(np.ptp(y)), 1e-30)
                out["around_the_best"] = {}
                for i, k in enumerate(keys):
                    q = np.repeat(u[None], 101, 0)
                    q[:, i] = line
                    m = s(q)[0]
                    near = line[m <= m.min() + 0.1 * spread]
                    out["around_the_best"][k] = {"nearly_as_good_from": float(f"{lo[i] + near.min() * (hi[i] - lo[i]):.4g}"), "to": float(f"{lo[i] + near.max() * (hi[i] - lo[i]):.4g}"), f"moves_{name}_by": _round(float(np.ptp(m)), 3)}
        for k in dict.fromkeys(k for k, _, _ in limits):
            if none := sum(r.get("status") == "ok" and k in r and r[k] is None for r in rows):
                notes.append(f"{k} is null in {none} of {len(rows)} runs, which counts as not met" + (": not solid at ejection. A later eject_s shows when" if k.endswith(("frozen_s", "solid_s", "solid_after_s")) else ""))
        return out | {"rows": shown, "units": units(shown), **({"notes": notes} if notes else {}), "written": str(target)}

    while len(rows) < runs:
        n = min(R.jobs, runs - len(rows))
        first = 2 * len(keys) + 2
        if len(rows) < first:                                                            # spread over the whole range
            new = stats.qmc.Sobol(len(keys), seed=1).random(64)[len(rows):len(rows) + min(n, first - len(rows))]
        else:
            new = propose(np.array(points), [sign * number(r, name) for r in rows], [(np.array([(1 if s[0] == "<" else -1) * number(r, k) for r in rows]), v if s[0] == "<" else -v) for k, s, v in limits], n, rng)
        new = [want(u) for u in new]
        done = [r["change"] for r in rows]
        fresh = [c for i, c in enumerate(new) if c not in done and c not in new[:i]]
        if not fresh:
            log("the search has come to rest")
            break
        plan = R.plan(fresh)
        R.run(plan)
        rows += [R.row(p, (name, *(k for k, _, _ in limits))) for p in plan]
        points += [(np.array([c[k] for k in keys]) - lo) / (hi - lo) for c in fresh]
        target.write_text(json.dumps(answer(), indent=1))
        if best := answer()["best"]:
            log(f"best so far: {json.dumps(best['change'])} with {name} {best[name]:.5g}")
    log(f"done in {time.time() - began:.0f} s; written: {target}")
    return answer()

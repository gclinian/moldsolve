"""Many runs of one case with other values: which entry changes what, and which settings are best."""
from __future__ import annotations

import itertools
import json
import os
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .case import fingerprint, load_case, named
from .query import _round
from .schema import RESULTS, CaseError

SHOWN = ("status", "fill_time_s", "injection_pressure_max_MPa", "clamp_force_max_kN", "hottest_C", "gate_frozen_s", "solid_at_ejection", "part_mass_g", "missing_depth_max_um", "mean_linear_shrinkage_percent", "warpage_max_um", "warpage_rms_um",
         "residual_stress_mises_max_MPa")
SIGNS = {"<=": lambda a, b: a <= b, ">=": lambda a, b: a >= b, "<": lambda a, b: a < b, ">": lambda a, b: a > b}


def variants(vary: dict[str, list], full=False) -> list[dict]:
    """Changes to the case, the case as it is first. full: every combination instead of one entry at a time."""
    if full:
        return [dict(zip(vary, x)) for x in itertools.product(*vary.values())]
    return [{}] + [{k: x} for k, v in vary.items() for x in v]


def limit(text):
    for sign in SIGNS:
        name, found, value = text.partition(sign)
        if found:
            try:
                if name.strip() in RESULTS:
                    return name.strip(), sign, float(value)
            except ValueError:
                pass
            break
    raise ValueError(f"{text!r}: write a requirement as result<=value with a name from `moldsolve schema --results`, e.g. injection_pressure_max_MPa<=80")


class Runs:
    """Runs of one case with changes, several at the same time on a CPU. What is there already with the same input is not calculated again. total: how many there will be, if known."""

    def __init__(self, path, *, change=None, device=None, jobs=None, threads=None, output=None, log=print, total=None):
        self.path, self.change, self.output, self.log = path, change or {}, output, log
        self.cores = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1
        if device is None:
            from .core.device import Device
            device = Device(None, 1).device.alias
        self.device, self.on_cpu, self.total = device, str(device) == "cpu", total
        self.jobs, self.given = max(1, jobs or (self.cores // 4 if self.on_cpu else 1)), threads
        self.at_most(total)
        self.lock, self.count, self.names = threading.Lock(), itertools.count(1), {}

    def at_most(self, n):
        """Not more jobs than runs; the threads are shared among them."""
        self.total, self.jobs = n, min(self.jobs, n or self.jobs)
        self.threads = self.given or (max(1, self.cores // self.jobs) if self.on_cpu else None)

    def plan(self, changes) -> list[dict]:
        """One entry for every change that gives another run. Raises CaseError with all that is wrong, before anything runs."""
        plan, found, seen = [], [], set()
        for x in changes:
            want = named(self.path, self.change | x)
            try:
                c = load_case(self.path, self.output, want)
            except CaseError as e:
                found += [q | {"problem": f"{q['problem']} (with {json.dumps(x)})" if x else q["problem"]} for q in e.problems if q not in found]
                continue
            mark = fingerprint(c)
            if mark not in seen:                                    # a value that is the one of the case already
                seen.add(mark)
                plan.append({"change": x, "all": want, "name": c["name"], "file": c["output"] / f"{c['name']}.json", "mark": mark})
        if found:
            raise CaseError(found)
        names = [p["name"] for p in plan]
        for p in plan:
            if names.count(p["name"]) > 1 or self.names.get(p["name"], p["mark"]) != p["mark"]:              # long values are cut off in names
                p["name"] += f"_{p['mark'][:6]}"
                p["file"], p["all"] = p["file"].with_name(p["name"] + ".json"), p["all"] | {"name": p["name"]}
            self.names[p["name"]] = p["mark"]
        own = load_case(self.path, self.output, self.change)
        self.place, self.name = own["output"], load_case(self.path, self.output)["name"]
        return plan

    def known(self, p):
        try:
            s = json.loads(p["file"].read_text())
        except (OSError, ValueError):
            return None
        return s if s.get("fingerprint") == p["mark"] and not any(f.endswith("_state.npz") for f in s["files"]) else None      # with a state file it lacks the elastic step

    def _one(self, p, after):
        s, again = self.known(p), True
        if s is None:
            again = False
            args = [sys.executable, "-m", "moldsolve", "run", str(self.path), "--json", "--quiet", *(x for k, v in p["all"].items() for x in ("--set", f"{k}={json.dumps(v)}")), *(["--output", str(self.output)] if self.output else []),
                    *(["--threads", str(self.threads)] if self.threads else []), "--device", str(self.device)]
            done = subprocess.run(args, capture_output=True, text=True, stdin=subprocess.DEVNULL)
            s = self.known(p)
            if s is None:
                try:
                    p["error"] = json.loads(done.stdout)["problems"][0]["problem"]
                except (ValueError, KeyError, IndexError):
                    p["error"] = done.stderr.strip()[-500:] or f"ended with code {done.returncode}"
        p["summary"] = s
        with self.lock:
            self.log(f"  {next(self.count)}{f' of {self.total}' if self.total else ''}: {p['name']}: " + (f"failed: {p['error']}" if s is None else "was there already" if again else f"{s['status']}, {sum(s['wall_time_s'].values()):.0f} s"))
            after()

    def run(self, plan, after=lambda: None):
        """after: called when one is done, one at a time."""
        self.place.mkdir(parents=True, exist_ok=True)
        with ThreadPoolExecutor(self.jobs) as pool:
            list(pool.map(lambda p: self._one(p, after), plan))

    @staticmethod
    def row(p, more=()) -> dict:
        s, row = p.get("summary"), {"change": p["change"], "result": str(p["file"])}
        if s is None:
            return row | ({"error": p["error"]} if "error" in p else {"state": "not done"})
        return row | _round({k: s[k] for k in dict.fromkeys([*SHOWN, *more]) if k in s})


def study(path, vary: dict[str, list], *, full=False, change=None, best=None, require=(), jobs=None, device=None, threads=None, output=None, log=print) -> dict:
    """Run a case with every value of `vary` ({entry: [values]}), several at the same time on a CPU. Runs that are there already with the same input are not repeated, so a study that was stopped goes on.
    change: for all runs. best: a result to be as small as possible ("-name": as large as possible) among the runs that fill and meet `require`, e.g. ["injection_pressure_max_MPa<=80"]."""
    limits = [limit(x) for x in require]
    goal = best.removeprefix("-") if best else None
    if goal and goal not in RESULTS:
        raise ValueError(f"no result {goal!r}; `moldsolve schema --results` lists them")
    if not vary or any(not isinstance(v, list) or not v for v in vary.values()):
        raise ValueError("a study needs at least one entry with a list of values, e.g. melt_C=[220, 230, 240]")
    R = Runs(path, change=change, device=device, jobs=jobs, threads=threads, output=output, log=log)
    plan = R.plan(variants(vary, full))
    R.at_most(len(plan))
    began = time.time()
    target = R.place / f"{R.name}_study.json"

    def answer():
        rows = [R.row(p, [*([goal] if goal else []), *(x[0] for x in limits)]) for p in plan]
        out = {"case": str(path), "runs": len(rows), "units": {k: RESULTS[k][0] for k in SHOWN if RESULTS[k][0]}, "rows": rows}
        if not full and plan[0].get("summary"):
            out["effect"] = _effects(rows)
        if goal:
            fit = [r for r in rows if isinstance(r.get(goal), (int, float)) and r.get("status") == "ok" and all(isinstance(r.get(n), (int, float)) and SIGNS[s](r[n], v) for n, s, v in limits)]
            out["best"] = min(fit, key=lambda r: -r[goal] if best.startswith("-") else r[goal]) if fit else None
            if not fit:
                out["note"] = "no run that fills the part meets all requirements"
        return out | {"written": str(target)}

    log(f"{len(plan)} runs on {R.device}, {R.jobs} at a time" + (f" with {R.threads} threads each" if R.threads else ""))
    R.run(plan, lambda: target.write_text(json.dumps(answer(), indent=1)))
    log(f"done in {time.time() - began:.0f} s; written: {target}")
    return answer()


def _effects(rows) -> dict:
    """Per entry: how far each result moves over its values, the largest relative changes first. Only for runs that change one entry at a time."""
    base, out = rows[0], {}
    for r in rows[1:]:
        (k, _), = r["change"].items()
        out.setdefault(k, []).append(r)
    effect = {}
    for k, mine in out.items():
        moved = {}
        for n in SHOWN[1:]:
            v = [r[n] for r in [base, *mine] if isinstance(r.get(n), (int, float))]
            if len(v) > 1 and max(v) > min(v):
                moved[n] = {"from": min(v), "to": max(v), "percent": _round(100 * (max(v) - min(v)) / max(abs(x) for x in v), 2)}
        effect[k] = dict(sorted(moved.items(), key=lambda x: -x[1]["percent"]))
    return effect

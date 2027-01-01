"""The commands of `moldsolve` as tools for AI agents, over the Model Context Protocol (standard input and output). Needs the extra [mcp].

Every tool runs the command of the same name in a process of its own, so both give the same answers. A run goes on in the background: clients do not wait for minutes.
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

_runs: dict[str, dict] = {}


def _start(case, *args) -> str:
    """Begin a command in the background; the id under which run_status knows it."""
    number = f"run{len(_runs) + 1}"
    place = Path(tempfile.mkdtemp(prefix=f"moldsolve-{number}-"))
    with open(place / "answer.json", "w") as out, open(place / "log.txt", "w") as err:
        p = subprocess.Popen(_command(*args), stdout=out, stderr=err, stdin=subprocess.DEVNULL)
    _runs[number] = {"process": p, "place": place, "began": time.time(), "case": case}
    return number


def _command(*args) -> list[str]:
    return [sys.executable, "-m", "moldsolve", *map(str, args), "--json"]


def _ask(*args) -> dict[str, Any]:
    done = subprocess.run(_command(*args), capture_output=True, text=True, stdin=subprocess.DEVNULL)
    try:
        return json.loads(done.stdout)
    except ValueError:
        return {"ok": False, "error": "calculation" if done.returncode != 2 else "input", "problems": [{"at": "", "problem": (done.stderr.strip() or f"ended with code {done.returncode}")[-2000:]}]}


def _sets(change: dict | None) -> list[str]:
    return [x for k, v in (change or {}).items() for x in ("--set", f"{k}={json.dumps(v)}")]


def _place(p) -> str:
    return ",".join(str(float(x)) for x in p)


def _options(**k) -> list[str]:
    return [x for n, v in k.items() if v is not None for x in (f"--{n}", str(v))]


def build():
    """The server, not yet running."""
    from mcp.server.mcpserver import Image, MCPServer

    from .cli import answer  # noqa: F401  the commands must import
    server = MCPServer("moldsolve", instructions="Injection-moulding simulation: filling, packing, mould temperature, warpage, residual stress. Read `guide` first. Usual order: inspect_part, new_case, check_case, start_run or start_study or start_optimisation, run_status, "
                       "query_result, show_result, compare_results. Paths are those of the machine on which this server runs; better give them in full. Lengths mm, temperatures C, pressures MPa.")
    tool = server.tool(structured_output=False)

    @tool
    def guide() -> str:
        """How to work with this program, in one page: the order of the steps, units, resolution, what to ask the user, and what the results are worth."""
        return Path(__file__).with_name("guide.md").read_text()

    @tool
    def case_schema(results: bool = False) -> dict[str, Any]:
        """All entries of a case file as JSON Schema. results=True: instead, unit and meaning of every number and field that a run gives."""
        return _ask("schema", *["--results"] * results)

    @tool
    def list_materials(material: str | None = None) -> dict[str, Any]:
        """The material files that come with the program: whether they are complete, what is missing, and the settings of published experiments. material: only this one, or a file of your own."""
        return _ask("materials", *[material] * (material is not None))

    @tool
    def inspect_part(stl: str, unit_mm: float = 1.0) -> dict[str, Any]:
        """Size, volume, wall thickness, outer faces (where a gate may be), planes of symmetry and useful cell sizes of a part. stl: a STEP file, or a closed STL surface. unit_mm: length of one unit of an STL file, 25.4 for inches."""
        return _ask("inspect", stl, "--unit", unit_mm)

    @tool
    def new_case(stl: str, output: str, entries: dict[str, Any] | None = None, unit_mm: float = 1.0) -> dict[str, Any]:
        """Write a draft of a case file (YAML) for a part, with null where a decision or a value is needed. output: path of the new file; an existing one is not overwritten. entries: what is known already,
        e.g. {"material": "ps_678e", "melt_C": 220}. Edit the file afterwards, or give other values to check_case and start_run as `change`."""
        return _ask("new", stl, "--output", output, "--unit", unit_mm, *_sets(entries))

    @tool
    def check_case(case: str, change: dict[str, Any] | None = None) -> dict[str, Any]:
        """Is a case ready to run? Either everything that is wrong with it, or what will be calculated, how fine the grid is, and how long it takes. change: other values than in the file, e.g. {"melt_C": 230, "switch_over.filled": 0.98}; null takes an entry out."""
        return _ask("check", case, *_sets(change))

    @tool
    def start_run(case: str, change: dict[str, Any] | None = None, name: str | None = None, output: str | None = None, device: str | None = None, threads: int | None = None) -> dict[str, Any]:
        """Start the calculation of a case in the background; ask run_status with the id it returns. change: as for check_case; the results are then named after the change, or after `name`. output: directory.
        device: cpu or cuda:0, by default the GPU if there is one. threads: on a CPU; runs at the same time must share its cores."""
        known = _ask("check", case, *_sets(change), *_options(name=name))
        if not known["ok"]:
            return known
        number = _start(case, "run", case, *_sets(change), *_options(name=name, output=output, device=device, threads=threads))
        return {"ok": True, "run": number, "cells": known["cells"], "about_s": known["about_s"], "remarks": known["remarks"]}

    @tool
    def start_study(case: str, vary: dict[str, list[Any]], full: bool = False, change: dict[str, Any] | None = None, best: str | None = None, require: list[str] | None = None, jobs: int | None = None, device: str | None = None, output: str | None = None) -> dict[str, Any]:
        """Run a case with several values of some entries, in the background; run_status then gives a table of results, and which entry changes what. vary: {"melt_C": [220, 230], "pack_MPa": [[[0, 40], [8, 40]], [[0, 60], [8, 60]]]}.
        One entry at a time, or with full=True every combination. change: for all runs. best: the result to be lowest, e.g. "warpage_max_um" ("-name": highest), among runs that meet `require`, e.g. ["injection_pressure_max_MPa<=80"].
        jobs: runs at the same time. Runs that exist already are not repeated, so a stopped study goes on where it was."""
        known = _ask("check", case, *_sets(change))
        if not known["ok"]:
            return known
        from .study import variants
        args = [x for k, v in vary.items() for x in ("--vary", f"{k}={json.dumps(v)}")] + ["--full"] * full + _sets(change) + ([f"--best={best}"] if best else []) + [f"--require={r}" for r in require or []]
        n = len(variants({k: v if isinstance(v, list) else [v] for k, v in vary.items()}, full))
        return {"ok": True, "run": _start(case, "study", case, *args, *_options(jobs=jobs, device=device, output=output)), "runs": n, "about_s_for_one_run_alone": known["about_s"], "remarks": known["remarks"]}

    @tool
    def start_optimisation(case: str, between: dict[str, list[float]], goal: str, require: list[str] | None = None, runs: int | None = None, change: dict[str, Any] | None = None, jobs: int | None = None, device: str | None = None, output: str | None = None) -> dict[str, Any]:
        """Search the settings for which a result is lowest, with few runs, in the background; run_status then gives the best run, and how far each entry may move from it. between: {"melt_C": [210, 240], "pack_pressure_MPa": [20, 80]}.
        goal: e.g. "warpage_max_um" ("-name": highest). require: what a run must meet, e.g. ["missing_depth_max_um<=20"]. runs: at most; by default 10, and 6 more for each entry. change: for all runs. Use few cells, then run the best settings with more."""
        known = _ask("check", case, *_sets(change))
        if not known["ok"]:
            return known
        args = [f"--between={k}={json.dumps(v)}" for k, v in between.items()] + _sets(change) + [f"--goal={goal}"] + [f"--require={r}" for r in require or []]
        return {"ok": True, "run": _start(case, "optimise", case, *args, *_options(runs=runs, jobs=jobs, device=device, output=output)), "runs": runs or 10 + 6 * len(between), "about_s_for_one_run_alone": known["about_s"], "remarks": known["remarks"]}

    @tool
    def run_status(run: str, wait_s: float = 20.0) -> dict[str, Any]:
        """State of a run: running, done (then with its results) or failed. Waits up to wait_s seconds (at most 50) for it to end."""
        if run not in _runs:
            return {"ok": False, "error": "input", "problems": [{"at": "run", "problem": f"no run {run!r}; there are {', '.join(_runs) or 'none'}"}]}
        r = _runs[run]
        try:
            r["process"].wait(max(0.0, min(wait_s, 50.0)))
        except subprocess.TimeoutExpired:
            return {"ok": True, "state": "running", "since_s": round(time.time() - r["began"]), "progress": (r["place"] / "log.txt").read_text().splitlines()[-3:]}
        text = (r["place"] / "answer.json").read_text()
        said = json.loads(text) if text.strip() else {"ok": False, "error": "calculation", "problems": [{"at": "", "problem": (r["place"] / "log.txt").read_text()[-2000:]}]}
        return {"state": "done" if said["ok"] else "failed", **said}

    @tool
    def stop_run(run: str) -> dict[str, Any]:
        """Stop a run that is not needed any more."""
        if run not in _runs:
            return {"ok": False, "error": "input", "problems": [{"at": "run", "problem": f"no run {run!r}"}]}
        _runs[run]["process"].terminate()
        return {"ok": True, "state": "stopped"}

    @tool
    def query_result(result: str, field: str | None = None, at: list[list[float]] | None = None, line: list[list[float]] | None = None, points: int | None = None, highest: int | None = None, lowest: int | None = None,
                     above: float | None = None, below: float | None = None, box: list[list[float]] | None = None, history: str | None = None) -> dict[str, Any]:
        """Ask a finished run (result: its .json file). Without a field: all fields with their range. With a field: range, percentiles and where the extremes lie, or one of: at [[x, y, z], ...] values at places;
        line [[x, y, z], [x, y, z]] values between two places; highest or lowest N values apart from each other; above / below a value: connected regions with their extent. box [[low], [high]] limits range, highest and lowest.
        history: a quantity over time, "list" for which there are. Places in mm."""
        args = ["query", result, *[field] * (field is not None)]
        args += [x for p in at or [] for x in (f"--at={_place(p)}",)]
        for n, pair in (("line", line), ("box", box)):
            if pair:
                args += [f"--{n}", *(f" {_place(p)}" for p in pair)]                    # the space keeps a minus sign from looking like an option
        args += _options(points=points, top=highest, bottom=lowest) + [f"--{n}={v}" for n, v in (("above", above), ("below", below)) if v is not None]
        return _ask(*args, *(["--history", *[history] * (history != "list")] if history is not None else []))

    @tool
    def show_result(result: str, field: str, section: dict[str, float] | None = None, view: list[str] | None = None, exaggerate: float | None = None, limits: list[float] | None = None, output: str | None = None) -> list[Any]:
        """A picture (PNG) of a field of a finished run: the part in colour from above and from below; for warpage and displacement in its changed shape, drawn larger than it is. section {"y": 0} or {"z": 1.5}: a cut at this place in mm
        instead. view: other directions, of above, below, x, -x, y, -y, z, -z, or "1,1,1" to the viewer. limits [low, high] of the colours, to compare runs. output: path of the file, by default next to the results."""
        args = ["picture", result, field] + [f"--view={v}" for v in view or []] + [x for k, v in (section or {}).items() for x in ("--section", f"{k}={v}")] + _options(exaggerate=exaggerate, output=output)
        said = _ask(*args, *(["--limits", *(f" {v}" for v in limits)] if limits else []))
        return [said, Image(path=said["picture"])] if said["ok"] else [said]

    @tool
    def compare_results(results: list[str]) -> dict[str, Any]:
        """What differs between two or more runs (their .json files): entries of the case and results."""
        return _ask("compare", *results)

    return server


def serve() -> None:
    try:
        server = build()
    except ImportError as e:
        sys.exit(f'moldsolve mcp needs the MCP package for Python: pip install "mcp>=2.4,<3" ({e})')
    try:
        server.run("stdio")
    finally:
        for r in _runs.values():                            # nobody can ask for them any more
            if r["process"].poll() is None:
                r["process"].terminate()

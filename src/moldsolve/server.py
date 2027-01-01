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
    from mcp.server.mcpserver import MCPServer

    from .cli import answer  # noqa: F401  the commands must import
    server = MCPServer("moldsolve", instructions="Injection-moulding simulation: filling, packing, mould temperature, warpage, residual stress. Read `guide` first. Usual order: inspect_part, new_case, check_case, start_run, run_status, "
                       "query_result, compare_results. Paths are those of the machine on which this server runs; better give them in full. Lengths mm, temperatures C, pressures MPa.")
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
        """Size, volume, wall thickness, outer faces (where a gate may be), planes of symmetry and useful cell sizes of a closed STL surface. unit_mm: length of one unit of the file, 25.4 for inches."""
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
        number = f"run{len(_runs) + 1}"
        place = Path(tempfile.mkdtemp(prefix=f"moldsolve-{number}-"))
        with open(place / "answer.json", "w") as out, open(place / "log.txt", "w") as err:
            p = subprocess.Popen(_command("run", case, *_sets(change), *_options(name=name, output=output, device=device, threads=threads)), stdout=out, stderr=err, stdin=subprocess.DEVNULL)
        _runs[number] = {"process": p, "place": place, "began": time.time(), "case": case}
        return {"ok": True, "run": number, "cells": known["cells"], "about_s": known["about_s"], "remarks": known["remarks"]}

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

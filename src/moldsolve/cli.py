"""The command `moldsolve`, also `python -m moldsolve`. Every command gives its answer as text, or with --json as one JSON object on standard output and nothing else there.

Exit codes: 0 done; 2 something is wrong with the input, and all that is wrong is listed; 3 the calculation failed.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from contextlib import contextmanager
from functools import partial
from pathlib import Path

COMMANDS = ("guide", "inspect", "new", "check", "run", "study", "optimise", "query", "picture", "compare", "materials", "schema", "mcp")
INPUT = (ValueError, KeyError, OSError)              # what the program raises for a bad input; CaseError is a ValueError


def _value(text):
    """The value of an entry, written as in the case file."""
    import yaml
    try:
        return float(text)
    except ValueError:
        pass
    try:
        return yaml.safe_load(text)
    except yaml.YAMLError as e:
        raise ValueError(f"{text!r} cannot be read as a value: {e}") from None


def _settings(pairs):
    out = {}
    for p in pairs or []:
        key, sign, text = p.partition("=")
        if not sign:
            raise ValueError(f"--set {p}: write it as entry=value, e.g. --set melt_C=230")
        v = _value(text)
        out[key.strip()] = int(v) if isinstance(v, float) and v.is_integer() else v
    return out


def _change(a) -> dict:
    """The entries changed on the command line. Without --name the results get a name that says what was changed, so that they do not overwrite those of the case as it is."""
    change = _settings(a.set)
    if a.cell is not None:
        change["cell_mm"] = a.cell
    if a.name:
        change["name"] = a.name
    from .case import named
    return named(a.case, change)


def _point(text):
    try:
        p = [float(x) for x in text.split(",")]
    except ValueError:
        p = []
    if len(p) != 3:
        raise argparse.ArgumentTypeError(f"{text!r}: write a place as x,y,z in mm, e.g. 10,0,2.5")
    return p


def _cut(text):
    axis, _, at = text.partition("=")
    try:
        return {axis: float(at)} if axis in ("x", "y", "z") else 1 / 0
    except (ValueError, ZeroDivisionError):
        raise argparse.ArgumentTypeError(f"{text!r}: write a section as axis=mm, e.g. y=0 or z=1.5") from None


def _signs(argv) -> list[str]:
    """argparse takes -39,-15,0.25 and the views -x, -y, -z for options; here they are values."""
    out = []
    for a in argv:
        if re.fullmatch(r"-[\d.][\d.eE+-]*(,[\d.eE+-]+)+", a):
            a = " " + a
        if out and out[-1] == "--view" and a in ("-x", "-y", "-z"):
            a = out.pop() + "=" + a
        out.append(a)
    return out


def _log(quiet, short):
    """Progress goes to standard error if the answer is JSON. short: at most one line per 10 s about the time steps."""
    if quiet:
        return lambda *a: None
    if not short:
        return partial(print, flush=True)
    last = [0.0]

    def log(*a):
        text = " ".join(map(str, a))
        if re.match(r"\s+\d+  ", text):
            if time.monotonic() - last[0] < 10:
                return
            last[0] = time.monotonic()
        elif re.match(r"  \w+: ", text):
            return                                          # the numbers and remarks come as JSON
        print(text, file=sys.stderr, flush=True)
    return log


class _Parser(argparse.ArgumentParser):
    def error(self, message):
        raise ValueError(f"{self.prog}: {message}. See {self.prog} --help")


def _parser():
    ap = _Parser(prog="moldsolve", description="Injection moulding in three dimensions: filling, packing, mould temperature, warpage and residual stress.",
                                 epilog="New here, or an AI agent: start with `moldsolve guide`. `moldsolve case.yaml` is short for `moldsolve run case.yaml`.")
    sub = ap.add_subparsers(dest="command", required=True, metavar="COMMAND")

    def add(name, text, *args):
        p = sub.add_parser(name, help=text, description=text[0].upper() + text[1:] + ".")
        for names, k in args:
            p.add_argument(*names, **k)
        p.add_argument("--json", action="store_true", help="answer with one JSON object")
        return p

    arg = lambda *names, **k: (names, k)
    unit = arg("--unit", type=float, default=1.0, metavar="MM", help="length of one unit of an STL file in mm; 25.4 for inches. STEP files know theirs")
    sets = arg("--set", action="append", metavar="ENTRY=VALUE", help="another value than in the file, e.g. melt_C=230 or switch_over.filled=0.98 or fill_time_s=null; can be repeated")
    cell = arg("--cell", type=float, metavar="MM", help="cell size instead of the one in the file")
    name = arg("--name", help="of the result files; by default the name of the case, followed by what --set and --cell change")
    add("guide", "how to work with this program, in one page; for people and for AI agents")
    add("inspect", "size, walls, outer faces, symmetry and useful cell sizes of a part, from an STL or STEP file", arg("stl", nargs="+"), unit)
    add("new", "draft of a case file for an STL or STEP file, with null where you have to decide", arg("stl", nargs="+"), arg("-o", "--output", metavar="FILE", help="by default <name of the STL>.yaml in this directory"), unit, sets, arg("--force", action="store_true", help="overwrite an existing file"))
    add("check", "is a case ready? Lists everything that is wrong, or says what will be calculated and how long it takes", arg("case"), sets, cell, name)
    add("run", "calculate a case", arg("case"), sets, cell, name, arg("--output", metavar="DIR", help="for the results, instead of the one in the file"), arg("--device", help="cpu or cuda:0; by default the GPU if there is one"),
        arg("--threads", type=int, help="on a CPU, by default one per core; share the cores among runs at the same time"), arg("--no-warp", action="store_true", help="stop before the elastic step and save what it needs"),
        arg("--warp-only", action="store_true", help="only the elastic step, after a run with --no-warp"), arg("--quiet", action="store_true", help="nothing on the screen but errors and, with --json, the answer"))
    add("study", "run a case with several values of some entries, and say which entry changes what; runs that are there already are not repeated", arg("case"),
        arg("--vary", action="append", required=True, metavar="ENTRY=[...]", help="values to try, e.g. melt_C=[220,230,240] or pack_MPa=[[[0,40],[8,40]],[[0,60],[8,60]]]; can be repeated"), arg("--full", action="store_true", help="every combination, instead of one entry at a time"),
        sets, cell, arg("--best", metavar="RESULT", help="name the run in which this result is lowest, e.g. warpage_max_um; =-RESULT for the highest"), arg("--require", action="append", metavar="RESULT<=VALUE", help="only runs that meet this can be best, e.g. 'injection_pressure_max_MPa<=80'; can be repeated"),
        arg("--jobs", type=int, help="runs at the same time; by default one per 4 cores, or one on a GPU"), arg("--threads", type=int, help="per run"), arg("--device", help="cpu or cuda:0"), arg("--output", metavar="DIR", help="for the results"), arg("--quiet", action="store_true", help="nothing on the screen but errors and, with --json, the answer"))
    add("optimise", "search the settings for which a result is lowest or highest, with few runs; runs that are there already are used", arg("case"),
        arg("--between", action="append", required=True, metavar="ENTRY=[LOW,HIGH]", help="range of an entry, e.g. melt_C=[210,240] or pack_pressure_MPa=[20,80]; can be repeated"),
        arg("--goal", required=True, metavar="RESULT", help="to be lowest, e.g. warpage_max_um; --goal=-RESULT: highest"), arg("--require", action="append", metavar="RESULT<=VALUE", help="what a run must meet, e.g. 'missing_depth_max_um<=20'; can be repeated"),
        arg("--runs", type=int, help="at most; by default 10, and 6 more for each entry"), sets, cell, arg("--jobs", type=int, help="runs at the same time; by default one per 4 cores, or one on a GPU"), arg("--threads", type=int, help="per run"),
        arg("--device", help="cpu or cuda:0"), arg("--output", metavar="DIR", help="for the results"), arg("--quiet", action="store_true", help="nothing on the screen but errors and, with --json, the answer"))
    add("query", "ask a finished run: which fields there are, a field's range, values at places, along a line, highest values, regions, histories", arg("result", help="the .json file of a run"), arg("field", nargs="?"),
        arg("--at", action="append", type=_point, metavar="X,Y,Z", help="value at a place in mm; can be repeated"), arg("--line", nargs=2, type=_point, metavar=("X,Y,Z", "X,Y,Z"), help="values from one place to another"),
        arg("--points", type=int, help="of --line (21) or --history (40)"), arg("--top", type=int, metavar="N", help="the N highest values, at places apart from each other"), arg("--bottom", type=int, metavar="N", help="the N lowest"),
        arg("--above", type=float, metavar="VALUE", help="connected regions above a value"), arg("--below", type=float, metavar="VALUE", help="connected regions below a value"),
        arg("--box", nargs=2, type=_point, metavar=("X,Y,Z", "X,Y,Z"), help="only in this box; for the range, --top and --bottom"), arg("--history", nargs="?", const="", metavar="NAME", help="a quantity over time; without a name, which there are"))
    add("picture", "draw a field of a finished run as a PNG file: the part from above and below, its warped shape, or a section", arg("result", help="the .json file of a run"), arg("field"),
        arg("-o", "--output", metavar="FILE", help="by default <name of the run>_<field>.png next to the results"), arg("--view", action="append", metavar="VIEW", help="above, below, x, -x, y, -y, z, -z, or a direction to the viewer as x,y,z; can be repeated. By default above and below"),
        arg("--section", type=_cut, metavar="AXIS=MM", help="instead, a cut through the part, e.g. y=0 or z=1.5"), arg("--exaggerate", type=float, metavar="FACTOR", help="how many times larger warpage and displacement are drawn; by default so that they can be seen"),
        arg("--limits", nargs=2, type=float, metavar=("LOW", "HIGH"), help="of the colours, to compare pictures of two runs"))
    add("compare", "what differs between runs: input and results", arg("results", nargs="+", help="the .json files of two or more runs"))
    add("materials", "the material files that come with the program, and whether they are complete", arg("material", nargs="?", help="one of them, or your own file"))
    add("schema", "all entries of a case file as JSON Schema; --results: what the numbers and fields of a run mean", arg("--results", action="store_true"))
    add("mcp", "serve these commands as tools over the Model Context Protocol (standard input and output)")
    return ap


def answer(a, log) -> dict | str:
    """What a command says."""
    if a.command == "guide":
        return (Path(__file__).with_name("guide.md")).read_text()
    if a.command == "inspect":
        from .survey import inspect
        return inspect(a.stl[0] if len(a.stl) == 1 else a.stl, a.unit)
    if a.command == "new":
        from .survey import draft
        target = Path(a.output or Path(a.stl[0]).stem + ".yaml")
        if target.exists() and not a.force:
            raise FileExistsError(f"{target} exists; use --force to overwrite it, or -o for another name")
        text, seen = draft(a.stl[0] if len(a.stl) == 1 else a.stl, a.unit, _settings(a.set), target.parent)
        target.write_text(text)
        import yaml
        return {"written": str(target), "to_fill_in": [k for k, v in yaml.safe_load(text).items() if v is None], "next": f"fill these in, then: moldsolve check {target}", "file": text, "part": seen}
    if a.command == "check":
        from .survey import check
        return check(a.case, _change(a))
    if a.command == "run":
        from .case import finish, run
        k = dict(output=a.output, device=a.device, threads=a.threads, change=_change(a), log=log)
        out = finish(a.case, **k) if a.warp_only else run(a.case, warp=not a.no_warp, **k)
        from .query import _round
        return _round({n: x for n, x in out.items() if n not in ("history", "case")})
    if a.command == "study":
        from .study import study
        change = _settings(a.set) | ({} if a.cell is None else {"cell_mm": a.cell})
        return study(a.case, {k: v if isinstance(v, list) else [v] for k, v in _settings(a.vary).items()}, full=a.full, change=change, best=a.best, require=a.require or (), jobs=a.jobs, threads=a.threads, device=a.device, output=a.output,
                     log=(lambda *x: None) if a.quiet else lambda *x: print(*x, file=sys.stderr, flush=True))
    if a.command == "optimise":
        from .optimise import optimise
        return optimise(a.case, _settings(a.between), a.goal, require=a.require or (), runs=a.runs, change=_settings(a.set) | ({} if a.cell is None else {"cell_mm": a.cell}), jobs=a.jobs, threads=a.threads, device=a.device, output=a.output,
                        log=(lambda *x: None) if a.quiet else lambda *x: print(*x, file=sys.stderr, flush=True))
    if a.command == "query":
        from .query import Result
        r = Result(a.result)
        if a.history is not None:
            return r.history(a.history or a.field, a.points or 40)
        if not a.field:
            return {"result": a.result, "fields": r.fields(), "more": "name a field for its range and where its extremes lie; --history for what there is over time"}
        if a.at:
            return r._about(a.field) | {"places": r.at(a.field, a.at)}
        if a.line:
            return r.line(a.field, *a.line, a.points or 21)
        if a.top or a.bottom:
            return r.extremes(a.field, a.top or a.bottom, lowest=not a.top, box=a.box)
        if a.above is not None or a.below is not None:
            return r.regions(a.field, a.above, a.below)
        return r.statistics(a.field, a.box)
    if a.command == "picture":
        from .picture import picture
        target = a.output or Path(a.result).with_name(f"{Path(a.result).stem}_{a.field}{'_' + ''.join(f'{k}{v:g}' for k, v in a.section.items()) if a.section else ''}.png")
        view = [_point(v) if "," in v else v for v in a.view] if a.view else None
        return picture(a.result, a.field, target, view=view, section=a.section, exaggerate=a.exaggerate, limits=a.limits)
    if a.command == "compare":
        from .query import compare
        return compare(*a.results)
    if a.command == "materials":
        from .materials import DATA, overview
        if a.material:
            return overview(a.material)
        return {"materials": [overview(f.stem) for f in sorted(DATA.glob("*.yaml"))], "directory": str(DATA), "own_material": "copy a complete file from this directory and replace its values by those of a data sheet; docs/case_file.md says which are needed"}
    from .report import FIELDS, NODAL
    from .schema import INSIDE, RESULTS, json_schema
    if a.results:
        return {"results": {k: {"unit": u, "meaning": t} | ({"inside": INSIDE[k]} if k in INSIDE else {}) for k, (u, t) in RESULTS.items()}, "fields": {k: {"unit": u, "meaning": t} for k, (_, u, t) in {**FIELDS, **NODAL}.items()}}
    return json_schema()


def _text(x) -> str:
    """For reading: lists of numbers on one line."""
    import yaml

    class Lines(yaml.SafeDumper):
        def represent_mapping(self, tag, mapping, flow_style=None):
            return super().represent_mapping(tag, mapping, flow_style=False)
    return x if isinstance(x, str) else yaml.dump(x, Dumper=Lines, sort_keys=False, default_flow_style=None, width=180, allow_unicode=True).rstrip()


@contextmanager
def _only_json(on):
    """While it works, whatever prints to standard output, Python or compiled code, goes to standard error."""
    if not on:
        yield
        return
    sys.stdout.flush()
    keep = os.dup(1)
    os.dup2(2, 1)
    try:
        yield
    finally:
        sys.stdout.flush()
        os.dup2(keep, 1)
        os.close(keep)


def _problems(e) -> list[dict]:
    if hasattr(e, "problems"):
        return e.problems
    return [{"at": "", "problem": f"there is no file {e.filename}" if isinstance(e, FileNotFoundError) and e.filename else str(e.args[0]) if len(e.args) == 1 else str(e)}]


def main(argv=None) -> int:
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")         # the GPU may be shared, and most of the work is not done by JAX
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] not in COMMANDS and argv[0] not in ("-h", "--help"):
        if re.fullmatch(r"[a-z]+", argv[0]) and not Path(argv[0]).exists():
            argv.insert(0, "--")                                    # the parser says which commands there are
        else:
            argv.insert(0, "run")
    try:
        a = _parser().parse_args(_signs(argv))
    except ValueError as e:
        print(json.dumps({"ok": False, "error": "input", "problems": [{"at": "", "problem": str(e)}]}, ensure_ascii=False)) if "--json" in argv else print(f"error: {e}", file=sys.stderr)
        return 2
    if a.command == "mcp":
        from .server import serve
        serve()
        return 0
    log = _log(getattr(a, "quiet", False), a.json)
    try:
        with _only_json(a.json):
            said = answer(a, log)
    except INPUT as e:
        found = _problems(e)
        if a.json:
            print(json.dumps({"ok": False, "error": "input", "problems": found}, ensure_ascii=False))
        for p in [] if a.json else found:
            print(f"error: {p['at']}: {p['problem']}" if p["at"] else f"error: {p['problem']}", file=sys.stderr)
        return 2
    except RuntimeError as e:
        if a.json:
            print(json.dumps({"ok": False, "error": "calculation", "problems": [{"at": "", "problem": str(e)}]}))
        else:
            print(f"error: the calculation failed: {e}", file=sys.stderr)
        return 3
    if a.json:
        print(json.dumps({"ok": True, **(said if isinstance(said, dict) else {"text": said})}, ensure_ascii=False))
    elif a.command == "new":
        print(f"{said['written']} written. To fill in: {', '.join(said['to_fill_in']) or 'nothing'}. Then: moldsolve check {said['written']}")
    elif a.command != "run":
        print(_text(said))
    return 0

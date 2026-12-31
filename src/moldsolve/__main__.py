import argparse

from .case import finish, run

ap = argparse.ArgumentParser(prog="python -m moldsolve", description="Injection-moulding run from a YAML file: mould temperature, filling, packing, warpage.")
ap.add_argument("case", help="YAML file, see examples/")
ap.add_argument("--cell", type=float, help="mm, cell size instead of the one in the file")
ap.add_argument("--output", help="directory for the results instead of the one in the file")
ap.add_argument("--no-warp", action="store_true", help="stop before the elastic step (it needs jax-fem) and save what it needs")
ap.add_argument("--warp-only", action="store_true", help="only the elastic step, after a run with --no-warp")
a = ap.parse_args()
if a.warp_only:
    finish(a.case, output=a.output)
else:
    run(a.case, cell=a.cell, warp=not a.no_warp, output=a.output)

import argparse
import os

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")         # the GPU may be shared, and most of the work is not done by JAX

from .case import finish, run  # noqa: E402

ap = argparse.ArgumentParser(prog="python -m moldsolve", description="Injection-moulding run from a YAML file: mould temperature, filling, packing, warpage.")
ap.add_argument("case", help="YAML file, see examples/")
ap.add_argument("--cell", type=float, help="mm, cell size instead of the one in the file")
ap.add_argument("--output", help="directory for the results instead of the one in the file")
ap.add_argument("--device", help="cpu or cuda:0; by default the GPU if there is one")
ap.add_argument("--threads", type=int, help="CPU threads, by default one per core")
ap.add_argument("--no-warp", action="store_true", help="stop before the elastic step and save what it needs")
ap.add_argument("--warp-only", action="store_true", help="only the elastic step, after a run with --no-warp")
a = ap.parse_args()
if a.warp_only:
    finish(a.case, output=a.output, device=a.device, threads=a.threads)
else:
    run(a.case, cell=a.cell, warp=not a.no_warp, output=a.output, device=a.device, threads=a.threads)

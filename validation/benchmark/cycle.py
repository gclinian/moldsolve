"""The tray example from the start of filling to ejection on several grids: results and times.

    python examples/tray/make_stl.py
    python validation/benchmark/cycle.py --cell 1.0 0.5 --out validation/benchmark/cycle_cpu.json [--device cuda:0] [--warp]
"""
import argparse
import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from _common import provenance, write_json  # noqa: E402
from moldsolve import case  # noqa: E402

KEEP = ("device", "cells", "status", "pressure_at_95pct_filled_MPa", "clamp_force_max_kN", "gate_frozen_s", "part_mass_g", "mean_linear_shrinkage_percent", "warpage_max_um", "warpage_rms_um",
        "residual_stress_mises_max_MPa", "mould", "wall_time_s")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", default=str(HERE.parents[1] / "examples/tray/case.yaml"), help="examples/tray/cooled.yaml: with the temperature of the mould")
    ap.add_argument("--cell", type=float, nargs="+", default=[1.0])
    ap.add_argument("--device")
    ap.add_argument("--threads", type=int)
    ap.add_argument("--warp", action="store_true", help="with the elastic step")
    ap.add_argument("--keep", help="directory for the state at ejection, for the elastic step elsewhere")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = {"provenance": provenance(seed=None, source="synthetic"), "load_average": os.getloadavg(), "cases": []}
    for cell in a.cell:
        with tempfile.TemporaryDirectory() as tmp:
            r = case.run(a.case, cell=cell, warp=a.warp, output=Path(a.keep) / f"{cell}" if a.keep else tmp, device=a.device, threads=a.threads)
        h = r["history"]
        row = {"cell_mm": cell} | {k: r[k] for k in KEEP if k in r} | {"steps": [len(h["fill"]["t"]), len(h["pack"]["t"])], "remarks": r["remarks"]}
        out["cases"].append(row)
        print("RESULT", row, flush=True)
        write_json(Path(a.out), out)


if __name__ == "__main__":
    main()

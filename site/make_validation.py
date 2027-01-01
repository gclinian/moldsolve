"""Writes data/validation.json for the plots of the web page: cavity pressure in a polystyrene plate, measured (Zoetelief et al. 1996) and calculated (validation/ps_plate).

    python site/make_validation.py"""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUN, MEASURED = ROOT / "validation/ps_plate/results_dx5_nz24_dt0.1_beta43.45_mould2.json", ROOT / "data/literature/zoetelief1996_ps_pressure.csv"

run = json.loads(RUN.read_text())
rows = list(csv.reader(line for line in MEASURED.read_text().splitlines() if line and not line.startswith("#")))
print(rows[0])
out = {"run": RUN.name, "source": "10.1002/pen.10585"}
for name in ("P3", "P4"):
    t, p = run["time_s"], run["pressure_MPa"][name]
    keep = [i for i in range(len(t)) if t[i] >= 1.3 and (i % max(1, len(t) // 160) == 0 or t[i] < 2.5) and p[i] is not None]
    m = [(float(r[1]), float(r[2])) for r in rows[1:] if r[0] == name]
    out[name] = {"t": [round(t[i], 3) for i in keep], "p": [round(p[i], 2) for i in keep], "mt": [a for a, _ in m], "mp": [b for _, b in m]}
(Path(__file__).parent / "data/validation.json").write_text(json.dumps(out, separators=(",", ":")))

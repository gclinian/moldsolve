"""Writes tray.stl: an open box, 60 x 40 x 12 mm with 2 mm walls, two ribs and a film gate. Overlapping boxes; no CAD program needed."""
from pathlib import Path

import numpy as np

from moldsolve.shape import box, write_stl

mm = 1e-3
parts = [((0, -20, 0), (60, 20, 2)), ((0, -20, 0), (2, 20, 12)), ((58, -20, 0), (60, 20, 12)), ((0, -20, 0), (60, -18, 12)), ((0, 18, 0), (60, 20, 12)),
         ((20, -19, 1), (21.5, 19, 8)), ((38.5, -19, 1), (40, 19, 8)), ((-6, -8, 0), (1, 8, 2))]
write_stl(Path(__file__).with_name("tray.stl"), np.concatenate([box(np.array(a) * mm, np.array(b) * mm) for a, b in parts]))

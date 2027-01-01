"""The grid of a part: cell size and planes of symmetry."""
from __future__ import annotations

from typing import NamedTuple

import numpy as np


class Spacing(NamedTuple):
    """Cell size, and which outer faces of the box (x-, x+, y-, y+, z-, z+) are symmetry planes instead of walls."""

    dx: float
    dy: float
    dz: float
    sym: tuple = (False,) * 6

    @property
    def vol(self):
        return self.dx * self.dy * self.dz


def unfold(a, g: Spacing):
    """Mirror a cell array across the symmetry planes of g, so that it covers the whole part. Returns (array, spacing without symmetry)."""
    a = np.asarray(a)
    for ax in range(3):
        if g.sym[2 * ax] and g.sym[2 * ax + 1]:
            raise ValueError("symmetry on both sides of one axis means an endless part")
        if g.sym[2 * ax]:
            a = np.concatenate([np.flip(a, ax), a], ax)
        elif g.sym[2 * ax + 1]:
            a = np.concatenate([a, np.flip(a, ax)], ax)
    return a, Spacing(*g[:3])

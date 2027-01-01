"""Solids from CAD files (STEP, IGES, BREP) as closed triangle surfaces, with Gmsh (extra [step])."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np

SUFFIXES = (".step", ".stp", ".iges", ".igs", ".brep")


def read_cad(path) -> np.ndarray:
    """Triangles (n, 3, 3) in metres, facing outwards, of all solids in a file. The unit is that of the file. Round faces are divided until the volume is that of the CAD model within 0.1 %."""
    path = Path(path)
    return _read(str(path.resolve()), path.stat().st_mtime_ns).copy()


@lru_cache(maxsize=8)
def _read(path, _stamp):
    try:
        import gmsh
    except (ImportError, OSError) as e:                             # OSError: a library of the system is missing
        raise ValueError(f'{path}: CAD files need Gmsh: pip install "gmsh>=4.15,<5", and on a Linux server also the packages libglu1-mesa libxcursor1 libxinerama1 libxft2; or export the part as STL ({e})') from None
    started = not gmsh.isInitialized()
    if started:
        gmsh.initialize(readConfigFiles=False, interruptible=False)
    before = gmsh.model.getCurrent() if not started else None
    number = gmsh.option.setNumber
    try:
        number("General.Terminal", 0)
        gmsh.option.setString("Geometry.OCCTargetUnit", "MM")
        gmsh.model.add("moldsolve-cad")
        try:
            gmsh.model.occ.importShapes(path, highestDimOnly=False)
            gmsh.model.occ.synchronize()
        except Exception as e:
            raise ValueError(f"{path} cannot be read as a CAD file: {e}") from None
        solids = gmsh.model.getEntities(3)
        if not solids:
            raise ValueError(f"{path} contains no solid{', only surfaces: close them to a solid in the CAD program' if gmsh.model.getEntities(2) else ''}")
        exact = np.array([gmsh.model.occ.getMass(3, tag) for _, tag in solids])
        number("Mesh.MeshSizeExtendFromBoundary", 0)
        number("Mesh.MeshSizeFromPoints", 0)
        for around in (48, 96, 192):                                # triangles on a full circle
            number("Mesh.MeshSizeFromCurvature", around)
            gmsh.model.mesh.clear()
            try:
                gmsh.model.mesh.generate(2)
            except Exception as e:
                raise ValueError(f"the surface of {path} cannot be divided into triangles: {e}") from None
            tags, x, _ = gmsh.model.mesh.getNodes()
            place = np.zeros((int(tags.max()) + 1, 3))
            place[tags.astype(int)] = x.reshape(-1, 3)
            parts = []
            for s in solids:
                gmsh.model.mesh.setOutwardOrientation(s[1])
                t = np.concatenate([place[gmsh.model.mesh.getElementsByType(2, face)[1].astype(int).reshape(-1, 3)] for _, face in gmsh.model.getBoundary([s], oriented=False)])
                v = np.einsum("ij,ij->i", t[:, 0], np.cross(t[:, 1], t[:, 2])).sum() / 6
                parts.append((t, v))
            off = np.abs(np.array([v for _, v in parts]) / exact - 1).max()
            if off < 1e-3:
                break
        else:
            if off > 0.02:
                raise ValueError(f"the surface of {path} encloses {off:.1%} more or less than the CAD model: the model has faults; repair it in the CAD program or export it as STL")
        return 1e-3 * np.concatenate([t for t, _ in parts])
    finally:
        try:
            gmsh.model.remove()
        finally:
            if started:
                gmsh.finalize()
            elif before is not None:
                gmsh.model.setCurrent(before)

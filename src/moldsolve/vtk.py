"""Results as VTK unstructured (.vtu) and rectilinear (.vtr) grids, for ParaView."""
from __future__ import annotations

import base64
from pathlib import Path

import numpy as np


def _array(name, a):
    a = np.asarray(a)
    a = a.astype("<i8") if a.dtype.kind in "iub" else a.astype("<f4")
    if a.ndim == 3:                                     # tensors as 9 components
        a = a.reshape(len(a), -1)
    raw = np.ascontiguousarray(a).tobytes()
    text = base64.b64encode(len(raw).to_bytes(8, "little") + raw).decode()
    kind, n = {"i": "Int64", "f": "Float32"}[a.dtype.kind], a.shape[1] if a.ndim > 1 else 1
    return f'<DataArray type="{kind}" Name="{name}" NumberOfComponents="{n}" format="binary">{text}</DataArray>\n'


def write_vtu(path, nodes, cells, *, cell_data=None, point_data=None) -> None:
    """Hexahedra with 8 nodes, or lines with 2. Fields are stored in single precision; nan marks cells without a value."""
    if len(nodes) and not np.isfinite(nodes).all():
        raise ValueError("node positions must be finite")
    n, corners = len(cells), np.shape(cells)[1]
    parts = ['<?xml version="1.0"?>\n<VTKFile type="UnstructuredGrid" version="1.0" byte_order="LittleEndian" header_type="UInt64">\n',
             f'<UnstructuredGrid><Piece NumberOfPoints="{len(nodes)}" NumberOfCells="{n}">\n']
    for tag, data in (("PointData", point_data or {}), ("CellData", cell_data or {})):
        parts += [f"<{tag}>\n", *(_array(k, v) for k, v in data.items()), f"</{tag}>\n"]
    parts += ["<Points>\n", _array("Points", nodes), "</Points>\n<Cells>\n", _array("connectivity", np.asarray(cells).ravel()), _array("offsets", corners * np.arange(1, n + 1)),
              _array("types", np.full(n, {8: 12, 2: 3}[corners])), "</Cells>\n</Piece></UnstructuredGrid></VTKFile>\n"]
    Path(path).write_text("".join(parts))


def write_vtr(path, edges, cell_data) -> None:
    """Rectilinear grid with cell edges along x, y, z; fields as arrays (nx, ny, nz)."""
    n = [len(e) - 1 for e in edges]
    extent = " ".join(f"0 {i}" for i in n)
    if any(np.shape(a) != tuple(n) for a in cell_data.values()):
        raise ValueError(f"the fields must have {n} cells")
    parts = ['<?xml version="1.0"?>\n<VTKFile type="RectilinearGrid" version="1.0" byte_order="LittleEndian" header_type="UInt64">\n',
             f'<RectilinearGrid WholeExtent="{extent}"><Piece Extent="{extent}">\n<CellData>\n', *(_array(k, np.asarray(a).ravel(order="F")) for k, a in cell_data.items()), "</CellData>\n<Coordinates>\n",
             *(_array(a, e) for a, e in zip("xyz", edges)), "</Coordinates>\n</Piece></RectilinearGrid></VTKFile>\n"]
    Path(path).write_text("".join(parts))

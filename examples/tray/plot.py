"""Figure of a tray run with cooling: python examples/tray/plot.py RESULTS_DIR OUT.png   (needs matplotlib and vtk)"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import vtk
from matplotlib.colors import LinearSegmentedColormap, Normalize
from vtk.util.numpy_support import numpy_to_vtk, vtk_to_numpy

BLUES = LinearSegmentedColormap.from_list("blues", ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"])
INK, QUIET = "#191919", "#666666"
SCALE = 20                  # the deformation is drawn this much larger


def load(path, reader):
    r = reader()
    r.SetFileName(str(path))
    r.Update()
    return r.GetOutput()


def both_halves(grid):
    """The modelled half (y > 0) and its mirror image."""
    f = vtk.vtkReflectionFilter()
    f.SetInputData(grid)
    f.SetPlaneToYMin()
    f.CopyInputOn()
    f.Update()
    return f.GetOutput()


def picture(grid, cell_values, norm, up=1.0):
    """The outer surface, coloured by one number per cell."""
    a = numpy_to_vtk(np.asarray(cell_values, float), deep=True)
    a.SetName("shown")
    grid.GetCellData().AddArray(a)
    grid.GetCellData().SetActiveScalars("shown")
    s = vtk.vtkDataSetSurfaceFilter()
    s.SetInputData(both_halves(grid))
    table = vtk.vtkLookupTable()
    table.SetNumberOfTableValues(256)
    for i in range(256):
        table.SetTableValue(i, *BLUES(i / 255))
    m = vtk.vtkPolyDataMapper()
    m.SetInputConnection(s.GetOutputPort())
    m.SetScalarModeToUseCellData()
    m.SetLookupTable(table)
    m.SetScalarRange(norm.vmin, norm.vmax)
    actor = vtk.vtkActor()
    actor.SetMapper(m)
    actor.GetProperty().SetAmbient(0.7)
    actor.GetProperty().SetDiffuse(0.35)
    ren, win = vtk.vtkRenderer(), vtk.vtkRenderWindow()
    ren.SetBackground(1, 1, 1)
    ren.AddActor(actor)
    win.SetOffScreenRendering(1)
    win.SetMultiSamples(8)
    win.SetSize(1100, 760)
    win.AddRenderer(ren)
    cam = ren.GetActiveCamera()
    cam.SetPosition(-0.75, -1.0, 1.05)
    cam.SetFocalPoint(0, 0, 0)
    cam.SetViewUp(0, 0, up)
    cam.ParallelProjectionOn()
    ren.ResetCamera()
    cam.Zoom(1.45)
    win.Render()
    w = vtk.vtkWindowToImageFilter()
    w.SetInput(win)
    w.ReadFrontBufferOff()
    w.Update()
    im = w.GetOutput()
    return vtk_to_numpy(im.GetPointData().GetScalars()).reshape(im.GetDimensions()[1], im.GetDimensions()[0], -1)[::-1]


def bar(fig, ax, norm, label):
    c = fig.colorbar(plt.cm.ScalarMappable(norm, BLUES), ax=ax, orientation="horizontal", fraction=0.05, pad=0.04, shrink=0.75)
    c.set_label(label, color=QUIET, fontsize=9)
    c.ax.tick_params(colors=QUIET, labelsize=8)
    c.outline.set_visible(False)


def main(results, out):
    base = next(Path(results).glob("*_tool.vtr")).as_posix()[: -len("_tool.vtr")]
    cells = lambda g, n: vtk_to_numpy(g.GetCellData().GetArray(n))
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.3), facecolor="white", gridspec_kw={"width_ratios": [1, 1.05, 1]}, layout="constrained")

    g = load(base + "_mould.vtu", vtk.vtkXMLUnstructuredGridReader)
    t = cells(g, "fill_time_s")
    norm = Normalize(0, np.nanmax(t))
    axes[0].imshow(picture(g, np.nan_to_num(t, nan=norm.vmax), norm))
    axes[0].set_title("Filling: when the melt arrives", loc="left", color=INK, fontsize=10.5)
    bar(fig, axes[0], norm, "s after the start of injection")

    g = load(base + "_tool.vtr", vtk.vtkXMLRectilinearGridReader)
    x, z = (vtk_to_numpy(a) for a in (g.GetXCoordinates(), g.GetZCoordinates()))
    shape = [n - 1 for n in g.GetDimensions()]
    T, kind = (cells(g, n).reshape(shape, order="F")[:, 0] for n in ("mean_C", "kind"))
    T = np.ma.masked_where(kind == 1, T)
    norm = Normalize(np.floor(T.min()), np.ceil(T.max()))
    axes[1].pcolormesh(x, z, T.T, cmap=BLUES, norm=norm)
    axes[1].contour(0.5 * (x[1:] + x[:-1]), 0.5 * (z[1:] + z[:-1]), (kind > 1).T, [0.5], colors="white", linewidths=1.2)
    axes[1].set_aspect("equal")
    axes[1].set_title("Mould at y = 0: mean over a cycle", loc="left", color=INK, fontsize=10.5)
    axes[1].set_xlabel("x (mm); white: tray, circles: cooling channels", color=QUIET, fontsize=9)
    axes[1].set_ylabel("z (mm)", color=QUIET, fontsize=9)
    axes[1].tick_params(colors=QUIET, labelsize=8)
    bar(fig, axes[1], norm, "°C")

    g = load(base + "_part.vtu", vtk.vtkXMLUnstructuredGridReader)
    left = vtk_to_numpy(g.GetPointData().GetArray("warpage_mm"))
    size = 1e3 * np.linalg.norm(left, axis=1)
    corners = vtk_to_numpy(g.GetCells().GetConnectivityArray()).reshape(-1, 8)
    p = vtk_to_numpy(g.GetPoints().GetData()) + SCALE * left
    pts = vtk.vtkPoints()
    pts.SetData(numpy_to_vtk(p.astype(float), deep=True))
    g.SetPoints(pts)
    norm = Normalize(0, size.max())
    axes[2].imshow(picture(g, size[corners].mean(1), norm))
    axes[2].set_title(f"Warpage after ejection, drawn {SCALE} times larger", loc="left", color=INK, fontsize=10.5)
    bar(fig, axes[2], norm, "µm, after the best rigid motion and scaling")
    for a in (axes[0], axes[2]):
        a.axis("off")
    for s in axes[1].spines.values():
        s.set_visible(False)
    fig.savefig(out, dpi=150)


if __name__ == "__main__":
    main(*sys.argv[1:3])

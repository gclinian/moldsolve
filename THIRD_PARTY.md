# Third-party code

No external source code is copied into this repository. It uses these packages, which are installed separately:

| Package | Licence | Used for |
|---|---|---|
| NVIDIA Warp (`warp-lang`) | Apache-2.0 | kernels of all solvers, on CPU and GPU |
| Numba, llvmlite | BSD-2-Clause (llvmlite contains LLVM, Apache-2.0 with LLVM exception) | starts the kernels on all CPU cores |
| NumPy, SciPy | BSD-3-Clause | preparation and evaluation |
| PyYAML | MIT | case and material files |
| Matplotlib | Matplotlib licence (based on that of Python) | `moldsolve picture` |
| MCP Python SDK (`mcp`) | MIT | only for `moldsolve mcp` (`pip install -e ".[mcp]"`) |

The package of Warp contains NVIDIA CUDA libraries under NVIDIA's own licence, and other parts whose licences it lists in `warp_lang-*.dist-info/licenses`. They are not part of this program.

Only for the older solvers in `moldsolve.reference` (`pip install -e ".[reference]"`), against which the tests compare:

| Package | Licence | Used for |
|---|---|---|
| JAX | Apache-2.0 | arrays, compilation |
| JAX-FEM | GPL-3.0 | elements of the elastic step |
| PyAMG | MIT | multigrid of the elastic step |
| Gmsh | GPL-2.0-or-later | imported by JAX-FEM, and for STEP files (extra `[step]`). Version 5 is AGPL-3.0, so versions below 5 are required |
| meshio, pyfiglet, Basix (`fenics-basix`) | MIT | imported by JAX-FEM |

Values in `src/moldsolve/data/` and `data/` are quoted from publications, each with its source. `validation/hdpe_plate/measured.dat` comes from the case files of Krebelj et al., GPL-3.0, [10.5281/zenodo.4308529](https://doi.org/10.5281/zenodo.4308529).

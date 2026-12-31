# Third-party code

No external source code is copied into this repository. It uses these packages, which are installed separately:

| Package | Licence | Used for |
|---|---|---|
| JAX | Apache-2.0 | arrays, compilation, GPU |
| NumPy, SciPy | BSD-3-Clause | host-side numerics |
| PyYAML | MIT | case and material files |
| JAX-FEM | GPL-3.0 | elements of the elastic step (optional) |
| PyAMG | MIT | multigrid of the elastic step (optional) |
| Gmsh | GPL-2.0-or-later | imported by JAX-FEM (optional). Version 5 is AGPL-3.0, so versions below 5 are required |
| meshio, pyfiglet | MIT | imported by JAX-FEM (optional) |
| Basix (`fenics-basix`) | MIT | imported by JAX-FEM (optional) |

`jax[cuda12]` brings NVIDIA's proprietary CUDA libraries. They may not be redistributed with this program.

Values in `data/` are quoted from publications, each with its source.

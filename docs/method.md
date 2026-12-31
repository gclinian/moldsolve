# Method

One regular grid of box-shaped cells covers the part. A cell belongs to the part if its centre lies inside the STL surface. All steps use this grid, in double precision (single precision inside the preconditioner).

| Step | Model | Module |
|---|---|---|
| Mould | transient heat conduction in the steel over repeated cycles, straight cooling channels with a film coefficient from the flow rate (Gnielinski) | `mold3d.py` |
| Filling | three-dimensional creeping flow, volume-of-fluid front, energy equation with viscous heating; Cross viscosity | `fill3d.py`, `flow3d.py` |
| Packing and cooling | compressible creeping flow with the two-domain Tait equation; Maxwell modes carry the stress of the solidifying glass | `pack3d.py`, `viscoelastic.py` |
| Release | one linear-elastic step from the stress and the mass of every cell: shrinkage, warpage, residual stress | `elastic_backend.py` |

## Flow

    div( 2 eta D(u) ) - grad p + div s = 0 ,    d rho/dt + div(rho u) = 0

on a staggered grid, without inertia. The melt sticks to the wall; the front is free of stress. Each time step is solved by a flexible Krylov method. The preconditioner solves every line across the thickness exactly, then a pressure equation whose mobility comes from those lines (the Hele-Shaw approximation) by conjugate gradients with multigrid. The Krylov iteration corrects this to the three-dimensional solution. Everything is free of assembled matrices and runs unchanged on CPU and GPU.

The mass of each cell is the conserved quantity. A cell below zero pressure either holds tension (solid) or opens a void (melt).

## Solidification

There is no "no-flow temperature" and no made-up viscosity of the solid. The deviatoric stress has a memory: every Maxwell mode relaxes with `tau_i a(T, p)`. Hot, the modes vanish within a time step and the Cross viscosity rules; cold, nothing relaxes and the material is elastic. Give only the modes of the glass: a measured spectrum often continues into the melt, whose viscosity is already in the Cross law, and the program refuses a spectrum that would count it twice.

If a material file has no relaxation data, solid cells get a constant high viscosity, and the release step uses the volume at solidification instead of a stress history.

## Release

The part is freed from the mould and cooled to room temperature. Bricks with assumed shear strain and enhanced normal strain (no locking in bending), assembled with JAX-FEM and solved by conjugate gradients with smoothed-aggregation multigrid; flat cells are smoothed along whole lines.

## Checks built in

- Mass is conserved to rounding error in every step.
- Every step reports the residual of its linear solve; the summary gives the worst one and the number of steps that did not converge.
- The run starts with remarks where the grid is too coarse.
- The elastic step stops with an error if it does not converge or if the load is not in equilibrium.

## What is not modelled

Runners, hot runners, inserts, fibres, crystallisation, flow-induced orientation, venting and air traps, inertia and jetting. The mould is rigid apart from an optional opening in proportion to the pressure. Cooling channels are straight and parallel to an axis. Until ejection the part sticks to the mould wall in all directions, also after the pressure has dropped to zero, when a real part comes off the wall. Where the pressure is lost early, this makes the shrinkage about 7 % larger ([comparison](validation.md#3-shrinkage-of-a-polystyrene-plate)).

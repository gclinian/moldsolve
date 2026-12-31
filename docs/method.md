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

A cell counts as solid from the transition of the p-v-T data or from the temperature where stress lasts longer than 0.1 s, whichever comes first on cooling. The two come from different measurements and can be 10 K apart.

A mould wall can push but not pull. When the pressure is gone and the last melt is solid, the part gets thinner than the cavity: every solid cell contracts across the wall so that the wall need not pull at it (by more than one atmosphere), and fills its place again before pressure builds up. The direction across the wall comes from the shape of the part, also for walls inclined to the grid (within about 5 degrees). Where walls meet, their directions run into each other. A rod along an axis of the grid contracts towards its axis; a thick block, and a rod inclined to the grid, on all sides. This is a local rule for each cell, not a contact calculation between two bodies.

If a material file has no relaxation data, solid cells get a constant high viscosity, and the release step uses the volume at solidification instead of a stress history.

## Release

The part is freed from the mould and cooled to room temperature. Bricks with assumed shear strain and enhanced normal strain (no locking in bending), assembled with JAX-FEM and solved by conjugate gradients with smoothed-aggregation multigrid; flat cells are smoothed along whole lines.

## Checks built in

- Mass is conserved to rounding error in every step.
- Every step reports the residual of its linear solve; the summary gives the worst one and the number of steps that did not converge.
- The run starts with remarks where the grid is too coarse.
- The elastic step stops with an error if it does not converge or if the load is not in equilibrium.

## What is not modelled

Runners, hot runners, inserts, fibres, crystallisation, flow-induced orientation, venting and air traps, inertia and jetting. The mould is rigid apart from an optional opening in proportion to the pressure. Cooling channels are straight and parallel to an axis. In the plane of the wall the part sticks to the mould until ejection, also after it has come off the wall; a real part may slide, or shrink onto a core and hold on to it.

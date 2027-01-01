# Method

One regular grid of box-shaped cells covers the part. A cell belongs to the part if its centre lies inside the STL surface. Only cells of the part are numbered and stored. All steps use this grid.

| Step | Model | Module |
|---|---|---|
| Mould | transient heat conduction in the steel over repeated cycles; cooling channels, straight, bent or of any shape, with a film coefficient from the flow rate (Gnielinski) | `mould.py`, `core/mould.py` |
| Filling | three-dimensional creeping flow, volume-of-fluid front, energy equation with viscous heating; shear-thinning melt | `core/fill.py`, `core/stokes.py` |
| Crystallisation | Schneider's equations or Nakamura's rule, coupled with temperature, volume and viscosity | `crystal.py`, `core/crystal.py` |
| Packing and cooling | compressible creeping flow with the two-domain Tait equation; Maxwell modes carry the stress of the solidifying plastic | `core/pack.py`, `viscoelastic.py` |
| Release | one linear-elastic step from the stress and the mass of every cell: shrinkage, warpage, residual stress | `warpage.py`, `core/elastic.py` |

The solvers in `core/` are written with [NVIDIA Warp](https://github.com/NVIDIA/warp): the same kernels run on an NVIDIA GPU or on all cores of a CPU. `moldsolve.reference` holds older solvers in JAX for the same equations, with the elastic step in JAX-FEM. They share hardly any code with the core, and the tests hold the two against each other.

## Flow

    div( 2 eta D(u) ) - grad p + div s = 0 ,    d rho/dt + div(rho u) = 0

on a staggered grid, without inertia. The melt sticks to the wall; the front is free of stress.

**Across the wall.** With a shear-thinning melt and a cold skin, most of the shear happens in a small part of a cell. Taking the viscosity at the middle of the cell gives a flow rate that is 15 to 30 % off with 8 cells across the wall. Here the shear rate is averaged over the distance between two velocities, with a linear stress and the temperature profile of the cold layer in between. Four cells across the wall then give the flow rate within about 3 %.

**Solver.** Generalised conjugate residuals in double precision. The preconditioner, in single precision, is one multigrid cycle for the velocities and a multigrid solution of a pressure equation whose mobility is the velocity that a unit force would cause. Nothing is assembled. A time step of the filling takes about 4 iterations.

**Front.** What a step pushes beyond a full cell goes to neighbours that still have room, with its heat, so the injected volume is conserved to rounding error.

In packing, the mass of each cell is the conserved quantity. A cell below zero pressure either holds tension (solid) or opens a void (melt).

**Metal inserts** have a temperature of their own in every cell, calculated implicitly with the heat that the plastic gives off in the same step; to the mould they have a contact of their own. In the elastic step they stay in the part with their own stiffness, and plastic and metal hold together everywhere. From ejection to room temperature the metal contracts by `alpha` times its cooling; the cavity counts as the shape at ejection. Two bonded plates bend as the theory of bimetals says within 1 %, and the heat agrees with a fine one-dimensional calculation within 1 % (`tests/test_insert.py`). No comparison with a measured part. With cooling channels, the temperature of the mould is calculated as if the insert were steel of the mould.

**What is still melt at ejection** sets outside the mould without pressure. Its mass then fills only part of its cell; the rest counts as void, as it does for plastic that solidifies without pressure in the mould. A sink mark or void is given as a depth: the void along the line through the wall, and where walls meet, the share that is missing near by times the largest ball that fits in there.

**How long a place needs to cool** is estimated before the run from a part with an even source of heat and cold walls: the temperature in it gives the thickness of the plate whose middle is as far from the walls. With the first term of the series for that plate, the resistance at the wall, and mean properties, the times for the slowest place were 6 % below to 10 % above those of the run, for a small ABS housing and for the tray of the examples with four and six cells across its walls. For the gate the estimate is a lower limit, because melt that flows keeps it warm: there the runs gave 1.3 to 1.9 times as long. With only two cells across a wall it is the run that is off: no cell lies in the middle of the wall, and the gate of the tray froze after 7.4 s instead of 11.6 s.

## Heat

Implicit in all three directions. The cold layer at the wall is at first much thinner than a cell; a parabola that matches the mean temperatures of the first two cells and the heat flow through the contact takes its place. Heat never flows from the wall into plastic that is warmer on average in that cell, even if the parabola says so. Conductivity, heat capacity and the contact between plastic and mould may depend on temperature and pressure. Enthalpy is conserved exactly when the heat capacity varies.

The **mould** is calculated over repeated cycles until its temperature repeats itself. Each cycle is corrected with the steady state of its mean, and the cycles are combined by Anderson's method; 6 to 8 cycles are typical, where a real mould needs dozens to warm up. The heat given off to coolant and air then equals the heat taken from the part within about 0.1 %. The mould sees a part with constant properties and a given mass; the flow of the melt does not act back on it.

Near the cavity the steel has cells as small as the part. Further away, and away from the channels, they are put together to larger ones, which leaves a quarter of them. Where a large cell touches small ones, all of these pass the same heat per area, which follows from their mean temperature ([Losasso, Fedkiw & Osher 2006](https://doi.org/10.1016/j.compfluid.2005.01.006)); a temperature that changes linearly is then reproduced exactly. In the files with the temperature of the mould, large cells are filled in linearly between their middles. In the tray and the fan rotor the surface of the cavity differs by less than 0.2 K from that on the full grid, and by less than 0.1 K on average.

## Solidification

There is no "no-flow temperature" and no made-up viscosity of the solid, if the material file has data for it. Only for the sake of the equation solver, the viscosity has an upper limit in packing: 10⁸ Pa s, and 3·10⁸ Pa s on the edges of cells that touch melt. Between 10⁸ and 3·10⁹ Pa s the second limit changed the mass in the fan rotor by 10⁻⁷.

**With relaxation data** the deviatoric stress has a memory: every Maxwell mode relaxes with `tau_i a(T, p)`. Hot, the modes vanish within a time step and the viscosity rules; cold, nothing relaxes and the material is elastic. Give only the modes of the glass: a measured spectrum often continues into the melt, whose viscosity is already in the viscosity law, and the program refuses a spectrum that would count it twice. A cell counts as solid from the transition of the p-v-T data or from the temperature where stress lasts longer than 0.1 s, whichever comes first on cooling.

**With an elastic modulus only** the plastic is elastic from the moment it sets. Stress that would relax just below that temperature stays in, so the residual stress is an upper estimate; the run says so.

**With neither**, solid cells get a constant high viscosity and warpage is not calculated.

**Semi-crystalline plastics**: with kinetics, the share that has crystallised is calculated in every cell. It releases its heat, thickens the melt, makes it solid at a given share, and sets the volume between those of melt and crystals. Without kinetics, the terms b7 to b9 of the Tait equation stand for it, at the temperatures at which the p-v-T data were measured. Crystals form from nuclei that depend on temperature and pressure only; flow makes no additional ones, and the orientation of crystals is not modelled.

**Coming off the wall.** A mould wall can push but not pull. When the pressure is gone and the last melt is solid, the part gets thinner than the cavity: every solid cell contracts across the wall so that the wall need not pull at it (by more than one atmosphere), and fills its place again before pressure builds up. The direction across the wall comes from the shape of the part, also for walls inclined to the grid (within about 5 degrees). Where walls meet, their directions run into each other. A rod along an axis of the grid contracts towards its axis; a thick block, and a rod inclined to the grid, on all sides. This is a local rule for each cell, not a contact calculation between two bodies.

## Fibres

A material file with the block `fibres` adds three things.

**Orientation during filling.** In every cell the second-order orientation tensor moves with the melt and turns with the flow: the equation of Folgar and Tucker, slowed down as by Wang, O'Gara and Tucker (`slow`, their κ). The closure is that of an angular central Gaussian distribution, which is exact for fibres that do not touch. Fibres are taken to point everywhere where the melt enters. After filling their orientation no longer changes.

**Stiffness and contraction.** Fibres that all point one way: the average of Mori and Tanaka with Eshelby's tensor; the free contraction follows from the stiffness without another assumption (Levin). Then the average over the orientation of each cell (Advani and Tucker). How much a cell contracts in volume comes from its mass and the p-v-T data, as without fibres; how this divides into directions comes from the fibres. The tests compare with Eshelby's integral, with the exact solution of a fibre in a tube, with bounds, with 400,000 sampled fibres, and with the theory of laminates for a plate of two layers.

**Release.** One elastic step with the stiffness of every cell. The solid counts as elastic from the moment it sets; what the mould does to it until ejection then has no effect on its final shape.

Viscosity, p-v-T data and conductivity must be those of the plastic with its fibres. The fibres do not change the flow beyond that, heat is conducted equally in all directions, and fibres do not break or gather. **The orientation was compared with a measurement, shrinkage and warpage with fibres were not.**

## Release

The part is freed from the mould and cooled to room temperature in one linear-elastic step. Bricks with assumed shear strain and enhanced normal strain (no locking in bending), solved by conjugate gradients with geometric multigrid.

## Checks built in

- Mass is conserved to rounding error in every step.
- The summary counts the solves that did not reach their tolerance.
- The run starts with remarks where the grid is too coarse.
- The elastic step stops with an error if it does not converge or if the load is not in equilibrium.
- p-v-T data whose volume jumps by more than 2 % at the transition are refused: that is a misprint, or a semi-crystalline plastic without its b7 to b9.

## What is not modelled

The effect of fibres on the flow and on heat conduction, long fibres, two-component parts, runners as one-dimensional networks (a runner can be part of the STL), trapped air and venting (air traps are found, but the air has no pressure), flow-induced crystallisation and orientation, birefringence, inertia, gravity and jetting, slip at the wall, demoulding forces. The mould is rigid apart from an optional opening in proportion to the pressure. The coolant does not warm up along its channel, and bends do not change its film coefficient. In the plane of the wall the part sticks to the mould until ejection, also after it has come off the wall; a real part may slide, or shrink onto a core and hold on to it.

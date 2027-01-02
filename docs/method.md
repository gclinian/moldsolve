# Method

One regular grid of box-shaped cells covers the part. A cell belongs to the part if its centre lies inside the STL surface. Only cells of the part are numbered and stored. All steps use this grid.

| Step | Model | Module |
|---|---|---|
| Mould | transient heat conduction in the steel over repeated cycles; cooling channels, straight, bent or of any shape, with a film coefficient from the flow rate (Gnielinski) | `mould.py`, `core/mould.py` |
| Runners | optional network of channels in one dimension, with the temperature over their cross-section, tied to the gates | `runner.py`, `core/feed.py` |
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

## Runners

Sprue, runners and gates can be cells of the grid, or a network of channels between the nozzle and the cavity (`runners` in the case file). A channel is cut into pieces along its length, and each piece into 24 layers from its middle to its wall.

**Pressure drop.** The shear stress grows linearly from the middle to the wall. The viscosity law gives the shear rate that belongs to it in every layer, at the temperature and pressure there; integrals over the layers give velocity, flow and the heat of shearing. No formula is fitted. A round channel and a wide slot agree with the exact solutions of a Newtonian and of a power-law melt within 0.01 %. A rectangle is a slot corrected with the exact solution for a Newtonian melt; if it is higher than 0.4 times its width, a round channel with the same drop. A trapezoid counts as the rectangle of the same height and area.

**Network.** The channels form a tree without loops. All flows and pressures are solved together by Newton's method, one pass from the gates to the nozzle and back per iteration. Flows are totals over all equal channels of the mould, so one of several equal cavities can stand for all.

**Heat.** Conduction from layer to layer and into the steel is implicit; each layer moves on along its stream line, also where channels branch. Crystallisation and the warming of melt under pressure are as in the grid. A channel is frozen when its middle is solid.

**Coupling.** At a gate, runner and cavity exchange melt at a rate proportional to the difference of their pressures; the factor is the conductance of the runner up to its last branch, from the same Newton step. It enters the equations of the cavity in the cells of the gate like a compressibility. Both sides are repeated until their pressures differ by less than 1 % of that at the nozzle, which takes one to three flow solves per time step. The flow out of the nozzle is met exactly while it is given, and the mass of runner and cavity together changes by what the nozzle delivers, to rounding error.

**What it leaves out.** Extra pressure drop at bends, branches and sudden changes of the section; swirls there. Layers stay where they are in their channel: after a branch, both arms get the same mixture of hot and cold melt. In real moulds the hot layer from near the wall ends up on one side, and therefore *geometrically balanced moulds with 8 or more cavities fill unevenly*, as measured for example in [a mould with 8 tensile bars](https://doi.org/10.3390/polym16202874). **This program will show them as balanced.** The steel around the runners does not get warmer from their heat; with cooling channels it has the temperature that the part alone gives there. The same runner in the grid, as the check: [comparison](validation.md#a-runner-as-a-network-and-in-the-grid).

## Heat

Implicit in all three directions. The cold layer at the wall is at first much thinner than a cell; a parabola that matches the mean temperatures of the first two cells and the heat flow through the contact takes its place. Heat never flows from the wall into plastic that is warmer on average in that cell, even if the parabola says so. Conductivity, heat capacity and the contact between plastic and mould may depend on temperature and pressure. Enthalpy is conserved exactly when the heat capacity varies.

The **mould** is calculated over repeated cycles until its temperature repeats itself. Each cycle is corrected with the steady state of its mean, and the cycles are combined by Anderson's method; 6 to 8 cycles are typical, where a real mould needs dozens to warm up. The heat given off to coolant and air then equals the heat taken from the part within about 0.1 %. The mould sees a part with constant properties and a given mass; the flow of the melt does not act back on it.

Near the cavity the steel has cells as small as the part. Further away, and away from the channels, they are put together to larger ones, which leaves a quarter of them. Where a large cell touches small ones, all of these pass the same heat per area, which follows from their mean temperature ([Losasso, Fedkiw & Osher 2006](https://doi.org/10.1016/j.compfluid.2005.01.006)); a temperature that changes linearly is then reproduced exactly. In the files with the temperature of the mould, large cells are filled in linearly between their middles. In the tray and the fan rotor the surface of the cavity differs by less than 0.2 K from that on the full grid, and by less than 0.1 K on average.

## Solidification

There is no "no-flow temperature" and no made-up viscosity of the solid, if the material file has data for it. Only for the sake of the equation solver, the viscosity has an upper limit in packing: 10⁸ Pa s, and 3·10⁸ Pa s on the edges of cells that touch melt. Between 10⁸ and 3·10⁹ Pa s the second limit changed the mass in the fan rotor by 10⁻⁷.

**With relaxation data** the deviatoric stress has a memory: every Maxwell mode relaxes with `tau_i a(T, p)`. Hot, the modes vanish within a time step and the viscosity rules; cold, they last, apart from what the next paragraph describes. Give only the modes of the glass: a measured spectrum often continues into the melt, whose viscosity is already in the viscosity law, and the program refuses a spectrum that would count it twice. A cell counts as solid from the transition of the p-v-T data or from the temperature where stress lasts longer than 0.1 s, whichever comes first on cooling.

**Below the transition** a glass does not stop relaxing. It relaxes at a speed set by its age: at the age t, it needs the time t / Z(T). This is Struik's law of physical ageing. Z comes from his measurements: 1 at `ageing_T1`, 0.1 at `ageing_T10`, in between and beyond on a logarithmic scale, and not below `ageing_least` (0.01) in the cold (entries of the material file; [Struik 1977](https://resolver.tudelft.nl/uuid:941d2af6-903a-4260-9953-2efb4cb38d2e)). A cell is born when it sets; from then on its reduced time advances by the larger of `dt / a(T, p)` and `beat · Z(T) · ln((age + dt)/age)`. `beat` is not free: it is the time at which the spectrum of the material fits Struik's universal curve `exp(-(t/t0)^(1/3))` best. Stress made in the first seconds therefore loses a good part within minutes, and then ever less per decade of time. Without the two entries the glass is elastic once it is cold; the run says that its residual stress is then too high.

**After ejection** the part cools in still air (10 W/m²K, the whole wall at one temperature) and is stored at room temperature, for `stored_h` hours in all. Its stress goes on relaxing, and the strain it takes up at ejection relaxes as well. The change in *volume* of a glass is not calculated. There are two of about the same size that oppose each other: fast cooling leaves the glass less dense than the slowly measured p-v-T data say, and storage makes it denser again (0.05 % along the flow within two days for the polystyrene plate of the comparison). The program has neither.

**With an elastic modulus only** the plastic is elastic from the moment it sets. Stress that would relax just below that temperature stays in, so the residual stress is an upper estimate; the run says so.

**With neither**, solid cells get a constant high viscosity and warpage is not calculated.

**Semi-crystalline plastics**: with kinetics, the share that has crystallised is calculated in every cell. It releases its heat, thickens the melt, makes it solid at a given share, and sets the volume between those of melt and crystals. Without kinetics, the terms b7 to b9 of the Tait equation stand for it, at the temperatures at which the p-v-T data were measured. Crystals form from nuclei that depend on temperature and pressure only; flow makes no additional ones, and the orientation of crystals is not modelled.

**Coming off the wall.** A mould wall can push but not pull. When the pressure is gone and the last melt is solid, the part gets thinner than the cavity: every solid cell contracts across the wall so that the wall need not pull at it (by more than one atmosphere), and fills its place again before pressure builds up. The direction across the wall comes from the shape of the part, also for walls inclined to the grid (within about 5 degrees). Where walls meet, their directions run into each other. A rod along an axis of the grid contracts towards its axis; a thick block, and a rod inclined to the grid, on all sides. This is a local rule for each cell, not a contact calculation between two bodies.

**Contraction inside the mould.** A plastic with relaxation data also gets shorter along its walls before ejection, when the tension in a wall becomes larger than what friction on the steel can hold. Friction is its coefficient (`friction`; by default that of the material file) times the pressure on the steel, which is the pressure of the plastic and that of the atmosphere, until the wall comes off. It adds up along the wall from its nearest free end, so the ends slide first and the middle last. Nothing moves at the gate, at planes of symmetry, where a wall stands on another one, and along any axis along which steel lies between two places of the part: a box on its core, a plate with a hole or with two ribs. There, and in inclined walls, the part is held until ejection, as everywhere in version 0.2.0. Each line of cells across a wall contracts by itself; the force it takes is balanced with the stiffness of the cooled layers, along both directions of the wall together. The force with which a part that shrinks onto a core presses on it is not added to the friction.

## Fibres

A material file with the block `fibres` adds three things.

**Orientation during filling.** In every cell the second-order orientation tensor moves with the melt and turns with the flow: the equation of Folgar and Tucker, slowed down as by Wang, O'Gara and Tucker (`slow`, their κ). The closure is that of an angular central Gaussian distribution, which is exact for fibres that do not touch. Fibres are taken to point everywhere where the melt enters. After filling their orientation no longer changes.

**Stiffness and contraction.** Fibres that all point one way: the average of Mori and Tanaka with Eshelby's tensor; the free contraction follows from the stiffness without another assumption (Levin). Then the average over the orientation of each cell (Advani and Tucker). How much a cell contracts in volume comes from its mass and the p-v-T data, as without fibres; how this divides into directions comes from the fibres. The tests compare with Eshelby's integral, with the exact solution of a fibre in a tube, with bounds, with 400,000 sampled fibres, and with the theory of laminates for a plate of two layers.

**Release.** One elastic step with the stiffness of every cell. The solid counts as elastic from the moment it sets; what the mould does to it until ejection then has no effect on its final shape.

Viscosity, p-v-T data and conductivity must be those of the plastic with its fibres. The fibres do not change the flow beyond that, heat is conducted equally in all directions, and fibres do not break or gather. **The orientation was compared with a measurement, shrinkage and warpage with fibres were not.**

## Release

The part is freed from the mould and cooled to room temperature in one linear-elastic step. With ageing data the stiffness of every cell is what relaxation has left of it at the end of the storage. Bricks with assumed shear strain and enhanced normal strain (no locking in bending), solved by conjugate gradients with geometric multigrid.

## Checks built in

- Mass is conserved to rounding error in every step.
- The summary counts the solves that did not reach their tolerance.
- The run starts with remarks where the grid is too coarse.
- The elastic step stops with an error if it does not converge or if the load is not in equilibrium.
- p-v-T data whose volume jumps by more than 2 % at the transition are refused: that is a misprint, or a semi-crystalline plastic without its b7 to b9.

## What is not modelled

The effect of fibres on the flow and on heat conduction, long fibres, two-component parts, the uneven filling of branched runners through shear heating (see [Runners](#runners)), trapped air and venting (air traps are found, but the air has no pressure), flow-induced crystallisation and orientation, birefringence, inertia, gravity and jetting, slip at the wall, demoulding forces. The mould is rigid apart from an optional opening in proportion to the pressure. The coolant does not warm up along its channel, and bends do not change its film coefficient. The change of volume of a glass with its rate of cooling and its age is not calculated, nor creep under a load in use.

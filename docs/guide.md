# Building and running HeliosK

[Quick start](../README.md#quick-start) · [Models](../README.md#flow-models) · [Gallery](gallery.md)

## CPU build

Host builds require C++23. For a CUDA-enabled Kokkos build, CMake checks
the compiler and falls back to C++20 if it cannot compile C++23.

The [Conda environment](../environment.yml) provides the host compiler,
CMake 3.28 or newer, Ninja, Open MPI and Catch2 3. CMake looks for Catch2
during configuration, even when building only the solver. The dependency
script also uses Git, curl, tar and `sha256sum`.

From the project root, create the environment once and build the libraries.

```bash
conda env create -f environment.yml
conda activate hpc
JOBS=2 ./scripts/build_extern_libs.sh
```

The [build script](../scripts/build_extern_libs.sh) installs the following
libraries under `extern_libs/install/`. It enables the Serial and OpenMP
Kokkos backends. Set `KOKKOS_ARCH=NONE` to disable host-specific compilation
when building for another CPU.

| Library | Source | Role |
| --- | --- | --- |
| [Kokkos](https://github.com/kokkos/kokkos) | `develop` | Parallel kernels and memory spaces |
| [Cabana](../extern_libs/src/Cabana/) | In-tree fork of `2e52143b6c06` | Block meshes, halo exchange and flux synchronization |
| [Silo](https://github.com/LLNL/Silo) | 4.12.1 | Multiblock PDB output with PMPIO |
| [yaml-cpp](https://github.com/jbeder/yaml-cpp) | 0.9.0 | Case input |
| [indicators](https://github.com/p-ranav/indicators) | `master` | Terminal progress display |

## Selecting a model

Each executable supports one model and dimension. The release preset defaults
to 3D Euler in `build/release/`. For the 2D cylinder example, configure a
separate build directory and point CMake to the Kokkos installation used by
Cabana. This avoids mixing headers and libraries if Conda also supplies Kokkos.

```bash
conda activate hpc
cmake --preset release -B build/euler2d \
  -DKokkos_DIR="$PWD/extern_libs/install/kokkos/lib/cmake/Kokkos" \
  -DHELIOSK_MODEL=euler -DHELIOSK_DIM=2
cmake --build build/euler2d --target heliosk --parallel 2
OMP_NUM_THREADS=1 mpiexec -np 2 ./build/euler2d/heliosk examples/cylinder_mach3.yaml
```

Choose an [input file](../examples/) with the same dimension as the executable.
YAML controls mesh size, boundary conditions, refinement, time limits and output.
Use `amr.enable: true` with a positive `amr.max_level` for block refinement.
HeliosK maintains 2:1 balance, synchronizes coarse and fine fluxes, and
transfers conserved states when the mesh changes. The
[adaptive Sod case](../examples/sod_amr.yaml) uses three refinement levels.

### CUDA Graph replay

Set `amr.cuda_graph: true` to replay a complete SSPRK3 step on a single CUDA
rank with CUDA 12.4 or newer. Replay supports Euler and Navier–Stokes with
optional static immersed walls, the two-phase Allaire model (`two_phase`),
and the 2D Ghost Fluid model (`sharp_interface`). All four support uniform
and adaptive meshes.

```yaml
amr:
  enable: true
  max_level: 2
  block_cells: [16, 16]
  regrid_interval: 40
  cuda_graph: true
```

The first step on each mesh runs normally to initialize the halo maps and
cut-cell neighborhoods. The next step records and runs the graph. Subsequent
steps reuse it until the layout changes or the current `evolve` call ends.

Each replay computes the stability limits for the active model on the GPU,
including capillary waves and interface compression when enabled. It clips
the time step to the next scheduled output or final time. All three stages
use that device value for flux limiting and time integration. Each stage
fills ghosts, synchronizes limited fluxes, applies any small-cell mixing
and checks the Euler trial before combining it with the initial state.
CUDA [conditional nodes](https://docs.nvidia.com/cuda/archive/12.4.0/cuda-c-programming-guide/index.html#conditional-graph-nodes)
prevent later stages from running after a failed trial. The solver reports
the failure and stops without retrying the step.

The Ghost Fluid model checks both extended phase states before evaluating
fluxes and reinitializes signed distance at the configured step interval.
The Allaire model includes conservative level-set transport and the 2D
surface tension source. It also checks the second-stage combination before
using it in the third stage.

Regridding, output and progress reporting stay on the host. CPU, multi-rank,
older CUDA, laser heating, time-dependent boundary profiles and sponge
layers use ordinary time integration.
Measure total elapsed time with replay on and off for the same mesh and output
schedule. Frequent changes to the block layout increase the cost of recording.

## Source map

[The executable](../src/main.cpp) starts MPI and Kokkos, then runs either
[compressible flow](../src/solver/compressible_flow.cpp) or
[incompressible VOF](../src/solver/incompressible_vof.cpp). The directories
under [test](../test/) mirror the source modules.

| To inspect | Start here |
| --- | --- |
| Case setup | [Initial conditions](../src/initial_conditions/flow_cases.hpp), [domain boundaries](../src/boundary/physical_boundary.hpp), [immersed walls](../src/ibm/) |
| State and material laws | [Conservation laws](../src/model/conservation_laws.hpp), [equations of state](../src/model/eos/), [ionization](../src/physics/ionization.hpp) |
| Spatial discretization | [Face reconstruction](../src/hydro/reconstruction/), [Riemann fluxes](../src/hydro/riemann/), [flux divergence](../src/finite_volume/flux_divergence.hpp), [positivity](../src/hydro/positivity.hpp) |
| Time integration | [CFL bounds](../src/time_integrator/cfl.hpp), [explicit Runge–Kutta stages](../src/time_integrator/explicit_runge_kutta.hpp), [CUDA replay](../src/solver/ssprk3_graph.hpp) |
| Material interfaces | [Conservative level set](../src/multiphase/conservative_level_set.hpp), [ghost fluid method](../src/multiphase/ghost_fluid.hpp), [PLIC](../src/vof/plic.hpp), [pressure projection](../src/vof/pressure_projection.hpp) |
| Laser coupling | [Plasma energy deposition](../src/laser/energy_deposition.cpp), [surface pressure impulse](../src/laser/pressure_impulse.hpp) |
| Shared operations | [Vector algebra and slope limiting](../src/math/), [mesh and fields](../src/mesh/), [refinement](../src/amr/), [input and output](../src/io/) |

### Migrating C++ cases

Existing YAML inputs and Silo output formats are unchanged. For a custom
C++ case, update the includes and names below, then rebuild.

- Replace `config.hpp` with [`model/compressible_state.hpp`](../src/model/compressible_state.hpp)
  for `ModelType`, `EOSParams`, `FlowMesh` and `ConservedField`. Include
  [`solver/compressible_scheme.hpp`](../src/solver/compressible_scheme.hpp) for numerical schemes.
- Use `solver::CompressibleFlow` for `run::Solver` and `solver::IncompressibleVof`
  for `run::InsVofSolver`. The `cases`, `equation` and `field` namespaces
  are now `initial_conditions`, `finite_volume` and `mesh`.
- Use `model::NavierStokesModel` for `model::NSModel`. Access state components
  through `ConservedIndex` and `PrimitiveIndex` (formerly `CIdx` and `PIdx`).
- In the VOF solver, `MixtureState` holds volume fraction and momentum,
  `PhaseProperties` describes both fluids, and `PressureProjection` enforces
  incompressibility. Use `readDropletInput` to parse `DropletInput`.

## Testing

After the [quick start](../README.md#quick-start), build the test executables
before running CTest.

```bash
cmake --build --preset release --parallel 2
OMP_NUM_THREADS=1 OMP_PROC_BIND=false ctest --preset release
```

For a focused MPI test, pass `--order decl` so all ranks execute collectives
in the same order.

```bash
OMP_NUM_THREADS=1 OMP_PROC_BIND=false mpiexec -np 2 \
  ./build/release/heliosk_tests '[positivity]' --order decl
```

## Output

Open the `<prefix>.visit` file in the configured output directory with
[VisIt](https://visit-dav.github.io/visit-website/). It indexes the Silo
snapshots in time order. Plot `amr_level` to inspect the refinement pattern.
For a one-dimensional comparison, [extract the Sod profile](../tools/extract_silo_1d.cpp)
and [plot the exact solution](../tools/plot_sod.py) with NumPy and Matplotlib.

If Open MPI buffers the progress display, add `--output :raw` to `mpiexec`.

### Single-rank and MPI plotfiles

Solvers use synchronous Silo output by default, with one mesh
per leaf. The writer puts the global index in the root file before its last
close. In MPI runs the last writer of file group zero creates this index.

To overlap output with time integration on one rank, keep your existing
schedule and enable the options shown in the
[2D Mach 3 AMR cylinder example](../examples/cylinder_mach3_amr.yaml).

```yaml
output:
  dir: output/cylinder_mach3_amr
  prefix: cylinder
  plot_time_interval: 0.1
  filename_by_time: true
  time_digits: 3
  format: silo
  merge_blocks: true
  asynchronous: true
```

- `merge_blocks` joins face-adjacent leaves of the same level and rank
  into rectangular patches. Cell values and resolution are preserved.
  Leave it off for tools that match each Silo block ID to a solver leaf.
  This option also works with synchronous MPI output.
- `asynchronous` requires one rank. The solver samples the device and
  copies the owned fields and geometry to the host before resuming.
  A background thread merges and writes the previous snapshot. At most
  two snapshots are in flight. If the writer falls behind, the solver
  waits at the next handoff. It waits for the last file and propagates
  write failures before returning.
- Choose enough `time_digits` to distinguish adjacent output times.
  Each series index lists completed files in time order.

### Batched HDF5 and XDMF

To enable this optional single-rank format, install the serial HDF5 C
library and headers, then configure with `-DHELIOSK_ENABLE_HDF5=ON`.
Set `HDF5_ROOT` if the library is outside the compiler search path.
Silo remains available in the same build.

Set `output.format` to `hdf5` in the example above. Open the
`<prefix>.xdmf.series` index in ParaView or an individual `.xdmf`
file with an XDMF reader. Keep each descriptor with its matching `.h5`
file. The descriptor uses byte offsets into contiguous datasets. Repacking
or compressing the file invalidates those offsets.

Each plotfile stores `time` and `cycle`, and one contiguous dataset per
cell variable under `/fields`. For patch `i`, `offset[i]` is the first
cell and `cells[i]` gives the cell counts in x, y, z order (x, y in 2D).
The x index runs fastest. The patch arrays `low`, `spacing`, `level` and
`index` record physical coordinates, resolution and the logical block
index at the lower corner.

## Checkpoint and restart

All flow models can [save and resume a simulation](restart.md) on a
different MPI partition. Choose a directory per case, then set
`checkpoint.interval` in steps and `checkpoint.keep` for retention.
Use `restart: latest` to continue the series from the last completed save.

## Adaptive block ordering

HeliosK assigns contiguous ranges of leaf blocks to MPI ranks. The default
order is `morton`. To try Hilbert ordering on a 2D grid, set

```yaml
amr:
  enable: true
  max_level: 2
  block_cells: [32, 32]
  order: hilbert
```

The same order applies at startup and after each regrid. Keep it unchanged
when restarting a checkpoint. Both curves balance the number of blocks.
Compare wall time on the intended mesh and rank count, since the shape of
the refined region determines how many block boundaries cross ranks.

On GPUs, regular Euler and Navier–Stokes stages can compute interior Euler
fluxes while first-phase MPI halo messages are in flight. Boundary stencils
wait for all ghost levels. Cut cells, material extensions and the laser
`pcm_hlle` option keep their original stage ordering.

## Compressible flow

For 2D problems with rotational symmetry, use
[`mesh.coordinates: axisymmetric`](axisymmetric.md). For single-phase gas
flow, select a [gas scheme](spatial_discretization.md) with
`HELIOSK_GAS_SCHEME`. The [boundary guide](boundaries.md) covers stagnation
conditions, characteristic far fields, pressure outlets, moving walls,
time histories and sponge layers. A [pulsed inlet](../examples/pulsed_inlet_2d.yaml)
illustrates the profile and sponge settings.

The [compressible scheme](../src/solver/compressible_scheme.hpp) selects the
reconstruction, Riemann solver and time integrator. Euler flow supports WENO and TENO
reconstruction, HLL, HLLE and HLLC fluxes, and explicit Euler or SSPRK3
integration.

The [Mach 3 cylinder](../examples/cylinder_mach3.yaml) uses a fixed immersed
boundary. The cut-cell method accepts analytic shapes and STL surfaces. It
extrapolates solid ghost states, solves a rigid-wall Riemann problem and mixes
small cut cells with neighboring fluid cells. The spatial index is built into
HeliosK.

## Viscous flow

Configure `-DHELIOSK_MODEL=navier_stokes -DHELIOSK_DIM=2` to run the
[lid-driven cavity](../examples/cavity_re1000.yaml). The moving lid has unit
speed and the Reynolds number is 1000. The relevant YAML settings are

```yaml
viscosity:
  enable: true
  shear: 0.001
  bulk: 0.0
  prandtl: 0.71
boundary:
  y_hi: noslip_adiabatic
  y_hi_velocity: [1.0, 0.0]
```

The thermal conductivity is `mu * cp / Pr`. Set `prandtl: 0` to disable heat
conduction. No-slip faces support `noslip_adiabatic` and `noslip_isothermal`.
The solver applies both acoustic and diffusive time-step limits.

### Viscous immersed boundaries

Run the [Mach 3 cylinder at Re = 1000](../examples/cylinder_ns_mach3.yaml)
with a 2D `navier_stokes` build. The cylinder diameter is 1 and the
freestream density and speed are 1.4 and 3, so the dynamic viscosity is
`1.4 * 3 / 1000 = 0.0042`. The case follows the initial transient with
one level of mesh refinement.

In 2D and 3D, combine `ibm.enable: true` and a supported geometry with
positive shear viscosity to impose a **stationary, adiabatic, no-slip**
immersed wall. The wall exchanges momentum through pressure and viscous
stress. Its mass flux, mechanical power and normal heat flux are zero.
Viscous work and heat conduction across open fluid faces remain active.
Turning off viscosity restores the Euler slip wall. Moving and isothermal
wall settings apply only to the outer domain faces.

Wall traction uses a first-order normal velocity gradient. The wall distance
is estimated from the fluid fraction and normal grid spacing. For a cell
below `ibm.mix_threshold` with a mixing recipient, the estimate includes
one full neighboring cell. An isolated small cell retains its own volume
and can impose a much smaller diffusive time step. This approximation is
most accurate for a planar wall aligned with the grid. Refine near curved
walls and check resolution sensitivity before using wall stresses for
quantitative drag.

## Positivity in compressible runs

The solver requires finite fluid states and density above `1e-13` in the
simulation's units. The same threshold applies to pressure. The frozen
`two_phase` model applies it to the [shifted mixture pressure](two_phase.md#pressure-admissibility),
so a stiffened liquid can sustain tension. Two-material runs also check
composition and, for the sharp interface, both phase extensions. The solver
never adds mass or energy to meet these bounds.

The configured reconstruction runs from the first step. A troubled WENO face
state moves toward its own cell average until it is admissible. The
[Hu–Adams–Shu](https://arxiv.org/abs/1203.1540) type flux limiter then tests
the contribution to both adjacent cells. It blends the high-order flux,
including any viscous and heat fluxes, with a local Lax–Friedrichs flux using
one coefficient for the shared face. In the diffuse two-material model, the
contact velocity uses that same coefficient. Small cut cells distribute their
fluid volume and conserved quantities together, then take a weighted average
of the receiving cells' states.

The solver checks the full forward Euler update at every SSPRK3 stage,
including the effects of flux synchronization, cut-cell mixing and sources.
An invalid initial state or stage stops the run on all MPI ranks. Use the
reported rank, local block, cell, RK stage and time step to locate the first
invalid state. The solver advances in place without rollback or automatic
time-step retries. Laser diagnostics are written only after the coupled
step passes validation.

When a limiter triggers, the run summary reports limited face evaluations
and inconclusive low-order splits. Counts include repeated evaluations at
block boundaries. An inconclusive split means the one-face test could not
establish positivity even for the low-order flux. The solver then checks
the full stage update with that flux.

## Two-phase flow

| Model | Interface | Guide |
| --- | --- | --- |
| `two_phase` | A regularized liquid indicator with the interface at 0.5 | [Conservative level set](two_phase.md) |
| `sharp_interface` | A signed-distance zero contour with separate liquid and gas states | [Ghost fluid method](sharp_interface.md) |
| `ins_vof` | Piecewise linear interface reconstruction and a pressure projection | [Geometric VOF](ins_vof/README.md) |

Choose face reconstruction at build time with
[`HELIOSK_TWO_PHASE_RECONSTRUCTION`](two_phase.md#face-reconstruction)
for the diffuse model (default `Weno1`) or
[`HELIOSK_SHARP_RECONSTRUCTION`](sharp_interface.md#face-reconstruction)
for the Ghost Fluid model (default `MusclMC`).

The [oscillating drop comparison](oscillating_drop.md) documents the
diffuse-interface setup and the expected periods. The
[sharp-interface case](../examples/oscillating_drop_sharp_2d.yaml) also
supports one refinement level on top of its 128 × 128 mesh. If you enable
AMR with `Weno9JS` in that case, set `amr.block_cells: [32, 32]`.

The 3D incompressible model supports CPU MPI and single-rank CUDA. To run the
[static tin droplet](../examples/tin_static_3d.yaml) on eight ranks, use

```bash
cmake --preset release -B build/ins-vof \
  -DKokkos_DIR="$PWD/extern_libs/install/kokkos/lib/cmake/Kokkos" \
  -DHELIOSK_MODEL=ins_vof -DHELIOSK_DIM=3
cmake --build build/ins-vof --parallel 2
OMP_NUM_THREADS=1 OMP_PROC_BIND=false mpiexec -np 8 \
  ./build/ins-vof/heliosk_tests --order decl
OMP_NUM_THREADS=1 mpiexec -np 8 ./build/ins-vof/heliosk examples/tin_static_3d.yaml
```

For a single GPU, configure the same model with CUDA-enabled Kokkos and its
matching compiler. Select one device with `CUDA_VISIBLE_DEVICES` and run
`heliosk examples/tin_droplet_3d.yaml` directly. By default, the pressure projection uses
additive geometric multigrid on CUDA and block symmetric Gauss–Seidel on CPU.
With CUDA 12.4 or newer and a driver that supports conditional graph nodes,
the GPU controls the PCG loop. This works independently of the SSPRK3 option
`amr.cuda_graph`. Builds with older CUDA toolkits check convergence on the
host. Both backends recompute the pressure residual and check
`max |dt div(u)|` against `projection.tolerance` before accepting the step.
See the [single-GPU filament benchmark](ins_vof/README.md#单卡-v100-实测).

VOF uses `output.directory` and `output.plot_interval` (steps). It accepts
the same `format`, `merge_blocks` and `asynchronous` options as the
[other solvers](#single-rank-and-mpi-plotfiles). Keep unmerged Silo output
for fixed-block readers such as `extract_vof_slice --cells`. Checkpoints
remain independent of the plot format and contain the projected face speeds.

The [refinement example](../examples/tin_predictive_3d.yaml) tracks sheets,
rims, ligaments and necks between regrids. See the
[restart comparison](ins_vof/predictive.md) and [grid study](ins_vof/pbs_results.md)
for the checkpoint format and resolution checks.

### Multilevel pressure projection

Set `projection.preconditioner: mlmg` to use a symmetric multigrid V-cycle
inside PCG. The same option works on CPU, on CPU with MPI, and on one CUDA
GPU. For the [periodic filament](../examples/tin_filament_amr_3d.yaml), keep
the existing tolerance and iteration limit. The settings under `mlmg` below
are optional and show the defaults.

```yaml
projection:
  tolerance: 1.e-11
  max_iterations: 1000
  solver: pcg
  preconditioner: mlmg
  mlmg:
    cycle: V
    pre_smooth: 1
    post_smooth: 1
    smoother: weighted_jacobi
    prolongation: smoothed
    bottom_solver: direct
    cuda_graph: true
```

Use even block dimensions. Choose equal positive smoothing counts so that
the post-sweeps reverse the pre-sweeps. With `smoother: chebyshev`, use at
least two sweeps on each pass to vary the damping. Choose
`prolongation: constant` to reduce coarse matrix storage. For CUDA debugging,
`cuda_graph: false` runs the same V-cycle with host convergence checks.
Omit `preconditioner` or use `default` to select the original CPU or GPU
preconditioner.

The [cell operator](../src/linear_solver/elliptic_operator.hpp) acts on the
pressure impulse `dt p`. At a 2:1 interface the pressure difference uses
the mean of four fine neighbours. The transpose splits the integrated flux
equally among them. The projection removes the volume-weighted pressure
mean and checks the true residual before correcting face velocities.

The [first restriction](../src/linear_solver/octree_multigrid.cpp) sums the
integrated residual over each group of eight siblings. The
[remaining levels](../src/linear_solver/multigrid.cpp) combine cells within
each block, merge sibling leaves, then coarsen the base grid. Interpolation
uses coefficient-dependent smoothing on coarse levels with at most 32
stored entries per row on average. Wider stencils use constant interpolation
to control fill. Restriction is the transpose of interpolation and the
coarse equation uses `Pᵀ A P`. The direct solve has at most 16 unknowns and
projects out the constant mode for periodic or pure Neumann diffusion.
Regridding rebuilds the hierarchy. Changes in density update numerical
coefficients in place.

The [MPI implementation](../src/linear_solver/distributed_multigrid.cpp)
overlaps fine-grid interior rows with neighbour exchange. After the first
restriction, rank 0 solves the coarse problem and scatters corrections.
Allow enough memory on rank 0 for the coarse operators and their sparse
products. CUDA uses one MPI rank and captures the entire V-cycle within the
conditional PCG graph.

## Laser coupling

Compressible runs can use [plasma heating](laser.md) with ray tracing,
inverse bremsstrahlung and source subcycling. Start with the
[linear ramp](../examples/laser_linear_ramp_2d.yaml) or
[AMR ablation case](../examples/laser_ablation_2d_amr.yaml).
The [droplet guide](laser_droplet.md) covers geometry, units and the
single-temperature approximation. The [validation record](laser_validation.md)
reports energy balance and model limits.

The incompressible solver uses the same incident light sampling to apply
a [surface pressure impulse](ins_vof/laser.md) once before time integration.
The [tin target case](../examples/tin_laser_3d.yaml) then follows deformation
with geometric VOF and AMR. The sharp-interface solver has no laser coupling.

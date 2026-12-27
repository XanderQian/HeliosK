# Sharp-interface Level Set for the 2D oscillating drop

The `sharp_interface` build uses separate liquid and gas Euler states and a
signed-distance Level Set. Positive `level_set` denotes liquid, negative
denotes gas, and **the interface is the zero contour**. The physical density,
velocity, pressure and EOS are selected from the phase containing the cell
center. They are never interpolated with a smoothed material indicator.

## Formulation

* Each material has its own density, momentum, total energy and stiffened-gas
  EOS. Nonphysical-side states are ghost-fluid extensions, not mixed material.
* Each phase requires finite density and finite acoustic pressure
  `p + p_inf`, both strictly above `1e-13` in solver units. Liquid tension
  (`p < 0`) is admissible within that bound. An ideal gas has `p_inf = 0`
  and requires positive pressure. These checks cover both physical and ghost
  states, AMR prolongation, reconstructed faces and trial flux updates.
  An inadmissible SSPRK3 stage terminates the run without a time-step retry.
* An iterative two-material Riemann problem is solved along the outward liquid
  normal with `p_liquid - p_gas = sigma * curvature` and a common interface
  normal velocity. The pressure bracket enforces both acoustic bounds after
  applying the jump. Shock and rarefaction wave curves use each material's EOS.
* Riemann ghost states provide the boundary data for each phase. The default
  scheme uses HLLC with MC-limited MUSCL reconstruction. Each phase present
  at the face is limited for positivity before coarse/fine flux synchronization.
  Only a phase's physical cells receive its Euler RHS. There is no CSF force
  or diffuse-mixture pressure law.
* The signed-distance field is advected using the interface normal velocity,
  second-order limited upwind derivatives, and the same SSPRK3 time integrator.
* Narrow-band Godunov reinitialization is performed periodically. Cells adjacent
  to a sign change are held fixed to retain their subcell zero crossings.
* `volume_fraction` comes from a planar cut reconstructed from the distance
  and its gradient. It measures area in Cartesian cells and ring volume in
  axisymmetric cells. It is used only for output and diagnostics.

The implementation follows the Ghost Fluid approach introduced by
[Fedkiw et al. (1999)](https://doi.org/10.1006/jcph.1999.6236). ALPACA's
[sharp-interface formulation](https://doi.org/10.1016/j.cpc.2021.108246) and
the locally available interface Riemann and curvature routines informed the
mathematical design; this is an independent implementation, not copied code.

This is a **cell-centered Ghost Fluid method**, not ALPACA's full conservative
cut-cell method. It does not enforce exact phase-mass or total interfacial-energy
conservation as the interface crosses cells. Diagnostics reconstruct phase mass
geometrically; mass drift and period convergence must be measured. No global
volume correction or mass clipping conceals interface transport errors.

The solver supports **2D inviscid** Cartesian and [axisymmetric](axisymmetric.md)
meshes with optional block AMR. It accepts periodic, symmetry or zero-gradient
boundaries and constant surface tension. A sphere on the axis has a Laplace
jump of `2*sigma/R`. Both geometries support [restart](restart.md).
Phase change is outside this formulation. Laser deposition, IBM and viscous/thermal walls are
explicitly rejected for this model. Existing diffuse-interface laser cases
remain a separate `two_phase` build.

## Face reconstruction

Set `HELIOSK_SHARP_RECONSTRUCTION` at build time to select the reconstruction
for both liquid and gas. The default `MusclMC` uses a monotonized central
limiter. Each phase uses its own states and ghost extensions. The choice
leaves the two-material Riemann solve, signed-distance advection and
reinitialization unchanged.

To run the [oscillating drop](../examples/oscillating_drop_sharp_2d.yaml)
with WENO5-Z after [building the dependencies](guide.md#cpu-build), use

```bash
conda activate hpc
cmake --preset release -B build/sharp-weno5z \
  -DKokkos_DIR="$PWD/extern_libs/install/kokkos/lib/cmake/Kokkos" \
  -DHELIOSK_MODEL=sharp_interface -DHELIOSK_DIM=2 \
  -DHELIOSK_SHARP_RECONSTRUCTION=Weno5Z
cmake --build build/sharp-weno5z --target heliosk --parallel 2
OMP_NUM_THREADS=1 ./build/sharp-weno5z/heliosk examples/oscillating_drop_sharp_2d.yaml
```

`CharacteristicWeno5Z` reconstructs the acoustic, entropy and shear waves
of each phase. `HybridCentralWeno` uses a central flux in smooth regions.
Elsewhere the [hydro smoothness sensor](spatial_discretization.md#characteristics-and-shock-detection)
selects characteristic WENO5-Z, characteristic WENO3-Z or first-order
states for `AllSpeedHLLC`. For a stiffened gas the characteristic speeds
and pressure sensor use the phase's shifted pressure `p + p_inf`.

The halo width per side is `H = 2 * max(2, requiredNumGhost())`. It covers
both the face stencil and the donor cells needed to extend the other phase.
The extension first looks for physical donors within two cells. If it finds
none, it expands the search one layer at a time up to the stencil radius.
It also checks for sign changes beyond the usual distance band so that a
stretched Level Set cannot leave a stale state on a wide stencil.

On each refined axis, `amr.block_cells` must be even, divide the root cell
count and span at least `2H` cells.

| Ghost layers H | Minimum cells per refined axis | Supported values |
| ---: | ---: | --- |
| 4 | 8 | `MusclMC` (default), `Weno1`, `Linear`, `Upwind3`, `Weno3JS`, `Weno3Z`, `Weno3N`, `Weno3FP` |
| 6 | 12 | `Upwind5`, `Weno5JS`, `Weno5Z`, `Weno6CU`, `Weno6CUM1`, `Weno6CUM2`, `Teno5`, `Teno5A`, `Teno6`, `Teno6A`, `CharacteristicWeno5Z`, `HybridCentralWeno` |
| 8 | 16 | `Weno7JS`, `Weno7Z` |
| 10 | 20 | `Weno9JS` |

## Oscillating-drop input

`examples/oscillating_drop_sharp_2d.yaml` uses the ALPACA quarter-domain
conditions: `[0,1]^2`, a radius-0.4 drop centered at `(0,0)`, densities 100/5,
surface tension 200, liquid velocity `(-x/0.4,y/0.4)`, initially stationary gas,
and final time 1.0. Left and bottom boundaries are symmetry planes.

Liquid bulk pressure is 10500 and gas pressure 10000. The stiffened-gas liquid
uses gamma=7.15 and p_inf=89500, matching the initial pressure and sound speed
of ALPACA's Tait liquid at rho=100. It shares that Tait law along a pure-liquid
smooth isentrope, but is an energy-dependent EOS. This thermodynamic difference
from ALPACA is retained and is independent of whether the interface is sharp.

There is no `interface_width`, `compression_speed` or
`compressible_volume_fraction` option in sharp input; the parser rejects them.
The numerical controls are `reinitialization_interval`, `reinitialization_steps`
and `reinitialization_cfl`. An interval of zero disables reinitialization.

For single-rank runs on CUDA 12.4 or newer, set `amr.cuda_graph: true`
to [replay the full SSPRK3 step](guide.md#cuda-graph-replay). Each replay
includes ghost-fluid extension and checks both phase states before computing
the phase fluxes. The distance sweeps run only on scheduled steps.
After a mesh change, one ordinary step prepares the new halo maps.

The example defaults to a uniform 128 by 128 grid with `amr.enable: false`.
Its 16 by 16 blocks fit every scheme on the uniform grid. Set `amr.enable: true`
for one refinement level (finest spacing 1/256) and regridding every 20 steps.
With `Weno9JS` and AMR, set `amr.block_cells: [32, 32]` to meet the 20-cell
minimum while dividing the 128-cell root grid evenly.

Signed-distance interface blocks and their ghost/curvature/reinitialization
stencils stay at the finest level; pure-phase regions use the Lohner indicator.
Euler flux restriction synchronizes coarse/fine faces. State transfer checks
both material states for admissibility. This does not remove the Ghost Fluid
method's interfacial conservation limitations described above.

## Build and run on the cluster

From the local HeliosK checkout:

```bash
bash scripts/run.sh --sharp-drop
```

The command synchronizes sources and submits a four-core PBS job to `batch`
with an eight-hour walltime limit. The job configures `build/sharp2d` with
`-DHELIOSK_MODEL=sharp_interface -DHELIOSK_DIM=2`, compiles, and runs four MPI
processes with one OpenMP thread each. Thread variables are explicitly exported
to ranks, and rank shells bind to the Linux CPUs corresponding to their PBS
core slots. PBS host aliases are retained for MPI launch. Rank zero logs directly
to the shared file in `Log/` to avoid MPI buffering of carriage-return progress
lines. PBS stdout/stderr go to `/dev/null`; no extra `.pbs.log` is created.

The script uses the `noamr_4core` log/output suffix when AMR is disabled, and
`amr_4core` when `enable` is true and `max_level` is positive. Both modes use
the same YAML and four MPI ranks.

On an already synchronized cluster checkout:

```bash
bash scripts/run.sh --cluster --sharp-drop
```

Monitor and download from a local terminal:

```bash
ssh sugon 'tail -f ~/HeliosK/Log/heliosk_sharp_drop_noamr_4core.log'
rsync -avz sugon:~/HeliosK/output/oscillating_drop_sharp_2d_noamr_4core/ \
  /mnt/hgfs/D/linux_windows/heliosk_sharp_drop/
```

Open `phase.visit` and plot `level_set=0`. The 0.5 contour used by the diffuse
case is not the interface in this build. `rho,u,v,p` are the selected physical
state. `liquid_*` and `gas_*` also include nonphysical-side ghost extensions;
mask them by the distance sign when visualizing physical phases.

The example uses `output.filename_by_time: true` with `time_digits: 6`, naming
snapshots `phase_t0.000000.silo`, `phase_t0.010000.silo`, and so on. Actual
solver steps and physical times remain stored in Silo metadata. The default
for other inputs remains step-based filenames. If two output times round to
the same filename, the writer stops before overwriting a frame; increase
`time_digits` for smaller time scales. `phase.visit` lists the resulting names.
Time naming passed a regression covering Silo cycle/time metadata, parallel
file groups, unchanged step naming and collision protection with one and two
MPI processes. A four-rank short run to t=0.02 wrote the three expected
time-named frames, which the existing postprocessor read successfully.

The postprocessor recognizes sharp output and integrates `liquid_rho` weighted
by geometric `volume_fraction`. It uses the liquid-side velocity for kinetic
diagnostics. `diagnostics.csv` and the log report mass drift and the kinetic
period against the 2D small-amplitude reference 0.2350952672; the shape period
is 0.4701905343. A complete run writes 101 frames at spacing 0.01. A short run
can be inspected with `analyze_oscillating_drop phase.visit diagnostics.csv
--partial`, which explicitly skips the complete-period assessment.

Matching the interface representation and input parameters does not establish
benchmark agreement. Complete-run period error, damping, spurious currents and
geometric mass drift require resolution studies before quantitative use.

## CPU verification (2026-12-11)

The AMR extension passed all 13 sharp-interface tests with one and two MPI
processes, including interface refinement/coarsening protection, serial/MPI
agreement during regridding, and pure-phase mass/momentum/energy conservation
across coarse/fine faces. A four-rank short run of the 128 by 128 root grid with
one AMR level reached t=0.002 in 525 steps, wrote three readable snapshots, and
reported maximum relative geometric liquid-mass drift 4.9983e-6. This is a short
AMR validation, not a complete-period or grid-convergence assessment.

Before AMR was enabled, cluster `hpc` builds passed ten sharp-interface test cases with one and two MPI
processes. These cover nonlinear interface Riemann states and Laplace balance,
exact planar cut areas, unmixed physical output, resting and translating drops,
anchored reinitialization, curvature refinement, rejected unsupported input,
and agreement between serial and distributed evolution of an interface crossing
the MPI partition. These runs used the default `MusclMC` scheme with four
ghost layers covering the two-cell stencil and the two-cell phase extension.

The 128 by 128 configuration completed a short run to t=0.002 and wrote three
readable snapshots. The following uniform-grid checks ran to t=1, writing 101
frames each, using one MPI process and four OpenMP threads:

| Grid | Measured kinetic period | Relative period error | Maximum relative geometric liquid-mass drift |
|---|---:|---:|---:|
| 32 by 32 | 0.2513836105 | 6.93% | 0.232% |
| 64 by 64 | 0.2380303613 | 1.25% | 0.112% |

The reference kinetic period is 0.2350952672. The common postprocessor uses broad
velocity-squared maxima with parabolic interpolation, rather than ALPACA's
SciPy peak-width selection. The observed improvement is an initial resolution
check; it is not a demonstrated asymptotic order or a complete ALPACA validation.
The complete 128 by 128 run has not been performed. The validation data are in
`build/validation/sharp32_diagnostics.csv`, `sharp64_diagnostics.csv` and
`sharp128_diagnostics.csv` on the cluster, with the solver/check log in
`build/validation/sharp_interface_final.log`.

Compatibility checks also compiled the 3D Euler executable and passed all 23
non-laser multiphase regression cases in the existing diffuse `two_phase` build
(17519 assertions). These checks ran on cluster CPUs; no GPU validation was
performed.

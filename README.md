<p align="center">
  <img src="assets/heliosk-logo.svg" alt="HeliosK logo" width="880">
</p>

<h3 align="center">Kokkos-native hydrodynamics with block-based adaptive mesh refinement</h3>

<p align="center">
  <img src="https://img.shields.io/badge/C%2B%2B-20-00599C?logo=c%2B%2B&logoColor=white" alt="C++20">
  <img src="https://img.shields.io/badge/Kokkos-performance%20portable-1f8fff" alt="Kokkos">
  <img src="https://img.shields.io/badge/AMR-octree%20%2F%20quadtree-ff9e45" alt="Block AMR">
  <img src="https://img.shields.io/badge/output-Silo-6c5ce7" alt="Silo output">
</p>

## Overview

HeliosK is a dimension-aware finite-volume hydrodynamics solver built on Kokkos, Cabana, ArborX, MPI, Silo, and yaml-cpp. It supports compile-time 2D or 3D binaries, structured single-grid simulations, dynamically enabled octree/quadtree block-based adaptive mesh refinement, and cut-cell immersed boundaries for analytic geometries and arbitrary STL surfaces.

## Highlights

- 3D incompressible two-phase flow with geometric PLIC transport, consistent momentum fluxes, surface tension and a composite AMR pressure projection on MPI CPUs
- High-order reconstruction schemes, including WENO and TENO families
- HLL, HLLE, and HLLC Riemann solvers with multiple wave-speed estimates
- Compressible Navier-Stokes physics with constant shear/bulk viscosity, Prandtl-closed heat conduction, moving no-slip walls, and parabolic time-step control
- Explicit Euler and SSPRK3 time integration
- Runtime-selectable block AMR with 2:1 balancing, flux synchronization, and conservative regridding
- Cut-cell immersed boundary method (IBM) via Kokkos-native ArborX, Marching Tetrahedra/Triangles, exact rigid-wall Riemann flux, layer-by-layer solid ghost extrapolation, and GPU-friendly conservative mixing
- MPI mesh decomposition with YAML-driven simulation configuration
- Multiblock Silo output for visualization and analysis

## Block AMR in action

<p align="center">
  <img src="assets/riemann2d-amr.png" alt="Two-dimensional Riemann problem solved with block AMR" width="880">
</p>

Two-dimensional Riemann problem at *t* = 0.3 on a 128×128 root grid with three refinement
levels (effective 1024×1024 finest resolution), computed with 32 MPI ranks. Density contours
resolve the spiral jet roll-up and contact-surface instabilities while the adaptive quadtree
tracks the shock system with level-3 blocks and coarsens the quiet far-field quadrants back to
the root level — using only ~40% of the cells of a uniform finest-level mesh.

## Multi-GPU high-resolution showcase

<p align="center">
  <img src="assets/riemann2d-4096.gif" alt="Two-dimensional Riemann problem evolving from t = 0 to t = 1.5 on a 4096x4096 grid using 4 GPUs" width="880">
</p>

Two-dimensional Riemann problem (Configuration 3) evolving from *t* = 0 to *t* = 1.5 across 18
snapshots on a uniform 4096×4096 grid (16.78M cells, WENO5-JS + HLLC + SSPRK3), computed
with 4 MPI ranks × 4 Tesla V100 GPUs (83,071 steps in 26.4 minutes, 19.06 ms/step end-to-end
including 18 parallel Silo snapshots, ~880 Mcells/s). Left: density field; right: numerical
Schlieren highlighting the jet roll-up, Kelvin–Helmholtz shear-layer vortices, and secondary
shocklets.

<p align="center">
  <img src="assets/kh512-amr-l5.gif" alt="Kelvin–Helmholtz instability evolving from t = 0 to t = 2.0 on a 512x512 root grid with 5-level AMR (effective 16384x16384) using 4 GPUs" width="880">
</p>

Kelvin–Helmholtz double-shear-layer instability evolving from *t* = 0 to *t* = 2.0 across 32
snapshots on a 512×512 root grid with five block-AMR refinement levels (effective 16384×16384
finest resolution, `32×32` blocks, device-resident AMR halo/flux sync/indicator/regrid),
computed with 4 MPI ranks × 4 Tesla V100 GPUs (152,420 steps in 34.1 minutes; active mesh grows
from 256 to 18,769 blocks — 19.2M cells, 7.2% of an equivalent uniform 16384×16384 grid). Left:
density field; right: dynamic quadtree refinement levels (L0–L5) tracking the primary vortex
roll-up and fine shear-layer filaments.

## Cut-cell immersed boundary

<p align="center">
  <img src="assets/cylinder-mach3-ibm.png" alt="Mach 3.0 supersonic flow past a cylinder solved with cut-cell IBM on a 1024x512 grid" width="880">
</p>

Mach 3.0 supersonic flow past a 2D circular cylinder (*R* = 0.5, *γ* = 1.4) at *t* = 6.0 on a
uniform 1024×512 grid (524k cells, 128 cells across the cylinder diameter, WENO5-JS + HLLC +
SSPRK3 + cut-cell IBM with linear solid ghost extrapolation and conservative mixing), computed
with 48 MPI ranks (12,710 steps in 3.98 minutes). The cut-cell method captures the crisp detached
bow shock (stagnation pressure *p*<sub>max</sub> = 12.063 vs. theoretical Rayleigh Pitot 12.061,
0.02% error; stagnation density *ρ*<sub>max</sub> = 6.026 vs. 6.012, 0.23% error), Prandtl–Meyer
expansion fans, tail recompression shocks, and unsteady wake vortex shedding.

## Dependencies

A C++20 compiler, CMake ≥ 3.28, Ninja, and an MPI implementation (tested with OpenMPI) are
required; Catch2 3 is needed only for the unit tests. The remaining libraries are built and
installed below `extern_libs/install/` by `scripts/build_extern_libs.sh`:

| Dependency | Version | Purpose |
| --- | --- | --- |
| [Kokkos](https://github.com/kokkos/kokkos) | `develop` | Performance-portable execution backends (Serial/OpenMP host backends; CUDA/HIP for GPU builds) |
| [Cabana](https://github.com/ECP-copa/Cabana) | vendored in-tree | Grid infrastructure, extended with the block-based `AdaptiveMesh` AMR mesh type (forked from upstream `master` at `2e52143b6c06`, tracked under `extern_libs/src/Cabana/`) |
| [ArborX](https://github.com/arborx/ArborX) | `master` | Kokkos-native spatial search for cut-cell immersed-boundary geometry queries |
| [Silo](https://github.com/LLNL/Silo) | 4.12.1 | Multiblock PDB output with PMPIO parallel I/O |
| [yaml-cpp](https://github.com/jbeder/yaml-cpp) | 0.9.0 | YAML case configuration |
| [indicators](https://github.com/p-ranav/indicators) | `master` | Terminal progress display |
| [Catch2](https://github.com/catchorg/Catch2) | 3.x | Unit test framework (tests only) |

Optional analysis tooling uses Python 3 with NumPy and Matplotlib (`tools/plot_sod.py`),
and the multiblock Silo plotfiles can be visualized directly with
[VisIt](https://visit-dav.github.io/visit-website/).

## Build

Use the project conda environment and build the external dependencies first:

```bash
conda activate hpc
./scripts/build_extern_libs.sh
cmake --preset release
cmake --build --preset release
```

`HELIOSK_DIM` selects the spatial dimension at configure time:

```bash
cmake --preset release -DHELIOSK_DIM=2
cmake --build --preset release
```

`HELIOSK_MODEL` selects the compiled conservation model. The default `euler`
build contains no viscous code paths; `navier_stokes` enables the independent
compressible Navier-Stokes model and runtime `viscosity:` YAML coefficients:

```bash
cmake -S . -B build/ns2d -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DHELIOSK_DIM=2 -DHELIOSK_MODEL=navier_stokes
cmake --build build/ns2d
```

A Navier-Stokes input enables transport terms with, for example:

```yaml
viscosity:
  enable: true
  shear: 0.001   # mu; Re = rho U L / mu = 1000 for rho=U=L=1
  bulk: 0.0
  prandtl: 0.71  # kappa = mu cp / Pr; zero disables heat conduction
```

No-slip faces use `noslip_adiabatic` or `noslip_isothermal`; tangential wall
motion is prescribed per face, as in `examples/cavity_re1000.yaml`:

```yaml
boundary:
  y_hi: noslip_adiabatic
  y_hi_velocity: [1.0, 0.0]
```

Viscous cut-cell IBM fluxes are not implemented yet; the input parser rejects
that combination instead of silently dropping diffusion at immersed boundaries.

## Run

Pass a YAML case file as the first argument:

```bash
mpiexec -np 4 ./build/release/heliosk examples/sod.yaml
```
If the progress bar does not appear during execution, add `--output :raw` to the `mpiexec` command to forward output immediately without waiting for complete lines.

```bash
mpiexec --output :raw -np 1 ./build/release/heliosk examples/sod.yaml
```

Example configurations include:

- `examples/sod.yaml` — Sod shock tube
- `examples/riemann2d.yaml` — two-dimensional Riemann problem
- `examples/kh.yaml` — Kelvin–Helmholtz instability
- `examples/sod_amr.yaml` — Sod shock tube with block AMR enabled
- `examples/cylinder_mach3.yaml` — Mach 3.0 supersonic flow past a 2D cylinder with cut-cell IBM
- `examples/cavity_re1000.yaml` — low-Mach lid-driven cavity at Re = 1000 (requires `HELIOSK_MODEL=navier_stokes`, `HELIOSK_DIM=2`)

## 3D geometric VOF with adaptive refinement

The [incompressible two-phase solver](docs/ins_vof/README.md) requires a
host Kokkos backend and MPI. With the dependencies above installed, build
and run the [static droplet](examples/tin_static_3d.yaml) on a CPU allocation.

```bash
cmake -S . -B build/ins-vof -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DHELIOSK_DIM=3 -DHELIOSK_MODEL=ins_vof
cmake --build build/ins-vof
export OMP_NUM_THREADS=1 OMP_PROC_BIND=false
mpiexec -np 8 build/ins-vof/heliosk_tests --order decl
mpiexec -np 8 build/ins-vof/heliosk examples/tin_static_3d.yaml
```

The [tin droplet example](examples/tin_predictive_3d.yaml) predicts local
thinning between regrids and sets separate refinement limits for sheets,
rims, ligaments and necks. The [restart study](docs/ins_vof/predictive.md)
explains the checkpoint format and compares MPI partitions. The
[grid study](docs/ins_vof/pbs_results.md) reports separate resolution checks
for a prescribed impulse and a periodic filament.

![Early deformation of a 67 µm tin droplet after a laser impulse](docs/ins_vof/predictive/167302/shape.png)

## Laser energy deposition

For a frozen spherical liquid target, the 3D `ins_vof` branch also accepts
[surface pressure impulses from the shared laser source](docs/ins_vof/laser.md).
The [tin example](examples/tin_laser_3d.yaml) follows post-pulse deformation
with geometric VOF and AMR using illustrative absorption and recoil coefficients.

An SI, fixed-ionization single-temperature laser module provides Cell-AVG
parabolic ray tracing, inverse-bremsstrahlung heating, AMR/MPI ray migration,
source subcycling, and Silo/CSV diagnostics. See [the implementation guide](docs/laser.md)
for supported physics, units, build instructions, tests, and current limitations.
The small 2D optical and fluid-target configurations are
`examples/laser_linear_ramp_2d.yaml` and `examples/laser_ablation_2d_amr.yaml`.
For a laser incident on a circular tin-density fluid target, run
`examples/laser_droplet_2d.yaml`; [the droplet guide](docs/laser_droplet.md)
describes its geometry, configurable SI parameters and ideal-plasma limitations.

## Test

```bash
ctest --preset release
```

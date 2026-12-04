<p align="center">
  <img src="assets/heliosk-logo.svg" alt="HeliosK logo" width="880">
</p>

<h3 align="center">Kokkos-native compressible hydrodynamics with block-based adaptive mesh refinement</h3>

<p align="center">
  <img src="https://img.shields.io/badge/C%2B%2B-20-00599C?logo=c%2B%2B&logoColor=white" alt="C++20">
  <img src="https://img.shields.io/badge/Kokkos-performance%20portable-1f8fff" alt="Kokkos">
  <img src="https://img.shields.io/badge/AMR-octree%20%2F%20quadtree-ff9e45" alt="Block AMR">
  <img src="https://img.shields.io/badge/output-Silo-6c5ce7" alt="Silo output">
</p>

## Overview

HeliosK is a dimension-aware finite-volume hydrodynamics solver built on Kokkos, Cabana, MPI, Silo, and yaml-cpp. It supports compile-time 2D or 3D binaries, structured single-grid simulations, and dynamically enabled octree/quadtree block-based adaptive mesh refinement.

## Highlights

- High-order reconstruction schemes, including WENO and TENO families
- HLL, HLLE, and HLLC Riemann solvers with multiple wave-speed estimates
- Explicit Euler and SSPRK3 time integration
- Runtime-selectable block AMR with 2:1 balancing, flux synchronization, and conservative regridding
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

## Test

```bash
ctest --preset release
```

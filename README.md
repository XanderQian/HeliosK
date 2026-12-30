# <img src="assets/heliosk-logo.svg" width="52" align="absmiddle" alt=""> HeliosK

HeliosK is a C++23 finite-volume solver for compressible and incompressible flow.
It uses Kokkos, Cabana and MPI for parallel execution with block-based
adaptive mesh refinement (AMR). Applications include laser heating of plasmas and droplet dynamics.

[Build and test](docs/guide.md) · [Examples](examples/) · [Restart](docs/restart.md) · [Gallery](docs/gallery.md) · [Lasers](docs/guide.md#laser-coupling) · [Source map](docs/guide.md#source-map)

<table>
  <tr valign="top">
    <td align="center" width="33%">
      <a href="docs/gallery.md#laser-heating"><img src="assets/laser-droplet-preview.png" alt="Laser rays and power deposited along the illuminated edge of a plasma target"><br>Laser heating</a>
    </td>
    <td align="center" width="33%">
      <a href="docs/gallery.md#mach-3-flow-past-a-cylinder"><img src="assets/cylinder-mach3-preview.png" alt="Density across the detached bow shock and wake of a cylinder"><br>Mach 3 bow shock</a>
    </td>
    <td align="center" width="33%">
      <a href="docs/gallery.md#kelvinhelmholtz-instability"><img src="assets/kh-preview.png" alt="Density showing two vortices rolling up in the upper shear layer"><br>Kelvin–Helmholtz</a>
    </td>
  </tr>
</table>

## Quick start

Build the default 3D Euler solver and run the Sod shock tube on two MPI ranks.
Start in the repository root on Linux with Conda installed.

```bash
conda env create -f environment.yml
conda activate hpc
JOBS=2 ./scripts/build_extern_libs.sh
cmake --preset release -DKokkos_DIR="$PWD/extern_libs/install/kokkos/lib/cmake/Kokkos"
cmake --build --preset release --parallel 2 --target heliosk
OMP_NUM_THREADS=1 mpiexec -np 2 ./build/release/heliosk examples/sod.yaml
```

Open `output/sod/plt.visit` in [VisIt](https://visit-dav.github.io/visit-website/) to view the solution.

## Flow models

See [axisymmetric flow](docs/axisymmetric.md) for supported compressible models.
For ideal gases, see [boundary conditions](docs/boundaries.md) and
[spatial discretization](docs/spatial_discretization.md).

Set `HELIOSK_MODEL` and `HELIOSK_DIM` at configure time. Use a separate build directory for each combination.

| `HELIOSK_MODEL` | Formulation | Dimensions | Example |
| --- | --- | --- | --- |
| `euler` | [Compressible Euler](docs/guide.md#compressible-flow) | 2D, 3D | [Mach 3 cylinder](examples/cylinder_mach3.yaml) |
| `feos` | [Equilibrium tin ablation with laser and radiation transport](docs/tin_feos.md) | 2D | [6 mJ tin droplet](examples/tin_feos_6mJ_2d.yaml) |
| `navier_stokes` | [Viscous compressible flow](docs/guide.md#viscous-flow) | 2D, 3D | [Lid-driven cavity](examples/cavity_re1000.yaml) · [Viscous cylinder](examples/cylinder_ns_mach3.yaml) |
| `two_phase` | [Conservative level set](docs/two_phase.md) | 2D, 3D | [Droplet transport](examples/two_phase_droplet_2d.yaml) |
| `sharp_interface` | [Ghost fluid method](docs/sharp_interface.md) | 2D | [Oscillating drop](examples/oscillating_drop_sharp_2d.yaml) |
| `sharp_cut_cell` | [Compressible two-material cut cells](docs/sharp_cut_cell.md) | Cartesian 2D, 3D | [Mach 2 shock and water drop](examples/shock_droplet_cut_2d.yaml) · [Moving sphere](examples/moving_cut_drop_3d.yaml) |
| `ins_vof` | [Incompressible geometric VOF](docs/ins_vof/README.md) | 3D, CPU MPI or single GPU | [Tin droplet](examples/tin_static_3d.yaml) |

# Laser energy deposition

HeliosK implements a frozen-medium, geometrical-optics Cell-AVG module inspired
by FLASH's EnergyDeposition unit. The source term is inverse bremsstrahlung;
it does **not** implement photoionization, resonance absorption, an ionization
solver, a cold-solid EOS, or a validated solid-ablation model.

## Implemented physics and interfaces

- Explicit SI units and a fixed-ionization, ideal, single-temperature material
  bridge. `rho` is kg/m^3, `p` is Pa, coordinates are m, time is s, and electron
  temperature is K. The input `eos.gamma` is shared with the fluid model.
- Cell-wise linear, positivity-rescaled MC reconstructions of electron number
  density and temperature. Hydro ghosts are exchanged before every material
  reconstruction, including source substeps and midpoint predictions.
- Exact parabolic paths in constant density gradients, stable face intersections
  including returns through the entrance face, and Snell transmission/reflection.
- Two-point Gauss-Legendre optical-depth integration. Coulomb logarithm and charge
  are frozen at the segment entrance, while density and temperature vary along
  the parabola. This is quadrature, **not** an exact integral for arbitrary fields.
- `spitzer_flash` and `quantum_laser` Coulomb-log prescriptions. The latter uses
  the specified classical/quantum lower cutoffs and a laser-frequency upper
  cutoff; neither is a general warm-dense-matter absorption model.
- Piecewise-linear, finite-support Gaussian, and flat-top pulses integrated over
  each source interval. Beam power is normalized over sampled rays; missed,
  escaped, and cutoff powers are accounted for explicitly.
- Cabana AoSoA rays, continuous local block traversal, binary-search adaptive-leaf
  localization, and Cabana Distributor migration/compaction. Empty MPI ranks
  participate in all collectives. Host-staged MPI is the portable default;
  `laser.device_aware_mpi: true` requests direct device migration and requires a
  validated device-aware MPI installation.
- Deterministic line/disk sampling and statistical sampling controlled by
  `laser.random_seed`. Statistical samples change with the hydro step but are
  identical for retries/midpoint evaluations and independent of MPI rank count.
  `square` sampling requires a square ray count and maps a square grid to a disk.
- Lie coupling or symmetric hydro-half/source/hydro-half coupling. The latter
  uses **two** ray solves per source substep for an explicit midpoint material
  prediction. Strang splitting with a first-order frozen explicit source alone
  would not make the complete method second order.
- Heating-limited source subcycling, pulse-knot alignment, and a previous-source
  hydro timestep estimate. The first illuminated step is also protected by
  tracing and retrying before applying an excessive energy increment.
- Critical-density/deposition AMR flags and conservative transfer of deposition
  diagnostics across a mesh change. Material fields are rebuilt from the new
  conservative state; no ray survives between hydro steps or regrids.

The source updates only total energy. It does not add laser radiation pressure
to momentum. `laser.enabled: false` bypasses the laser driver.

## Dimensional conventions

In 3D, pulse powers are W and ray losses are divided by cell volume. In planar
2D, pulse powers are **W/m of omitted depth**, and losses are divided by cell
area. In both cases `laser_depo` is W/m^3. No implicit conversion from W/cm^2
or total circular-beam power is performed. Cartesian 2D is not cylindrical RZ.

The current fixed-ionization SI source can be used with an Euler build, or an
NS build with viscosity disabled. The present NS thermal closure uses R=1;
combining it with dimensional plasma conduction would silently mix units, so
laser + enabled NS transport is rejected. Laser + cut-cell IBM is also rejected:
an immersed rigid solid is not a fluid plasma target with a material EOS.

## Build and run

Use an isolated 2D build so existing Sod/3D or NS binaries retain their settings:

```bash
conda activate hpc
cmake -S . -B build/laser2d -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DHELIOSK_DIM=2 -DHELIOSK_MODEL=euler
cmake --build build/laser2d --target heliosk heliosk_laser_tests --parallel 2
OMP_NUM_THREADS=1 OMP_PROC_BIND=false ./build/laser2d/heliosk_laser_tests '[laser]' --order decl
OMP_NUM_THREADS=1 OMP_PROC_BIND=false mpiexec --output :raw -np 2 \
  ./build/laser2d/heliosk_laser_tests '[laser]' --order decl
OMP_NUM_THREADS=1 OMP_PROC_BIND=spread OMP_PLACES=threads \
  mpiexec --output :raw -np 1 ./build/laser2d/heliosk examples/laser_linear_ramp_2d.yaml
```

Run large jobs and normal development builds on the cluster as specified in
AGENTS.md; the commands above describe the build interface, not permission to
run large calculations on a workstation. The planar fluid-target AMR demo is
`examples/laser_ablation_2d_amr.yaml`. It is a pre-ionized, ideal-gas demonstration
with limited duration, not a quantitative prediction of cold-solid ablation.

`examples/laser_droplet_2d.yaml` adds a pressure-balanced circular tin-density
fluid target with YAML-controlled radius, center, interface width, density,
ambient density and core reference temperature. See [the droplet guide](laser_droplet.md).
It uses the same fixed-ionization ideal-plasma model; it does not add a liquid
EOS, phase change or surface tension. In Cartesian 2D its circle represents an
extruded target, not the mass or optical geometry of a finite 3D sphere.

## Outputs

Silo snapshots include `laser_depo`, `laser_energy_density`, `ne`, `Te`, and
`ne_over_nc`. The last uses the **first configured beam's** critical density;
each ray still uses its own wavelength for tracing/absorption. The source fields
are interval averages over the preceding laser step; they are zero initially.
`laser_energy_density` is a steady-ray residence-energy diagnostic in J/m^3:
segment contributions approximate integral(P dt)/V using an effective segment
attenuation. It is not a separately evolved radiation energy and is not the
deposited heat. In particular, integral(P |v| dt/c)/V would give a different
diagnostic near the critical surface and is not used here.

`diagnostics.summary_csv` records globally reduced input, deposited, escaped,
cutoff and missed powers. Multiply by its `dt` column to obtain energy (energy
per depth in 2D). The driver checks relative power balance with a 1e-9 failure
threshold; tests check tighter tolerances on simple media. These are numerical
checks, not blanket accuracy guarantees for physical predictions.

`write_ray_paths_every: N` writes per-step, per-rank CSVs of the first 64 ray IDs.
Points from a migrating ray can occur in more than one rank's file. Repeated
source substeps are identified by the source-time column. Path output is capped
by `max_path_points` **per launch**; it is a sampled diagnostic, not every ray.

## Validation and current limits

The measured CPU build/MPI matrix and end-to-end checks are recorded in
[laser_validation.md](laser_validation.md).

Tests exercise SI constants/collision rates, pulse energy, stable turning roots,
Snell reflection, vacuum and uniform-medium propagation on uniform/AMR meshes,
single/multiple MPI ranks, heating energy accounting, manufactured density
ramps/quadratic wells, and complete solver/Silo integration. These tests are
small and deterministic. CUDA cannot currently be certified because repository
issue #9 blocks the baseline CUDA build; this change does not fix that issue.

Only `scheme: cell_avg`, `plasma.model: ideal_1t`, and explicit SI inputs are
implemented. Unsupported CIPPRT/CIRK or tabulated/2T/3T modes are rejected.
RZ geometry, temperature-dependent ionization, Langdon corrections, electron
heat conduction, two-temperature exchange, and higher-order ray interpolation
remain separate physical extensions. The source design's phase-4 items are
not represented as completed work.

Reference: [FLASH EnergyDeposition](https://flash.rochester.edu/site/flashcode/user_support/flash_ug_devel/node122.html),
especially the Cell-AVG ray and inverse-bremsstrahlung equations. Simply replacing
epsilon_0 by 1/(4 pi) is not a complete SI-to-CGS conversion: densities, lengths,
charges, powers and EOS quantities must all use a consistent unit system.

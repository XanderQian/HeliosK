# Laser energy deposition

HeliosK implements a frozen-medium, geometrical-optics Cell-AVG module inspired
by FLASH's EnergyDeposition unit. Plasma heating uses inverse bremsstrahlung;
the 2D two-phase model can additionally use reference Fresnel surface heating.
There is no photoionization, non-equilibrium ionization kinetics, cold-solid
EOS or validated solid-ablation model.

## Shared incident light

[`LaserSource`](../src/laser/laser_source.hpp) defines pulses, beams and ray
sampling for both flow solvers. The shared input parser and beam generator
use the same pulse integral and launch geometry. In planar 2D the power and
energy are per metre of omitted depth.

For compressible flow, [`LaserConfig`](../src/laser/laser_config.hpp) adds
material and transport settings. `EnergyDeposition` adds absorbed power to
the energy equation. The 3D geometric VOF solver uses the same incident rays
to compute an [initial pressure impulse](ins_vof/laser.md) on a sphere.
The 2D sharp-interface solver rejects laser coupling.

## Implemented physics and interfaces

- Explicit SI units and a single-temperature material bridge (fixed-ionization
  ideal gas for legacy single-material models; per-phase LTE/neutral/fixed charge
  for two-phase models). `rho` is kg/m^3, `p` is Pa, coordinates are m, time is s, and electron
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

| Geometry | Pulse power | Measure used to distribute ray losses |
| --- | --- | --- |
| Cartesian 3D | W | Cell volume |
| Cartesian 2D | W/m of omitted depth | Cell area |
| [Axisymmetric 2D](axisymmetric.md) | W for the circular beam | Full ring volume |

All modes report `laser_depo` in W/m³. The [coaxial beam example](../examples/axisymmetric_laser.yaml)
uses equal-area annuli. Its 3 W pulse lasts 30 ps and delivers 90 pJ.

The current fixed-ionization SI source can be used with an Euler build, or an
NS build with viscosity disabled. The present NS thermal closure uses R=1;
combining it with dimensional plasma conduction would silently mix units, so
laser + enabled NS transport is rejected. Laser + cut-cell IBM is also rejected:
an immersed rigid solid is not a fluid plasma target with a material EOS.

A `HELIOSK_MODEL=two_phase` build instead obtains electron density, effective
charge and electron-weighted temperature from the two configured phase masses
and EOS parameters; `heat_capacity`, `atomic_mass_A` and an ionization prescription
must be explicit for both materials. Tin now uses `ionization_model: thomas_fermi`
and `atomic_number: 50`; neutral argon uses `ionization_model: neutral`.
The geometry is the conservative Level Set
indicator and each material has its own thermodynamic closure. See the README's
two-material section and `examples/two_phase_laser_2d.yaml`. This remains an
approximate mean-charge closure. `laser.metal_optics: {model: fresnel, ...}`
separately supplies reference metal surface absorption; no evaporation model
or ionization potential energy is added to the EOS.

The tin example also enables `multiphase.compressible_volume_fraction: true`.
Its Kapila volume-fraction source accounts for different liquid/gas
compressibilities under a common pressure, with Wood equilibrium acoustics.
The greater of frozen-indicator and equilibrium speeds bounds the numerical
flux and timestep. The passive-indicator
option (`false`) remains available for earlier transport tests; it generated
negative mixed-cell pressure near 6.7 ns in this heated stiff-tin example,
including at one tenth of the original CFL and without surface tension.

The two-material 2D example enables constant surface tension with
`multiphase.surface_tension: 0.55` (N/m, demonstration value). The planar
initial pressure jump is `sigma/R`; the configured droplet pressure is the
ambient gas pressure. Curvature, matched face pressures and the CSF momentum
and energy sources act during each hydrodynamic RK stage. The capillary
timestep safety factor is `multiphase.capillary_cfl: 0.25`. This extension
supports uniform and adaptive Cartesian 2D meshes. Capillary face pressure
and curvature share the hydrodynamic coarse/fine synchronization before the
cell force is assembled. See the README for the
ALPACA references and the distinction from its sharp-interface formulation.
The example now adapts only the laser parameters of
[Qian et al., section 5.4](https://arxiv.org/html/2601.07486v1#S5.SS4):
1064 nm, temporal FWHM 10 ns, spot FWHM diameter 115 um, and 7 mJ in 3D.
The locally chosen Gaussian time envelope peaks at 16.986436 ns and ends at
33.972872 ns (plus/minus four sigma support). The existing 16 um domain
is evolved to 40 ns, with a 200000-step safety limit and output every 100
steps plus the initial/final states. The submission script requests a one-hour
PBS walltime; the physical stop time and scheduler walltime are independent.
The domain receives a cropped center-plane beam section, with integrated energy
7.440790 J/m and peak line power 6.990598e8 W/m. The README derives this 3D
energy to 2D intensity conversion. The 3 um target radius and mesh remain those
of the demonstration; no initial plasma layer is prescribed. Material inputs
now describe a 6980 kg/m^3, 593 K liquid-tin reference state in atmospheric,
300 K neutral argon. Gamma and pressure offset are jointly fitted to temperature
and sound speed in this code's EOS; see the README for the equations.

With `metal_optics` enabled, only gas-phase electrons enter the external
plasma ray propagation. The first cell with `alpha>=0.5` absorbs the Fresnel
fraction, and reflection is counted in `escaped_power`; reflected paths and
secondary reflections are not propagated. Reference `n=3.92`, `k=8.65` near
1064 nm give about 15.8% local normal absorptance and a 9.8 nm intensity skin
depth. Surface heat is averaged over the intercepted cell, so that skin is
not spatially resolved. Optical constants are held fixed during heating.
This mode supports uniform/AMR 2D two-phase isolated convex targets. Incidence
uses the logit-distance normal on each leaf and deposits power divided by
that leaf cell's actual volume. Conservative source transfer and leaf/rank
addresses are refreshed after a mesh change. The interface and its geometry
stencil are protected at the finest AMR level when either metal optics or
surface tension is enabled. The example uses a 64x64 root grid, one level of
2x refinement, regridding every 20 steps and 128 transverse rays.
New results are in `output/tin_laser_2d/phase.visit`; older results are preserved.
No evaporation, Marangoni stress or temperature-dependent tension is included.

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

Small builds and focused tests can run locally. Use the cluster for large
builds and simulations. The planar fluid-target AMR demo is
`examples/laser_ablation_2d_amr.yaml`. It is a pre-ionized, ideal-gas demonstration
with limited duration, not a quantitative prediction of cold-solid ablation.

`examples/laser_droplet_2d.yaml` adds a pressure-balanced circular tin-density
fluid target with YAML-controlled radius, center, interface width, density,
ambient density and core reference temperature. See [the droplet guide](laser_droplet.md).
It uses the same fixed-ionization ideal-plasma model; it does not add a liquid
EOS, phase change or surface tension. In Cartesian 2D its circle represents an
extruded target, not the mass or optical geometry of a finite 3D sphere.

## Outputs

Silo snapshots include `laser_depo`, `laser_energy_density`, `ne`, `Te`,
`ne_over_nc` and `Z_eff`. The density ratio uses the **first configured beam's** critical density;
each ray still uses its own wavelength for tracing/absorption. The source fields
are interval averages over the preceding laser step; they are zero initially.
`laser_energy_density` is a steady-ray residence-energy diagnostic in J/m^3:
segment contributions approximate integral(P dt)/V using an effective segment
attenuation. It is not a separately evolved radiation energy and is not the
deposited heat. In particular, integral(P |v| dt/c)/V would give a different
diagnostic near the critical surface and is not used here. Zero-length opaque
surface encounters contribute heat but no radiation residence energy. In metal
mode `ne`, `Te`, `Z_eff` report the full material mean-charge state; liquid
`ne_over_nc=1` must not be interpreted as a resolved plasma critical surface.

`diagnostics.summary_csv` records globally reduced input, deposited, escaped,
cutoff and missed powers. Multiply by its `dt` column to obtain energy (energy
per depth in planar 2D). The driver checks relative power balance with a 1e-9 failure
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
RZ geometry, non-equilibrium ionization, an ionization-aware EOS, Langdon corrections, electron
heat conduction, two-temperature exchange, and higher-order ray interpolation
remain separate physical extensions. The source design's phase-4 items are
not represented as completed work.

Reference: [FLASH EnergyDeposition](https://flash.rochester.edu/site/flashcode/user_support/flash_ug_devel/node122.html),
especially the Cell-AVG ray and inverse-bremsstrahlung equations. Simply replacing
epsilon_0 by 1/(4 pi) is not a complete SI-to-CGS conversion: densities, lengths,
charges, powers and EOS quantities must all use a consistent unit system.

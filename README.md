<p align="center">
  <img src="assets/heliosk-logo.png" alt="HeliosK logo" width="288">
</p>

<h3 align="center">Kokkos-native hydrodynamics with block-based adaptive mesh refinement</h3>

<p align="center">
  <img src="https://img.shields.io/badge/C%2B%2B-20-00599C?logo=c%2B%2B&logoColor=white" alt="C++20">
  <img src="https://img.shields.io/badge/Kokkos-performance%20portable-1f8fff" alt="Kokkos">
  <img src="https://img.shields.io/badge/AMR-octree%20%2F%20quadtree-ff9e45" alt="Block AMR">
  <img src="https://img.shields.io/badge/output-Silo-6c5ce7" alt="Silo output">
</p>

## Overview

HeliosK is a dimension-aware finite-volume hydrodynamics solver built on Kokkos, Cabana, MPI, Silo, and yaml-cpp. It supports compile-time 2D or 3D binaries, structured single-grid simulations, dynamically enabled octree/quadtree block-based adaptive mesh refinement, and cut-cell immersed boundaries for analytic geometries and arbitrary STL surfaces.

## Highlights

- 3D incompressible two-phase flow with geometric PLIC transport, consistent momentum fluxes, surface tension and a composite AMR pressure projection on MPI CPUs
- High-order reconstruction schemes, including WENO and TENO families
- HLL, HLLE, and HLLC Riemann solvers with multiple wave-speed estimates
- Compressible Navier-Stokes physics with constant shear/bulk viscosity, Prandtl-closed heat conduction, moving no-slip walls, and parabolic time-step control
- Explicit Euler and SSPRK3 time integration
- Runtime-selectable block AMR with 2:1 balancing, flux synchronization, and conservative regridding
- Cut-cell immersed boundary method (IBM) with an in-tree bounding volume hierarchy for particle and STL queries, Marching Tetrahedra/Triangles, exact rigid-wall Riemann flux, layer-by-layer solid ghost extrapolation, and GPU-friendly conservative mixing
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

## Level Set

<p align="center">
  <img src="assets/oscillating_drop_0_1s_25fps_density.gif" alt="Density evolution of a two-dimensional liquid drop oscillating under surface tension" width="49%">
  <img src="assets/oscillating_drop_0_1s_25fps_pressure.gif" alt="Pressure evolution of a two-dimensional liquid drop oscillating under surface tension" width="49%">
</p>

Two-dimensional liquid-drop oscillation from *t* = 0 to *t* = 1, with an initial
radius of 0.4, liquid/gas densities of 100/5, and surface tension of 200. An initial
straining velocity deforms the drop, while surface tension drives its shape
oscillations. A signed-distance Level Set tracks the sharp liquid/gas interface,
and a Ghost Fluid Riemann treatment imposes the capillary pressure jump. Left:
density field, showing drop deformation and the liquid/gas interface. Right:
pressure field, showing the accompanying pressure redistribution during the
oscillation.

## Dependencies

A C++20 compiler, CMake ≥ 3.28, Ninja, and an MPI implementation (tested with OpenMPI) are
required; Catch2 3 is needed only for the unit tests. The remaining libraries are built and
installed below `extern_libs/install/` by `scripts/build_extern_libs.sh`:

| Dependency | Version | Purpose |
| --- | --- | --- |
| [Kokkos](https://github.com/kokkos/kokkos) | `develop` | Performance-portable execution backends (Serial/OpenMP host backends; CUDA/HIP for GPU builds) |
| [Cabana](https://github.com/ECP-copa/Cabana) | vendored in-tree | Grid infrastructure, extended with the block-based `AdaptiveMesh` AMR mesh type (forked from upstream `master` at `2e52143b6c06`, tracked under `extern_libs/src/Cabana/`) |
| [Silo](https://github.com/LLNL/Silo) | 4.12.1 | Multiblock PDB output with PMPIO parallel I/O |
| [yaml-cpp](https://github.com/jbeder/yaml-cpp) | 0.9.0 | YAML case configuration |
| [indicators](https://github.com/p-ranav/indicators) | `master` | Terminal progress display |
| [Catch2](https://github.com/catchorg/Catch2) | 3.x | Unit test framework (tests only) |

Optional analysis tooling uses Python 3 with NumPy and Matplotlib (`tools/plot_sod.py`),
and the multiblock Silo plotfiles can be visualized directly with
[VisIt](https://visit-dav.github.io/visit-website/).

## Build

Use the project conda environment and build the external dependencies first.
On an existing checkout, rerun the dependency script once to refresh Cabana's
generated headers and exported CMake targets. The IBM spatial index is part
of HeliosK and needs no separate installation.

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

`HELIOSK_MODEL` selects one solver per build directory. The default is
`euler` in 3D. Choose a matching dimension and input file for each build.

| `HELIOSK_MODEL` | `HELIOSK_DIM` | Flow and interface | Laser coupling |
| --- | --- | --- | --- |
| `euler` | 2, 3 | Compressible inviscid flow | Plasma heating |
| `navier_stokes` | 2, 3 | Compressible viscous flow | Plasma heating |
| `two_phase` | 2, 3 | Compressible conservative Level Set | Plasma heating and optional 2D metal surface absorption |
| `sharp_interface` | 2 | Compressible signed-distance Level Set with Ghost Fluid interface states | Disabled |
| `ins_vof` | 3 | Incompressible geometric VOF with pressure projection on MPI CPUs | Initial surface pressure impulse |

The [sharp-interface solver](docs/sharp_interface.md) uses geometric area
fractions for diagnostics. Its fluid interface is distinct from the cut-cell
IBM used for fixed solid boundaries.

For a 2D Navier-Stokes case with runtime viscosity coefficients, use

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

## Positivity in compressible runs

The solver checks that fluid states are finite and that density and pressure
both exceed `1e-13` in the simulation's units. Two-material runs also check
composition and, for the sharp interface, both phase extensions. These bounds
are acceptance criteria. The solver never adds mass or energy to meet them.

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
If a trial fails, all MPI ranks restart from the last accepted state with
half the time step, up to 12 retries. Laser deposition and its diagnostic
output commit only when the entire step succeeds. Invalid initial conditions
fail immediately.

When a limiter or retry triggers, the run summary reports limited face
evaluations, inconclusive low-order splits and rejected steps. Counts include
repeated evaluations at block boundaries and on discarded attempts. An
inconclusive split means the one-face test could not establish positivity
even for the low-order flux. The full stage check decides whether to retry.
For a failed update, use the reported rank, local block, cell and RK stage
to locate the first invalid state.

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

Both solvers use the same pulse integrals and incident ray sampling. In
the 3D `ins_vof` model, the [surface pressure impulse](docs/ins_vof/laser.md)
sets the initial velocity of a frozen spherical target once, before time
integration. The [tin example](examples/tin_laser_3d.yaml) follows its
post-pulse deformation with geometric VOF and AMR.

For compressible flow, the SI single-temperature laser module provides Cell-AVG
parabolic ray tracing, inverse-bremsstrahlung heating, AMR/MPI ray migration,
source subcycling, and Silo/CSV diagnostics. See [the implementation guide](docs/laser.md)
for supported physics, units, build instructions, tests, and current limitations.
The small 2D optical and fluid-target configurations are
`examples/laser_linear_ramp_2d.yaml` and `examples/laser_ablation_2d_amr.yaml`.
For a laser incident on a circular tin-density fluid target, run
`examples/laser_droplet_2d.yaml`; [the droplet guide](docs/laser_droplet.md)
describes its geometry, configurable SI parameters and ideal-plasma limitations.

## Two-material flow with conservative Level Set

In the `hpc` environment, configure an isolated build with
`HELIOSK_MODEL=two_phase` and the desired `HELIOSK_DIM`. Use the local machine
for small builds and focused tests, and the cluster for larger runs.

```bash
cmake -S . -B build/two_phase2d -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DHELIOSK_DIM=2 -DHELIOSK_MODEL=two_phase
cmake --build build/two_phase2d --target heliosk heliosk_multiphase_tests --parallel 2
OMP_NUM_THREADS=1 OMP_PROC_BIND=false mpiexec -np 2 \
  ./build/two_phase2d/heliosk_multiphase_tests '[multiphase]' --order decl
OMP_NUM_THREADS=1 OMP_PROC_BIND=spread OMP_PLACES=threads mpiexec -np 2 \
  ./build/two_phase2d/heliosk examples/two_phase_droplet_2d.yaml
```

This is a **conservative Level Set**, with regularized liquid indicator
`alpha=1` in liquid, `alpha=0` in gas and interface `alpha=0.5`. It is not a
signed-distance/Ghost Fluid discretization. Initialization uses
`alpha = (1-tanh(distance/(2*interface_width)))/2`. The evolved state contains
total density, momentum, fluid total energy, liquid partial density and `alpha`;
gas partial density is total minus liquid density. Both material masses are
conservative. Fluid total energy has conservative transport plus laser heating
and, when enabled, capillary mechanical work. The compressible indicator satisfies

```
d(alpha)/dt + div(alpha*u) = (alpha+K)*div(u) + div(j)
j = compression_speed * (interface_width*grad(alpha) - alpha*(1-alpha)*n)
n = grad(alpha)/|grad(alpha)|
```

`multiphase.compressible_volume_fraction: true` enables the Kapila phase-volume
response used by the tin laser example. With phase bulk moduli
`B_liquid=gamma_liquid*(p+pinf_liquid)` and `B_gas=gamma_gas*(p+pinf_gas)`,
`K=alpha*(1-alpha)*(B_gas-B_liquid)/((1-alpha)*B_liquid+alpha*B_gas)`.
The matching equilibrium sound speed is Wood's relation,
`rho*c^2=1/(alpha/B_liquid+(1-alpha)/B_gas)`. This lets gas and liquid volumes
respond differently during expansion instead of forcing the stiff liquid's
pressure response onto a mixed cell. Mass and total-energy transport remain
conservative. The HLLC indicator star state includes the same nonconservative
volume response as the cell source. The greater of the frozen-indicator and
equilibrium acoustic speeds bounds the numerical HLLC fan and timestep.
The default `false` retains `K=0` for
existing passive-indicator cases. See the
[MFC equations reference](https://mflowcode.github.io/documentation/equations.html)
for the Allaire/Kapila distinction. This remains a diffuse-interface model.

The nonlinear compression flux has a local Lax-Friedrichs stabilization.
Regularization also transports phase mass, momentum and energy consistently:
liquid mass uses `rho_liquid*j`, gas mass `-rho_gas*j`, momentum
`(rho_liquid-rho_gas)*u*j`, and energy the phase enthalpy-density difference
plus transported kinetic energy. It is not an independent reset or clipping
of the indicator. A spatially uniform pressure/velocity contact is preserved
by these algebraic relations. Interface width is a fixed **physical length**,
not a per-level cell count; resolve it when choosing mesh/AMR levels.

Materials share pressure and velocity. Each has the stiffened-gas EOS
`p=(gamma-1)*rho*e-gamma*pressure_offset`; `pressure_offset=0` gives an ideal
gas. Mechanical pressure equilibrium closes mixture internal energy as

```
rho*e = alpha*(p+gamma_liquid*pinf_liquid)/(gamma_liquid-1)
      + (1-alpha)*(p+gamma_gas*pinf_gas)/(gamma_gas-1)
```

`multiphase.liquid` and `multiphase.gas` configure separate `gamma`,
`pressure_offset`, `heat_capacity` (isochoric, J/kg/K for SI), `atomic_mass_A`
and an ionization prescription. `ionization_model: thomas_fermi` requires
`atomic_number` and evaluates LTE mean charge from intrinsic phase density
and temperature. `neutral` describes a non-ionizing ambient gas; `fixed` with
`ionization_Z` remains available for legacy validation cases. Do not specify
`ionization_Z` with either of the other models.
`multiphase.droplet` sets center, radius, phase
densities, ambient gas pressure and common velocity. These inputs replace the single
`eos`/`droplet` material closure in this build. The numerical baseline uses
piecewise-constant HLLC/Roe wave estimates without low-Mach correction and
SSPRK3. Its spatial accuracy is first order. `compression_speed` is in
velocity units, zero disables regularization, and its advective/diffusive
stability limits are included in the global timestep.

MPI halo exchange, physical boundary fills, conservative AMR state transfer,
coarse/fine flux synchronization and Silo output use the same existing solver
pipeline. AMR indicators include `alpha` as well as density and pressure.
Silo's `level_set` variable is **alpha**, not signed distance; contour 0.5 to
display the interface. `liquid_mass_fraction` is a distinct mass fraction.
Initial/final output and intermediate snapshots retain both quantities.

Examples `two_phase_droplet_2d.yaml` and `two_phase_droplet_3d.yaml` are
dimensionless transport tests at density ratio 1000:1. Their material constants
are numerical validation choices, not calibrated liquid-tin properties.
`two_phase_laser_2d.yaml` now uses a liquid-tin reference state and neutral argon.
For laser runs, both materials must explicitly specify heat capacity, atomic
mass and ionization. Material electron density is the sum of phase contributions;
diagnostics use electron-weighted temperature and collision-weighted charge
`Z_eff = sum(n_e_phase*Z_phase)/sum(n_e_phase)`. A neutral gas contributes no
inverse-bremsstrahlung absorption. Tin uses `atomic_number: 50` and dynamic
Thomas-Fermi charge, rather than a prescribed `ionization_Z: 1`.
The legacy global plasma A/Z do not override phase composition in this build.

For a **Cartesian 2D mesh**, `multiphase.surface_tension` enables a
constant coefficient (N/m in SI); zero retains the transport-only model.
The laser example uses `0.55 N/m` as a demonstration value. Its circle represents an
extruded cylinder, with initial Laplace jump `p_liquid-p_gas = sigma/R`
(about 1.83e5 Pa for R=3 micrometres). Initialization distributes this jump as
`p = p_gas + sigma*alpha/R` through the smooth interface.

Only the laser settings are adapted from Qian et al.,
[A radiation two-phase flow model for simulating plasma-liquid interactions,
section 5.4](https://arxiv.org/html/2601.07486v1#S5.SS4): wavelength 1064 nm,
temporal FWHM 10 ns, focal-spot FWHM diameter 115 micrometres, and circular-beam
energy 7 mJ in 3D. The 3 um radius and planar mesh retain the demonstration
geometry. No prescribed plasma layer is added. This is not a reproduction of
the paper's complete benchmark.

The liquid reference uses density 6980 kg/m^3, temperature 593 K, heat capacity
210 J/kg/K and sound speed 2471 m/s, from the reference state discussed in
section 2.3 of that paper. To satisfy both temperature and sound speed in
HeliosK's specific stiffened-gas closure, the EOS parameters are jointly fitted:
`gamma = (1+sqrt(1+4*c_ref^2/(cv*T_ref)))/2 = 7.5200487803964435` and
`pinf = rho_ref*c_ref^2/gamma-p_ambient = 5.667251563866927e9 Pa`.
These are effective coefficients for this reference state, not the paper's
tabulated gamma/pinf or a tabular EOS valid across vaporization. The ambient
is neutral argon at 101325 Pa and 300 K (density 1.622767 kg/m^3). Tin receives
the additional Laplace pressure described above. Surface tension stays at
0.55 N/m; temperature-dependent tension and gas breakdown are omitted.

Thomas-Fermi follows More (1985), Table IV,
[Pressure ionization, resonances, and the continuity of bound and free states](https://doi.org/10.1016/S0065-2199(08)60145-1).
The fit uses density in g/cm^3 and temperature in eV, including the seventh-power
reduced-temperature term. Logarithmic evaluation bounds mean charge between
zero and nuclear charge. Each phase uses intrinsic density
`partial_density/alpha_phase`, then its electrons are weighted by volume fraction.
This is a semiclassical LTE average-atom approximation; it does not resolve
shell structure, non-equilibrium rates or ionization potential energy in the EOS.
Its nonzero cold-density charge must not be interpreted as a thermal population
of isolated multiply ionized tin atoms. Cold-metal optics uses the separate
measured refractive index below.

Cold liquid tin is handled by `laser.metal_optics`, an opaque Fresnel interface
at `alpha=0.5`. The reference index `n+i*k = 3.92+8.65i` is a liquid-tin
measurement near 1.2 eV (about 1033 nm), adopted as an approximation near
1064 nm. See [Petrakian et al. (1980)](https://doi.org/10.1103/PhysRevB.21.3043)
and [Kurilovich et al. (2016), note 24](https://doi.org/10.1103/PhysRevApplied.6.014018).
Normal incidence gives `R=((n-1)^2+k^2)/((n+1)^2+k^2)=0.8416624` and local
absorptance `1-R=0.1583376`, consistent with the approximate 0.16 cold-surface
absorptance in [Meijer et al. (2022), section 3.3](https://link.springer.com/article/10.1007/s00339-022-05685-9).
It is not a prescribed whole-beam absorbed fraction: incidence angle and
ray/target overlap determine the total deposited power.

Each incident ray stops at its first liquid-dominated cell. Unpolarized s/p
Fresnel reflection uses the indicator normal; absorbed power enters that surface
cell, while reflected power is included in `escaped_power`. This first-order,
isolated-convex-target approximation does not trace secondary reflections. The
approximately 9.8 nm optical skin is unresolved on the 0.5 um mesh, so its heat
source is cell-averaged. Only gas electrons refract/absorb rays outside this
surface: diffuse liquid tails are not treated as a physical plasma corona.
The example's neutral argon has no plasma absorption. Optical constants remain
at reference values during heating, without a hot-plasma opacity transition.

Silo adds `Z_eff` alongside `ne`, `Te` and `ne_over_nc`, reporting the full
material average-atom state. In metal mode this density ratio is a diagnostic,
not the dielectric function at the metal surface; liquid TF electrons do not
define a resolved critical surface. Results now use the fixed directory
`output/tin_laser_2d/phase.visit`, separate from the older dilute-material files
in `output/two_phase_laser_2d`.

A Gaussian temporal envelope is selected for this example, truncated at
plus/minus four standard deviations and normalized over that support. Its
standard deviation is 4.246609 ns, peak time 16.986436 ns, and end time
33.972872 ns. The time origin and truncation are local numerical choices.
The example stops at 40 ns, allowing approximately 6 ns of evolution after
the pulse. Its safety limit is 200000 steps, with Silo output every 100 steps
plus the initial/final states. Check the final logged time in case the step
or PBS walltime limit is reached first. `scripts/run.sh` requests one hour.
The spatial profile is `exp(-(y/decay)^2)`, with
`decay = 115 um/(2*sqrt(ln(2))) = 69.064539 um`; 115 um is a **diameter**.

The existing 16 um transverse domain samples only the central part of this
larger beam. To match its center-plane intensity, let the circular 3D fluence
be `F(y,z) = E3/(pi*decay^2)*exp(-(y^2+z^2)/decay^2)`. The complete 2D line
energy is `E2 = E3/(sqrt(pi)*decay) = 57.183139 J/m`. The simulated window
`y-center_y in [-8,8] um` receives `E2*erf(8 um/decay) = 7.440790 J/m`.
Accordingly, YAML `peak_power` is `6.990597861911998e8 W/m`, normalized over
that window and the finite pulse support. This does not inject the full beam
energy into the small domain or interpret 7 mJ as J/m. The local peak intensity
is approximately `4.3887e13 W/m^2`. Equal lens/target apertures approximate a
locally collimated beam; diffraction is not modeled.

Geometry recovers `phi = interface_width*log((1-alpha)/alpha)` without changing
the transported indicator. Centered derivatives give local curvature; the
parallel-level correction `kappa_interface = kappa_local/(1-phi*kappa_local)`
maps it to the interface and a grid-scale bound limits unresolved curvature.
The outward normal uses phi negative in liquid, so a circle has positive
`kappa_interface = 1/R`. Momentum receives the inward CSF force
`sigma*kappa_interface*grad(alpha)` and fluid energy receives `u dot force`.
The HLLC face states subtract the capillary pressure difference before the
Riemann solve, using the same face curvature and alpha jump as the force.
For constant curvature and a resolved Laplace pressure profile, this balances
the discrete pressure gradient and capillary source. If either reconstructed
pressure is nonpositive, the original positive-pressure states are retained.
Capillary face pressure and `sigma*kappa` are area-restricted together with
the hydrodynamic face flux at coarse/fine boundaries. The CSF source uses
these synchronized faces as
`div(sigma*kappa*alpha_face)-alpha*div(sigma*kappa)`, so the coarse-cell force
uses the same face data as its pressure gradient. Curvature errors can still
produce parasitic currents; this is not an exact
static-circle equilibrium on an arbitrary grid.

The explicit timestep is the minimum of the acoustic/regularization limit and
`min_cells(capillary_cfl*sqrt(rho*h^3/(8*pi*sigma)))`, reduced across all cells and
MPI ranks. `multiphase.capillary_cfl` defaults to 0.25 and must be in (0,1].
The local `h` is the smallest cell dimension at that cell's refinement level.
Nonzero surface tension is currently rejected with 3D or cut-cell IBM.
Surface energy is not a separate evolved
variable, so exact discrete conservation of fluid-plus-interface energy is
not claimed.

The 2D tin laser example enables AMR with a 64x64 root grid, 8x8-cell blocks,
`max_level: 1` and `regrid_interval: 20`. The root spacing is 0.25 um and the
finest spacing 0.125 um. Both `enable: true` and a positive `max_level` are
required for refinement. When surface tension or metal optics is active,
blocks intersecting the alpha=0.05--0.95 band (including two ghost layers)
are refined to the maximum level and protected from automatic coarsening.
Density/pressure/indicator Lohner flags and the configured safety zone still
apply elsewhere. Initial refinement samples the initial condition on the
new hierarchy; later regrids transfer the conservative state. Contour Silo's
`amr_level` field to distinguish refinement from the uniform block tiling.
Metal rays use each leaf's spacing/volume and the distance-field normal;
the example's 128 rays resolve the finest transverse cell spacing. Deposited
power is conservatively carried across mesh changes.
With this small domain and broad interface/refinement region, many snapshots
are entirely level 1; the verified run has 238--256 blocks. These settings
exercise AMR but provide limited cell savings. In the validated run, step
5200 contains both levels. Use `phase.visit` to select the current run's frames;
the directory can also retain unreferenced files from older runs.

The method reference is Hoppe et al.,
[ALPACA — a level-set based sharp-interface multiresolution solver for conservation laws](https://doi.org/10.1016/j.cpc.2021.108246),
especially the capillary stress balance (Eq. 25) and explicit time limits
(Eqs. 43–44). The authors' [open-source implementation](https://github.com/tumaer/ALPACA/tree/57702b500b711d716d6f7eae8a1127eb4dd06274/src)
also informed the parallel-level curvature correction and grid-scale bound
(`levelset/geometry/geometry_calculator.cpp`), pressure-jump treatment
(`interface_interaction/interface_states/capillary_pressure_calculator.cpp`,
`interface_interaction/interface_riemann_solver/linearized_interface_riemann_solver.cpp`)
and capillary time scale (`modular_algorithm_assembler.cpp`). HeliosK retains
its smooth conservative indicator and single mixture state: it does **not**
implement ALPACA's signed-distance advection/reinitialization, separate phase
states, cut-cell exchange, ghost-fluid extrapolation or multiresolution scheme.

This baseline has no evaporation/condensation, latent heat, viscosity,
heat conduction, cavitation or temperature-dependent condensed-matter optics.
Phase change, thermal no-slip walls and cut-cell IBM are explicitly rejected.
It therefore supports two-material hydrodynamics and
the mean-charge and reference-surface laser source, but does not establish quantitative
laser ablation of liquid tin. In particular, the laser source still adds only
total energy; there is no separate phase-energy or ionization evolution.

The earlier **zero-surface-tension** CPU validation on 2026-12-09 used the
cluster's `hpc` environment (GCC 15.3,
OpenMPI 5.0.11, Kokkos Serial/OpenMP). The ten multiphase cases passed in 2D
at one/two/four MPI ranks and in 3D at one/two ranks. The default two-phase
build and all 13 CTest entries passed in both dimensions. Checks include
1000:1 density-ratio translation and mesh refinement error, stationary pressure
equilibrium, interface sharpening, conservative AMR transfer/evolution,
laser energy accounting, empty MPI ranks and Silo interface fields.
The 2D/3D transport examples reached their configured stop times (0.3/0.1),
and the SI laser example reached 1 ps with a power-audit residual of 1.5e-16.
The later surface-tension case was compiled and run by the user to 5 ps on
the cluster; a later dilute-material run reached 40 ns. On 2026-12-10, an isolated
cluster build of the updated tin-material code passed all 22 multiphase cases
with one and two MPI processes. New checks include TF charge limits and phase
density, Fresnel reflectance, surface-localized power, energy conservation,
reference pulse conversion, a 5 ps leading-tail check and 100 ps of peak-intensity
surface heating. The updated full 40 ns material case has not been run; these
checks do not establish quantitative ablation or grid convergence. Detailed
verification is recorded in [laser_validation.md](docs/laser_validation.md).
The existing NS/laser suite also passed. IBM regression meshes use at least
eight cells per refinable block axis for the four ghost layers of WENO7.

## Oscillating drop (2D)

The sharp-interface version is selected with `bash scripts/run.sh --sharp-drop`.
It submits four MPI ranks on a uniform 128 by 128 grid by default. Enable
`amr.enable` in its YAML for one refinement level (256 by 256 finest resolution).
Logs are in `Log/`; default results are in
`output/oscillating_drop_sharp_2d_noamr_4core/` (the AMR mode uses `amr_4core`). It uses a signed-distance zero
contour, separate material states and an
interfacial Riemann Ghost Fluid treatment of surface tension. See
[sharp-interface scope and limitations](docs/sharp_interface.md).

The diffuse-interface ALPACA quarter-drop comparison uses the conservative Level Set and
surface-tension model without a laser. From the local checkout, submit it with
`bash scripts/run.sh --oscillating-drop`. It runs to t=1 on a 128 by 128 mesh,
outputs every 0.01 time units, and writes liquid-mass and period diagnostics.
See [the setup and comparison limits](docs/oscillating_drop.md) for the matched
liquid EOS, expected periods and result paths.

## Test

```bash
ctest --preset release
```

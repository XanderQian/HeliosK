# Compressible two-phase flow

The `two_phase` model transports two materials with a shared pressure and
velocity. A smooth liquid indicator `alpha` tracks the interface. It ranges
from zero in gas to one in liquid. In VisIt, plot the 0.5 contour of
`level_set` for the interface and `liquid_mass_fraction` for the mass fraction.

For a signed-distance field and separate phase states, see the
[sharp-interface model](sharp_interface.md). For an incompressible pressure
projection, see [geometric VOF](ins_vof/README.md).

For a sphere on the rotation axis, use the [axisymmetric drop](../examples/axisymmetric_drop.yaml).
Both coordinate systems support [restart](restart.md).

## Run a droplet case

After [building the dependencies](guide.md#cpu-build), run the 2D transport
test on two MPI ranks.

```bash
conda activate hpc
cmake --preset release -B build/two_phase2d \
  -DKokkos_DIR="$PWD/extern_libs/install/kokkos/lib/cmake/Kokkos" \
  -DHELIOSK_MODEL=two_phase -DHELIOSK_DIM=2
cmake --build build/two_phase2d --parallel 2 --target heliosk heliosk_multiphase_tests
OMP_NUM_THREADS=1 OMP_PROC_BIND=false mpiexec -np 2 \
  ./build/two_phase2d/heliosk_multiphase_tests '[multiphase]' --order decl
OMP_NUM_THREADS=1 mpiexec -np 2 \
  ./build/two_phase2d/heliosk examples/two_phase_droplet_2d.yaml
```

| Input | Purpose |
| --- | --- |
| [2D droplet](../examples/two_phase_droplet_2d.yaml) | Dimensionless advection at a 1000:1 density ratio |
| [3D droplet](../examples/two_phase_droplet_3d.yaml) | Same transport problem with `HELIOSK_DIM=3` |
| [Oscillating drop](../examples/oscillating_drop_2d.yaml) | [Capillary period and liquid mass](oscillating_drop.md) |
| [Tin target](../examples/two_phase_laser_2d.yaml) | Planar laser heating in neutral argon with surface tension and AMR |

## Face reconstruction

`HELIOSK_TWO_PHASE_RECONSTRUCTION` selects the hydro reconstruction at build
time in both 2D and 3D. The default `Weno1` uses piecewise-constant states.
To run the droplet with WENO5-Z, reconfigure the build above and rebuild.

```bash
cmake -S . -B build/two_phase2d -DHELIOSK_TWO_PHASE_RECONSTRUCTION=Weno5Z
cmake --build build/two_phase2d --parallel 2 --target heliosk heliosk_multiphase_tests
```

| Ghost layers per side | Supported values |
| --- | --- |
| 2 | `Weno1`, `Linear`, `Upwind3`, `Weno3JS`, `Weno3Z`, `Weno3N`, `Weno3FP` |
| 3 | `Upwind5`, `Weno5JS`, `Weno5Z`, `Weno6CU`, `Weno6CUM1`, `Weno6CUM2`, `Teno5`, `Teno5A`, `Teno6`, `Teno6A` |
| 4 | `Weno7JS`, `Weno7Z` |
| 5 | `Weno9JS` |

The solver reserves at least two ghost layers for interface geometry.
On each refined axis, `amr.block_cells` must divide the root cell count,
be even and span at least twice the halo width. With `Weno9JS`, change the
tin target's `block_cells` to `[16, 16]`.

The solver reconstructs density, velocity, pressure, liquid mass fraction
and `alpha` from the first step. If a face state is inadmissible, a single
factor contracts all its components towards the adjacent cell state to keep
density positive, both fractions in [0, 1] and the
[pressure criterion](#pressure-admissibility) satisfied. HLLC uses the
resulting states with Roe wave estimates and no low-Mach correction. The
Kapila response in the HLLC star state uses the upwind face composition
and pressure. SSPRK3 advances the solution in time.

## Conservative level set

The state contains total density, momentum, total fluid energy, liquid
partial density and `alpha`. Gas partial density follows by subtraction.
Both material masses have conservative transport. Laser heating and
capillary work enter the energy equation when enabled.

The initial profile is `alpha = (1 - tanh(distance / (2 * interface_width))) / 2`.
Resolve `interface_width` as a physical length on the mesh. The indicator
equation and its regularization flux are

```text
d(alpha)/dt + div(alpha*u) = (alpha+K)*div(u) + div(j)
j = compression_speed * (interface_width*grad(alpha) - alpha*(1-alpha)*n)
n = grad(alpha)/|grad(alpha)|
```

The default volume response is `K=0`. Set
`multiphase.compressible_volume_fraction: true` to allow different phase
volumes to respond to expansion. The tin target uses this Kapila model.
For phase bulk moduli `B_i = gamma_i * (p + pinf_i)`, the response and
equilibrium sound speed follow

```text
K = alpha*(1-alpha)*(B_gas-B_liquid) / ((1-alpha)*B_liquid + alpha*B_gas)
rho*c^2 = 1 / (alpha/B_liquid + (1-alpha)/B_gas)
```

The second expression is Wood's relation. The HLLC indicator star state
uses the same volume response as the cell source. The larger of the frozen
and equilibrium sound speeds bounds the HLLC fan and time step. See the
[MFC equation reference](https://mflowcode.github.io/documentation/equations.html)
for the Allaire and Kapila formulations.

The compression flux uses local Lax–Friedrichs stabilization. For a flux
`j`, the liquid and gas mass fluxes are `rho_liquid*j` and `-rho_gas*j`.
Momentum transport uses `(rho_liquid-rho_gas)*u*j`. Energy transport uses
the phase enthalpy-density difference and transported kinetic energy.
These terms preserve a contact with uniform pressure and velocity.
Set `compression_speed` in velocity units, or use zero to disable
regularization. The time step includes its advective and diffusive limits.

Regularization uses differences between adjacent cell averages. This keeps
the diffusive flux active when the two reconstructed traces agree. The
selected reconstruction order applies to convective face states. Interface
geometry, regularization and AMR transfers retain their own discretizations.

## Material properties

Both phases use a stiffened-gas equation of state. A zero pressure offset
gives an ideal gas. Pressure equilibrium closes the internal energy.

```text
p = (gamma-1)*rho*e - gamma*pressure_offset
rho*e = alpha*(p+gamma_liquid*pinf_liquid)/(gamma_liquid-1)
      + (1-alpha)*(p+gamma_gas*pinf_gas)/(gamma_gas-1)
```

Configure each phase under `multiphase.liquid` or `multiphase.gas`.
Set the center, radius, phase densities, ambient pressure and common
velocity in `multiphase.droplet`. Laser cases require an explicit
`heat_capacity` at constant volume, `atomic_mass_A` and ionization model
for both phases. Phase settings take precedence over global plasma settings.

| `ionization_model` | Parameter | Behavior |
| --- | --- | --- |
| `thomas_fermi` | `atomic_number` | LTE mean charge from intrinsic density and temperature |
| `neutral` | None | No free electrons or inverse-bremsstrahlung absorption |
| `fixed` | `ionization_Z` | Prescribed charge for reference cases |

### Pressure admissibility

With `compressible_volume_fraction: false` (Allaire, the default), write the
internal energy density as `rho*e = A*p + B`. The frozen sound speed and
pressure test use the same mixture offset.

```text
A = alpha/(gamma_liquid-1) + (1-alpha)/(gamma_gas-1)
B = alpha*gamma_liquid*pinf_liquid/(gamma_liquid-1)
  + (1-alpha)*gamma_gas*pinf_gas/(gamma_gas-1)
pinf_mix = B/(A+1)
rho*c^2 = (1+1/A)*(p+pinf_mix)
p+pinf_mix > 1e-13
```

A pure liquid with a 600 MPa offset can sustain negative pressure above
−600 MPa. A pure ideal gas has zero offset and requires positive pressure.
The saved field `p` is the physical pressure. With
`compressible_volume_fraction: true` (Kapila), the solver retains
`p > 1e-13` because the volume response and Wood sound speed use the
individual phase bulk moduli.

The same test applies to fixed boundary states, AMR prolongation, capillary
pressure corrections, flux contributions and SSPRK3 stages. The face limiter
evaluates pressure and volume fraction at the same point along the segment
towards the cell average. It recomputes the offset at each trial composition.
No pressure clipping or time-step retries are used.

The shared flux limiter reserves 64 machine epsilons inside the mass and
volume fraction tolerances for roundoff when summing the face contributions.
A fraction already in that margin may stay unchanged or move inward.
The final cell checks retain the original tolerances of `1e-10` for relative
partial mass and `1e-12` for volume fraction.

The frozen criterion checks mixture acoustics. Laser ionization also requires
`p+pinf_i > 0` for every phase with positive mass and volume, since those
phases supply individual temperatures. A mixed cell can therefore be valid
for hydrodynamics and fail the laser temperature check. This model does not
describe cavitation.

## Surface tension in 2D

On Cartesian meshes, `multiphase.surface_tension` sets a constant coefficient
in N/m for SI runs. Zero disables the capillary force. For a circle of radius
`R`, initialization distributes the Laplace jump as
`p = p_gas + sigma*alpha/R`. Nonzero surface tension requires two dimensions.

The geometry calculation reconstructs
`phi = interface_width*log((1-alpha)/alpha)` from the transported indicator.
Centered differences give local curvature. The parallel-level correction
`kappa_interface = kappa_local/(1-phi*kappa_local)` maps it to the interface
with a grid-scale bound. The outward normal has negative `phi` in liquid,
so a circle has positive curvature `1/R`. In [axisymmetric flow](axisymmetric.md)
the azimuthal contribution is corrected separately. A sphere then has
curvature `2/R` and initial pressure `p_gas + 2*sigma*alpha/R`.

Momentum receives the continuum surface force
`sigma*kappa_interface*grad(alpha)`. Its dot product with velocity enters
the energy equation. Before interpolation, the solver shifts each stencil
pressure by `sigma*kappa_face*(alpha_mid-alpha)`, where `alpha_mid` is the
mean of the two adjacent indicators. This cancels the Laplace jump for
constant curvature. If either adjacent pressure would fall below the
admissibility threshold, the stencil keeps its original pressures.
At coarse/fine boundaries the solver area-averages capillary face pressure
and `sigma*kappa` alongside the hydrodynamic fluxes. The discrete force uses
`div(sigma*kappa*alpha_face) - alpha*div(sigma*kappa)` with those synchronized
faces. Curvature errors can still drive parasitic currents.

The acoustic and regularization limits are combined with the global minimum
of `capillary_cfl*sqrt(rho*h^3/(8*pi*sigma))`, where `h` is the smallest
local cell width. The default `multiphase.capillary_cfl` is 0.25, with
allowed values in (0, 1]. The model evolves fluid energy only, so exact
conservation of combined fluid and surface energy is outside its scope.

The curvature treatment, pressure jump and explicit stability limit draw on
[Hoppe et al., Eqs. 25 and 43–44](https://doi.org/10.1016/j.cpc.2021.108246)
and the [ALPACA implementation](https://github.com/tumaer/ALPACA/tree/57702b500b711d716d6f7eae8a1127eb4dd06274/src).
The `two_phase` solver uses a single mixture state throughout.

## Tin target and laser heating

The [tin case](../examples/two_phase_laser_2d.yaml) represents an extruded
cylinder of radius 3 µm in neutral argon. The 0.55 N/m surface tension adds
about 1.83 × 10⁵ Pa to the liquid pressure. Heating begins without a prescribed
plasma layer. The setup uses the laser parameters from
[Qian et al., section 5.4](https://arxiv.org/html/2601.07486v1#S5.SS4)
and the liquid reference state discussed in section 2.3. The planar geometry
and material closure are specific to this example.

### Reference state

| Property | Value |
| --- | --- |
| Liquid density | 6980 kg/m³ |
| Temperature | 593 K |
| Isochoric heat capacity | 210 J/(kg K) |
| Sound speed | 2471 m/s |
| Argon | 101325 Pa, 300 K, 1.622767 kg/m³ |

Fitting the stiffened-gas coefficients at this state gives

```text
gamma = (1+sqrt(1+4*c_ref^2/(cv*T_ref)))/2 = 7.5200487803964435
pinf  = rho_ref*c_ref^2/gamma-p_ambient    = 5.667251563866927e9 Pa
```

These local coefficients have limited validity outside the reference state.
The model omits phase change, latent heat, cavitation, viscosity, heat
conduction, gas breakdown and changes in optical constants with temperature.
It also excludes thermal no-slip walls and cut-cell immersed boundaries.
Heating adds total energy only. This limits interpretation of quantitative
ablation and vaporization.

### Mean charge and optical absorption

Tin uses `atomic_number: 50` with the Thomas–Fermi fit from
[More (1985), Table IV](https://doi.org/10.1016/S0065-2199(08)60145-1).
The fit takes density in g/cm³ and temperature in eV, includes the seventh
power of reduced temperature and bounds the mean charge between zero and
the nuclear charge. Each phase uses its intrinsic density, then contributes
electrons in proportion to its volume fraction. This LTE approximation
omits shell structure, rate kinetics and ionization potential energy. A
nonzero cold-density charge includes dense-matter effects.

The `laser.metal_optics` model uses an opaque Fresnel interface at `alpha=0.5`.
The complex index `3.92+8.65i` measured near 1033 nm approximates cold tin at
1064 nm. See [Petrakian et al.](https://doi.org/10.1103/PhysRevB.21.3043) and
[Kurilovich et al., note 24](https://doi.org/10.1103/PhysRevApplied.6.014018).
At normal incidence, `R=((n-1)^2+k^2)/((n+1)^2+k^2)=0.8416624`. The local
absorptance of 0.1583376 agrees with the approximate 0.16 reported by
[Meijer et al., section 3.3](https://link.springer.com/article/10.1007/s00339-022-05685-9).
Beam overlap and incidence angle determine the total absorbed power.

Rays stop at the first liquid-dominated cell. Unpolarized Fresnel reflection
uses the local surface normal. Absorbed energy heats that cell, while reflected
power contributes to `escaped_power`. This first-order approximation assumes
an isolated convex target and omits secondary reflections. The 9.8 nm optical
skin is unresolved, so heating is cell-averaged. Only gas electrons contribute
to refraction and absorption outside the surface.

Silo reports `ne`, `Te`, `ne_over_nc` and
`Z_eff = sum(n_e_phase*Z_phase)/sum(n_e_phase)`. The temperature uses
electron weighting. In metal mode, the density ratio describes the full
material charge state. The Fresnel boundary determines the optical response.

### Pulse normalization

The Gaussian pulse has a 10 ns temporal FWHM and a 115 µm spot FWHM diameter.
It is truncated at four standard deviations on each side of the peak and
renormalized. The standard deviation is 4.246609 ns, the peak time is
16.986436 ns and the pulse ends at 33.972872 ns.

The circular 3D beam carries 7 mJ. The 2D domain covers a 16 µm strip across
its center. Matching the center-plane intensity gives

```text
decay  = 115 µm / (2*sqrt(ln(2))) = 69.064539 µm
F(y,z) = E3/(pi*decay^2) * exp(-(y^2+z^2)/decay^2)
E2     = E3/(sqrt(pi)*decay) = 57.183139 J/m
window = E2*erf(8 µm/decay) = 7.440790 J/m
```

For this window and pulse support, the YAML `peak_power` is
`6.990597861911998e8 W/m`. The local peak intensity is about
4.3887 × 10¹³ W/m². Equal lens and target apertures approximate a collimated
beam and diffraction is neglected.

### Refinement and output

The 64 × 64 root grid uses 8 × 8 blocks with `amr.enable: true`,
`max_level: 1` and `regrid_interval: 20`. Refinement reduces the cell width
from 0.25 µm to 0.125 µm. When surface tension or metal optics is active,
blocks intersecting the 0.05–0.95 indicator band, including their full halo,
remain at maximum refinement. Elsewhere, density, pressure and indicator
estimates drive refinement. Initial refinement resamples the initial data.
Subsequent regrids transfer conserved states and deposited power.

The 128 incident rays sample the finest transverse resolution. Each ray
uses local leaf spacing, volume and the distance-field normal. The broad
refinement region covers much of this small domain. The reference run used
238–256 blocks and showed both levels at step 5200. Plot `amr_level` to
inspect the mesh.

Open `output/tin_laser_2d/phase.visit` to load the current series. Output
includes the initial and final states and every 100th step. Check the final
logged time against the 40 ns target because the 200,000-step limit or job
wall time may end the run first.

## Verification

The December 2026 CPU tests covered 1000:1 density-ratio advection in 2D
and 3D, pressure equilibrium, interface sharpening, conservative AMR transfer,
empty MPI ranks and Silo output. Material tests checked phase density,
Thomas–Fermi bounds, surface absorption, energy balance and pulse conversion.
The [laser validation record](laser_validation.md) distinguishes short
heating checks from full-pulse runs and documents their limitations.

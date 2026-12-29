# Laser ablation of a tin droplet

The [axisymmetric example](../examples/tin_feos_6mJ_2d.yaml) models a 50 µm
tin sphere illuminated by an unpolarized 1064 nm beam. It follows the setup
in Min et al., *Comput. Phys. Commun.* **302**, 109242 (2024), §5.2, with
a dilute tin background in place of hydrogen. The initial liquid has a
density of 6900 kg/m³ and a temperature of 505 K.

| Quantity | Value |
| --- | --- |
| Domain in (z, r) | 500 × 160 µm, 400 × 128 cells |
| Pulse energy | 6 mJ integrated over the truncated Gaussian (±3σ) |
| Temporal profile | 10 ns FWHM, peak at 15 ns |
| Focal spot | 100 µm diameter at 1/e² intensity, 8192 rays |
| Radiation | 20 LTE groups, Marshak escape boundary |
| Evolution | 30 ns, CFL 0.3, Silo output every 1 ns |

## Run

Use a separate build directory for this model. With the [project
dependencies](../README.md) installed, run from the repository root.

```bash
conda activate hpc
cmake -S . -B build/tin -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DHELIOSK_MODEL=feos -DHELIOSK_DIM=2
cmake --build build/tin --parallel 2 --target heliosk heliosk_tests
OMP_PROC_BIND=false build/tin/heliosk_tests --order decl
build/tin/heliosk examples/tin_feos_6mJ_2d.yaml
```

Open `output/tin_feos_6mJ/tin.visit` for the field series. Integrate
`input_power` and `deposited_power` in `laser_summary.csv` against each
row's `dt` to recover incident and deposited energy. Reflected rays can
interact again. Counting reflection as a loss would double count that
power. The final `FEOS` line reports matter and radiation energy
changes, photon escape, hydrodynamic outflow and the remaining residual
against laser deposition. Mass inside the domain can fall as the plume
leaves the open boundaries.

## Initial radiation field

Each cell starts in local thermodynamic equilibrium. Its group energies
are the Planck integrals at the material temperature, after subtracting
kinetic energy from the conserved state. The sum is $aT^4$, including in
the transparent background. For the example, $T_r=T_m=505$ K in liquid
and $T_r=T_m=2000$ K outside. The initial radiation energy is included
in the total energy balance. Subsequent AMR transfers preserve the
evolved spectrum, which can depart from local equilibrium.

## Physics and numerics

- The [Sn equilibrium table](../data/feos/README.md) supplies pressure,
  internal energy, charge and saturation densities. The Euler solver uses
  Weno1, HLLC and SSPRK3. Maxwell segments terminate at the moving vapor
  and liquid boundaries. Sound speed and heat capacity use derivatives of
  those same segments. The vapor fraction follows the equilibrium lever rule.
- A ray deposits inverse bremsstrahlung heat along its path. Near critical
  density a [layered Helmholtz solve](../src/laser/helmholtz.hpp) partitions
  s and p power among absorption, reflection and transmission. Each outgoing
  ray carries its own polarization mix. The wave column folds across the
  symmetry axis. Its local normal follows the crossed mesh face, which
  approximates the curved surface by steps.
- The FEOS heating limit uses the energy increment between the current
  temperature and the allowed temperature at fixed density. A constant
  offset in specific energy cancels. Optical and transport calculations
  both use tin's atomic weight of 118.69.
- [Radiation transport](../src/radiation/transport.cpp) advances one group
  at a time with backward Euler, linearized matter exchange and
  Levermore–Pomraning diffusion. The frozen face coefficient accounts
  for the transverse gradient and approaches free streaming in transparent
  regions. Uniform single-rank grids with at least 256 cells use a geometric
  multigrid preconditioner for the radiation systems.
- Electron conduction blends Wiedemann–Franz and Spitzer–Harm transport.
  The conservative face flux is checked against saturation before and
  after heating or cooling. Fine-face fluxes determine the coarse-face
  transfer at level boundaries. Coupling rises from zero at
  `vacuum_density` to full strength at twice that density.

## Applicability

This is a single-material, single-temperature equilibrium model. It omits
radiation force and radiation group advection. The [opacity
tables](../data/opacity/README.md) clamp mass opacities outside 0.05–50 eV
and 10⁻⁵–1000 kg/m³, including in dense liquid. For a gray calculation
remove `opacity_table`, set `groups` to 1 and supply `gray_opacity` in m²/kg.
Radiation-enabled runs cannot use checkpoints because the checkpoint
format lacks group fields.

## Verification

For the CPU smoke runs, install PyYAML and run the following command.

```bash
python3 scripts/smoke_tin_feos.py build/tin/heliosk
```

These compare a dark control with gray, eight-group and twenty-group
runs starting at peak power. They use a smaller mesh and stop at 15 steps.
The full example retains the 15 ns pulse peak.

### Full-pulse check

A single Tesla V100 ran the unchanged example to 30 ns in 3065 steps.
The 31 output frames span 0–30 ns. At initialization, the integral of
the radiation field was 4.85981 × 10⁻¹³ J. All 51,200 cells matched the
local material temperature. The step-integrated incident energy reached
3 mJ at 15 ns and 6 mJ at 30 ns.

| Energy over 30 ns | mJ |
| --- | ---: |
| Absorbed laser energy | 2.12490342 |
| Matter energy increase | 0.30333946 |
| Radiation energy increase | 0.0000000670 |
| Radiation escaping the domain | 0.61056702 |
| Hydrodynamic energy outflow | 1.21099688 |

The energy residual was 1.79 × 10⁻¹⁵ J before rounding. These numbers
check the discrete balances. Quantitative predictions still require mesh
and time convergence studies. In a separate 250 ps gray calculation
starting at peak power, changing the CFL from 0.3 to 0.015 changed
deposition from 14.02 to 18.00 µJ. At either CFL, shifting the specific
energy datum by 100 kJ/kg changed deposition by less than 4 × 10⁻¹³
in relative terms.

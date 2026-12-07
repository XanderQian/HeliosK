# Laser module validation record

Date: 2026-12-06. Base revision: `768e45bfa374ee28be7d4a339fc18cc77af42faf`.
Changes are on the local `feature/laser-energy-deposition` branch.

## Environment and build matrix

WSL Ubuntu 24.04; conda hpc; GCC 15.2.0; OpenMPI 5.0.11;
Kokkos OpenMP/Serial, with one OpenMP thread per MPI rank.

| Build | MPI ranks | Result |
| --- | --- | --- |
| Euler 2D, target-repository `build/laser2d` | 1, 2, 4 | All 12 laser cases pass at each rank count |
| Euler 3D | 1, 2 | All 12 laser cases pass |
| Navier-Stokes 2D, transport disabled | 1, 2 | All 12 laser cases pass |

The single-rank 2D run checks 250 assertions; the single-rank 3D run checks
1082. Assertion counts differ by rank because owned-cell checks are local;
all ranks execute the same test cases in declaration order. The four-rank
run also exercises ranks with no local blocks. Tests use `--order decl`.

Coverage includes SI critical density, NRL-scale collision-frequency checks,
pulse integrals, stable quadratic roots, Snell reflection, zero-density
vacuum, uniform-medium Beer attenuation, coarse/fine propagation, heating
energy accounting with unchanged mass/momentum, quadratic-well refinement,
and solver/Silo integration. Linear ramps test normal and 20/45-degree
incidence against the analytical turning density and Kruer absorption.

## Two-rank end-to-end demonstrations

These were also run from the target repository using `build/laser2d/heliosk`.

| Case | Hydro steps | Final time (s) | Incident energy (J/m in 2D) | Maximum relative power-audit residual |
| --- | --- | --- | --- | --- |
| `laser_linear_ramp_2d` | 1 | 1e-12 | 1e-7 | 8.93e-16 |
| `laser_ablation_2d_amr` | 8 | 2e-11 | 1.5 | 7.46e-16 |

The AMR demonstration starts with 16 global blocks and subsequently has 10.
All summary CSV entries are finite; the integrated incident energy matches
the configured pulse integral. Every file referenced by each `.visit` index
exists. The Silo regression additionally opens multivars with Silo itself
and checks that the electron-density field contains positive physical data.
The terminal displays sub-millisecond SI times in scientific notation.

## Interpretation and limits

### Circular-target extension (2026-12-06)

The added `laser_droplet_2d` example was compiled in the target repository's
2D Euler `build/laser2d` and run with two MPI ranks and one OpenMP thread each.
The expanded laser suite passes all **15 test cases** at one and two ranks
(280 single-rank assertions). New checks cover radial geometry, uniform initial
pressure, invalid/missing target parameters, a stationary unilluminated target,
and positive, power-balanced deposition concentrated on the illuminated side.
The earlier 3D/NS/4-rank rows above predate this extension; those configurations
were not rerun for the droplet change.

| Quantity | Measured result |
| --- | --- |
| Grid / duration | 96 x 64 / 100 ps |
| Hydro steps / Silo frames | 24 / 6 |
| Incident energy per depth | 7.0 J/m |
| Deposited energy per depth (whole domain) | 6.09179916446 J/m |
| Escaped energy per depth | 0.908200835532 J/m |
| Maximum relative power-audit residual | 2.02e-15 |
| Maximum final fluid speed (whole domain) | 1.043e4 m/s |

All seven exported fields (rho, p, u, v, Te, ne_over_nc and laser_depo) were read
with the Silo library for every illuminated snapshot. Values were finite,
density/pressure/temperature positive, and deposition nonnegative; all `.visit`
references existed. A same-grid, same-duration two-rank zero-power control
completed 14 steps, retained zero velocity and changed density by at most
1.47e-16 relatively. Thus the measured response is not an initial pressure-jump
artifact. The short coarse calculation is not a mesh-convergence study, and
its maximum speed belongs to the fluid domain, not a measured droplet recoil.

### Physical interpretation

The audit residual measures discrete power accounting. It does not establish
the accuracy of the absorption model, convergence for all geometries, or
quantitative cold-solid ablation. The demonstrations use pre-ionized fluid
targets and a fixed-ionization, single-temperature ideal-gas bridge.

CUDA was not compiled or run: the base repository has the separately tracked
[nvcc build defect #9](https://github.com/XanderQian/HeliosK/issues/9), open when
this record was written. Direct device-aware migration was not tested on a GPU.
Higher-order CIPPRT/CIRK, 2T/3T, ionization kinetics and electron heat conduction
are not implemented; see [the implementation guide](laser.md).

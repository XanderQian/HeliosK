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

### Two-phase liquid-tin reference and surface heating (2026-12-10)

Validation used an isolated temporary source/build copy on the cluster under
the `jlwang2026` account, with its `hpc` GCC 15.3/OpenMPI/Kokkos CPU environment.
The cluster's existing HeliosK checkout and simulation results were not changed.
The production checkout was not synchronized or rebuilt; verification used
only the temporary copy. No new full production run was submitted.

| Configuration | MPI processes | Result |
| --- | --- | --- |
| 2D two-phase multiphase suite | 1 | 22 cases, 11061 assertions passed |
| 2D two-phase multiphase suite | 2 | 22 cases per process passed (8494/8501 assertions) |
| 3D Euler laser/ionization suite | 1 | 19 cases, 1486 assertions passed |

New checks cover the More Thomas-Fermi cold-density limit, high-temperature
charge bound, temperature/density response, intrinsic phase-density weighting,
and device evaluation. Fresnel checks verify the analytic normal reflectance
and angular bounds. A planar opaque-interface test deposits the expected
Fresnel power in surface cells only, accounts for reflected power as escaped,
and conserves the source energy increment and phase masses. The reference
droplet's frozen-ray check places more than 99% of deposited power on the
illuminated half. Invalid nuclear charge, mixed fixed/TF inputs and mismatched
optical-reference/beam wavelengths are rejected.

The coupled tests also verify the 593 K/2471 m/s EOS reference fit, a 5 ps
leading-tail evolution, and 100 ps at the full peak line power. The latter
retains finite positive states and produces flow through multiple steps.
These are short numerical checks, not a full ablation or breakup benchmark.

A separate output check exposed the reference initial state to constant peak
line power for 5 ps. This deliberately diagnostic pulse is not the configured
10 ns Gaussian history. Both initial/final Silo files were opened with Silo;
`Z_eff` was present, updated with the state, and all sampled material fields
were finite. The liquid core initially had approximately 593.02 K, including
the Laplace pressure increment.

| Peak-exposure output check | Result |
| --- | --- |
| Input line power | 6.990597861911998e8 W/m |
| Deposited line power | 4.6008920754380375e7 W/m |
| Escaped line power, including metal reflection | 6.530508654368192e8 W/m |
| Deposited fraction of the simulated window's input | approximately 6.58% |
| Deposited power on the illuminated half | 100% |
| Relative power-audit residual | 3.41e-16 |

The whole-window absorbed fraction differs from the approximately 15.8% local
normal absorptance because only part of the beam intercepts the droplet and
incidence angles vary. These checks preceded the full-pulse correction below.
Reference n/k are constant, the optical skin is cell-averaged, reflected rays
are not propagated further, and vaporization, ionization potential energy,
non-equilibrium kinetics and grid convergence remain outside this validation.

### Full-pulse two-phase stability correction (2026-12-10)

The user's full-pulse job stopped at step 324, 6.693448 ns. An isolated PBS
reproduction identified a mixed cell with alpha=0.372604, density 2498.61
kg/m^3 and pressure -83470.8 Pa. Reducing CFL from 0.2 to 0.02 still failed
at 6.703724 ns; removing surface tension failed at 6.693555 ns. The unheated
case completed 40 ns. These controls locate the failure in the heated
two-material pressure/volume response.

The example now enables `multiphase.compressible_volume_fraction: true`:
Kapila's compressibility source and the matching HLLC indicator star state
evolve the phase volumes together. Wood's relation closes equilibrium sound
speed; the greater of frozen-indicator and equilibrium speeds supplies the
numerical wave/CFL bound. Phase-mass and fluid-energy transport remain conservative. The original
passive-indicator option remains the default for previous transport cases.
Enabling only the cell source, without its matching face state, was insufficient
and failed later in the pulse; the complete flux/source pairing is required.

The corrected 2D example completed 40 ns in 1510 steps. The final source passed
PBS job 166883.admin1 with exit status 0, including the solver run, both MPI
test configurations and output inspection. This validation used
`~/HeliosK/build/validation/tin-stability` on the cluster, separate from the
production build and outputs. The final solver run took about 38 seconds on
four OpenMP threads; the combined build/run/tests/inspection job took about
260 seconds. No local compilation or solver run was performed.

| Final 2D verification | Result |
| --- | --- |
| Multiphase suite, one MPI process | 25 cases, 11101 assertions passed |
| Multiphase suite, two MPI processes | 25 cases per process passed (8541/8534 assertions) |
| Full-pulse regression | 40 ns, 1510 steps, CFL 0.2 |
| Silo inspection | All 17 frames finite, positive density/pressure, bounded phase fractions |
| Largest sampled pressure | 4.305430533e9 Pa |
| Sampled temperature range | 591.93--1118.68 K |
| Integrated input / deposited laser energy | 7.440789522 / 0.110390254 J/m |
| Maximum relative power-audit residual | 7.04e-16 |

Tests cover the compressibility/pressure-rate identity, the case where Wood
acoustics exceed the frozen-indicator speed, existing transport/conservation
cases, and the complete configured pulse at one and two MPI processes. Every
file in the final `.visit` index exists. The reference boundaries are open:
outflow carries energy out of the domain, so domain-integrated fluid energy
need not increase even while the laser deposits power. Source-energy balance
is tested independently. These checks establish numerical stability for this
case; vaporization/ablation physics and mesh convergence remain unvalidated.

The submission script now directs compute-node stdout/stderr straight to
`Log/heliosk_laser.log`; redundant PBS output is discarded via `/dev/null`. Failure
diagnostics report the first offending local cell, step, time, density,
liquid partial density, indicator and pressure.

### Surface tension and metal-surface AMR support (2026-12-10)

Verification used a private source/Cabana copy under the same cluster
validation directory. The production checkout and results were left intact.
All compilation, MPI tests and solver runs were performed on PBS compute
nodes; local checks were limited to formatting and source/script inspection.

Capillary face pressure and `sigma*kappa` now share the hydrodynamic
area-restriction pass. The cell force is assembled from these synchronized
faces, with matched mechanical work. A manufactured constant-curvature
Laplace state verifies cancellation through coarse/fine faces. A resting
adaptive droplet verifies mixed refinement levels, evolution, conservative
coarsening/re-refinement and interface protection.

Metal optics follows the existing leaf/rank addresses and uses leaf cell
volumes with logit-distance normals. Planar-interface tests cross both
coarse-to-fine and fine-to-coarse boundaries, recover the expected normal
Fresnel power, preserve the integrated deposition during mesh changes, and
verify the conservative heating increment. The nonperiodic slab fixture
explicitly sets zero-gradient physical boundaries. Plasma-state physical
checks remain enabled for the complete exchanged field.

The extra capillary face data require nine components in 2D. Cabana's flux
restriction now accumulates one component at a time, eliminating the old
eight-component face-flux limit without enlarging the hydro halo's register
arrays. No external-library rebuild is required: these are vendored headers.

| Check | Result |
| --- | --- |
| AMR tests, one MPI process | 4 cases, 6701 assertions passed |
| Other multiphase tests, one MPI process | 24 cases, 11084 assertions passed |
| Complete multiphase suite, two MPI processes | 28 cases per process passed (11890/11897 assertions) |
| Full 64x64-root, one-level AMR tin example | 40 ns, 7504 steps, 77 frames |
| Recorded block counts | 238, 244, 250, 256 |
| Minimum / maximum recorded pressure | 9.457856782e4 / 4.657950877e9 Pa |
| Incident / absorbed energy | 7.440789522 / 0.128911250 J/m |
| Maximum relative power-audit residual | 1.38e-15 |

The full example and first test matrix ran in job 166895.admin1; dependent
output inspection ran in 166896.admin1. The complete two-process suite ran
in 166899.admin1 with exit status 0. Inspection opened every Silo block in
all 77 indexed frames and checked finite fields, positive density/pressure,
bounded composition/charge, correct per-level cell spacings, and total domain
volume. The recorded hierarchy contains both levels; for example step 5200
(20.468623 ns) has two level-0 and 248 level-1 blocks. The initial/final
snapshots are entirely level 1: the diffuse interface/gradient refinement
region is broad in this small domain, so these settings offer limited cell
savings. Contour `amr_level` and use `phase.visit` when inspecting the run.

The example retains the 64x64 base mesh, adds `max_level: 1` (0.125 um finest
spacing), regrids every 20 steps and uses 128 rays to match that transverse
spacing. The full solver run took about 13 minutes 41 seconds on four CPU
threads. This is numerical verification of the 2D heating model; mesh/ray
convergence and quantitative ablation physics are outside this record.

# Three-dimensional sphere with the reference laser parameters

This setup is limited to the scope selected by the user: **implement the 3D
laser parameters and retain the existing demonstration target physics**.
It does not reproduce the paper's uniform, initially neutral oxygen gas.

## Active and deferred parameters

| Quantity | Configuration | Status |
| --- | --- | --- |
| Geometry | 3D Cartesian sphere, radius 15 um, center (70,0,0) um | Active |
| Incident single-pulse energy | 0.050 J | Active; power is W in 3D |
| Temporal FWHM | 7.5 ns | Active |
| Time support | 0 to 19.10974050648 ns | Active; 6 sigma per paper |
| Pulse peak time | 9.55487025324 ns | Active |
| Peak power | 6.27986955844 MW | Active; finite-support normalization |
| Gaussian intensity 1/e^2 radius | 7.5 um | Active in locally collimated beam approximation |
| Ambient 1 atm and 293.5 K | Requires a consistent separate gas material and liquid target EOS | Deferred |
| Laser wavelength | 351 nm inherited from earlier demo | Not specified by the supplied excerpt |
| Repetition frequency | Unspecified | One pulse; no periodic repetition |

The source is Munafò et al., JCP 406 (2020), 109190,
DOI: https://doi.org/10.1016/j.jcp.2019.109190, sections 3.1.1 and 4.1.
The beam waist is the intensity 1/e^2 radius (page 10), not a hard aperture
radius or a transverse standard deviation. The code uses exp[-(r/decay)^2],
so `decay_radii = w0/sqrt(2) = 5.303300858899106e-6 m`.
The launch aperture is 3*w0; sampled ray weights are normalized to the total
power so the finite sampled aperture still carries 50 mJ.

For P(t)=P_peak*exp[-(t-center)^2/(2*sigma^2)],

```
sigma = FWHM / (2*sqrt(2*ln(2)))
duration = 6*sigma
center = duration/2
P_peak = 0.050 / (sigma*sqrt(2*pi)*erf(3/sqrt(2)))
```

The approximately 20 ns duration is not the pulse repetition period. The
configured stop time is 30 ns; no additional pulse follows the first one.

## Demonstration material and optics limits

The fixed material remains A=118.71, Z=1, gamma=5/3, core density 7000 kg/m^3,
core reference temperature 3000 K, and ambient density 17.85 kg/m^3.
The current single-material ideal-plasma closure sets uniform initial pressure
about **2.94 GPa**, and ambient temperature about **1.18e6 K**. These are not
1 atm and 293.5 K. Imposing those gas conditions while preserving a physical
liquid-tin target requires additional material/EOS and absorption models.
The current ideal-plasma absorption law is not validated for cold condensed tin.

The sphere is an initial smooth fluid-density field, not an IBM solid. The
mesh is 64x48x48 on [0,120]x[-40,40]x[-40,40] um, AMR disabled. The interface
tanh scale is 2.5 um to accommodate this demonstration grid. No grid-convergence
claim is made. This small domain is also not designed to contain a full 20 ns
blast; boundary influence must be examined before interpreting a full run.

The existing ray launcher uses matching lens/target transverse samples, rather
than the paper's diffracting hyperbolic Gaussian rays. Equal lens and target
semi-axes here produce a locally collimated approximation with the requested
Gaussian radius. This does not implement the full upstream/downstream focusing
optics. Lens data and a diffraction-consistent propagation model are additional
requirements for reproducing that optical system.

## Build and run interface

An isolated build avoids changing the existing 2D binary:

```bash
cd ~/HeliosK
conda activate hpc
cmake -S . -B build/laser3d -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DHELIOSK_DIM=3 -DHELIOSK_MODEL=euler
cmake --build build/laser3d --target heliosk heliosk_laser_tests --parallel 2
```

The original one-step check did not exercise the strong-heating evolution.
After the user reported a failure and requested a full calculation, the case
was changed to `laser.hydro_scheme: pcm_hlle` for the complete run:

```bash
OMP_NUM_THREADS=1 OMP_PROC_BIND=spread OMP_PLACES=threads \
  mpiexec --output :raw -np 2 ./build/laser3d/heliosk examples/laser_droplet_3d_50mJ.yaml
```

Output is `output/laser_droplet_3d_50mJ_robust/droplet.visit`. Silo is written every
100 hydro steps plus the initial/final states; CSV powers are W and power*dt
gives J. The max_steps limit may stop the run before 30 ns; inspect final time.

The old 2D YAML and its AMR/time settings are preserved.

## Verification performed on 2026-12-06

The native 3D Euler build in `build/laser3d` compiled successfully. All 15 laser
test cases passed at one MPI rank (1116 assertions) and two ranks. This includes
the generic sphere initializer, stationary-target control and deposition tests.

For end-to-end checking, a derived input reduced only the cell/ray counts and
run/output limits: 16x16x16 cells, 64 rays, one step to 1e-16 s. It retained
the reference pulse parameters, physical domain, spherical target and material.
The two-rank run wrote two Silo frames to `build/laser3d/reference_smoke`.
All 4096 cells in both frames were read through the Silo library. Checks verified
the 3D radial initial density, finite fields, positive material state and
nonnegative energy deposition. The final global power audit residual was
2.45e-16, with positive deposited power. These are software/geometry checks,
not a prediction of the full pulse's absorbed energy or droplet response.

Independent checks of the configured Gaussian give integrated energy 0.050 J
and half-maximum points separated by 7.5 ns. The optical 1/e^2 radius maps to
the code's Gaussian decay radius by the conversion stated above.
At this initial stage the complete 30 ns calculation had not been run.

## Strong-heating failure and numerical correction

The original compiled WENO7-JS / PVRS-HLLC with low-Mach correction failed
reproducibly just after step 11, at t=6.2415e-11 s. The plasma material guard
detected nonfinite conservative state values after a hydro half-step. The
source only increases total energy and cannot by itself produce negative mass.
The original one-step smoke test was insufficient to establish multi-step
stability for this concentrated heating problem.

The new optional `laser.hydro_scheme: pcm_hlle` uses piecewise-constant face
states, HLLE fluxes with Roe-type wave bounds, and no low-Mach dissipation
reduction. The runtime mesh uses the required single ghost layer in this mode.
Fluxes still undergo the usual shared-face/coarse-fine synchronization, and
cell density/pressure/energy are not clipped. This is a conservative, more
diffusive **first-order spatial baseline**; it is not a high-order accuracy
claim or a general proof of positivity for arbitrary inputs. Other inputs
default to `hydro_scheme: configured` and retain their compiled numerical method.

The heating timestep limiter was also corrected: the heating timescale reduction
starts from infinity, so an absent source does not spuriously multiply the
ordinary fluid timestep by `dt_heating_cfl`. Material failures now report the
MPI rank, local block/cell and offending density, pressure and total energy.

Verification before the full run: all 17 laser cases passed in 3D at one/two
MPI ranks (1123 assertions at one rank). The new zero-power timestep check
guards the limiter correction. A periodic, strongly heated dense-sphere test
checks positive finite state and global mass conservation through many steps.
The original 64x48x48 grid was also evolved with the robust mode to 0.5 ns,
beyond the original failure time. The original failed output directory is
preserved; new output uses the `_robust` suffix above.

## Completed full calculation

The user explicitly requested the full calculation after the short verification.
The two-rank CPU calculation completed 3581 hydro steps and reached
exactly 30 ns on the original 64x48x48 grid with `pcm_hlle`. It wrote
37 Silo frames including initial and final states. The final
frame is `droplet03581.silo`.

| Quantity | Result |
| --- | --- |
| Incident laser energy | 50 mJ |
| Deposited laser energy, integrated over domain and time | 8.05017611591 mJ |
| Optically escaped laser energy | 41.9498238841 mJ |
| Ray cutoff energy | 1.89565e-15 J |
| Missed energy | 0 J |
| Maximum relative power-audit residual | 8.81029e-15 |

Every file named in the `.visit` index was opened with the Silo library.
All 147456 cells in every snapshot were checked for finite fields, positive
density/pressure/material state, and nonnegative deposition. Each stored
deposition field integrates to the corresponding CSV's deposited power.
CSV times increase monotonically, the final time is 30 ns, and the integrated
incident energy matches the finite-support 50 mJ pulse. The numerical source
power residual is not a physical-model accuracy estimate.

The full-grid state remains positive without clipping, but this does not
establish grid convergence. PCM/HLLE is deliberately more diffusive than the
original WENO method. The small box has outflow boundaries; substantial fluid
mass exits before 30 ns. Optical power accounting does not by itself check the
energy carried out by that fluid. The calculation remains a fixed-Z ideal-
plasma demonstration, not a realistic cold liquid-tin/room-temperature gas
simulation. The original physical-model limitations above remain in effect.

The final regression matrix is 17 passing laser cases in 3D (one and two MPI
ranks) and 2D (one rank, 287 assertions). The original high-order configuration
can still fail for strong heating; the robust option is explicitly selected
in this case rather than silently changing the numerical method of all cases.

The output folder contains `run_input.yaml`, `run.log`, `validation.json` and
`source_hashes.json` alongside Silo/CSV files to identify the completed run.


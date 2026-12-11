# ALPACA oscillating-drop comparison

Run from the local HeliosK checkout:

```bash
bash scripts/run.sh --oscillating-drop
```

This synchronizes sources through `ssh sugon`, then submits a PBS job to
`batch`, with one node, sixteen CPU cores and a four-hour walltime. Sixteen MPI
processes use one OpenMP thread each. Compilation
and simulation execute on the compute node using the `hpc` environment.
The job name is `heliosk_drop`. The script without this flag still selects
the tin-laser case. To submit after manually synchronizing on the cluster:

```bash
bash scripts/run.sh --cluster --oscillating-drop
```

Monitor the live log from the local terminal:

```bash
ssh sugon 'tail -f ~/HeliosK/Log/heliosk_oscillating_drop.log'
```

The input is `examples/oscillating_drop_2d.yaml`. Its reference is
[ALPACA's OscillatingDrop.xml](https://github.com/tumaer/ALPACA/blob/main/testsuite/InputFiles/Physics/2D/OscillatingDrop.xml).
The comparison uses the following settings:

| Quantity | Setting |
|---|---|
| Geometry | Cartesian 2D quarter domain, x and y in [0, 1] |
| Initial liquid interface | Circle centered at (0, 0), radius 0.4 |
| Boundary conditions | Symmetry at x=0 and y=0; zero gradient at x=1 and y=1 |
| Uniform mesh | 128 by 128 cells, 16 by 16 cells per block, AMR off |
| Liquid / gas density | 100 / 5 |
| Gas / bulk liquid pressure | 10000 / 10500 |
| Surface tension | 200 |
| Initial velocity | Liquid: u=-x/0.4, v=y/0.4; gas: zero |
| Viscosity / laser | Off |
| Final time | 1.0 in the reference case's units |
| CFL / capillary safety factor | 0.5 / 0.5 |
| Output | Every 0.01 physical-time units, including initial and final states |

There is no laser in this test. The imposed strain first stretches the drop
vertically; surface tension restores it and produces alternating horizontal
and vertical elongation. The quarter-domain representation enforces reflection
symmetry and excludes asymmetric modes.

## Thermodynamics and interface differences

HeliosK currently evolves a regularized liquid indicator (`level_set`, liquid=1,
gas=0). The interface is its 0.5 contour. ALPACA evolves a signed-distance Level
Set and separate sharp-interface material states. The finite-volume fluxes,
interface treatment and numerical dissipation differ.

ALPACA's `WaterlikeFluid` uses the Tait relation

```text
p = A - B + B (rho / rho0)^gamma
A=10500, B=100000, rho0=100, gamma=7.15
```

At density 100 this gives liquid pressure 10500, although the XML specifies
10000 in the primitive initial-condition section. The 500 difference is the
planar Laplace jump sigma/R. HeliosK initializes that jump smoothly across the
interface and uses a stiffened-gas liquid with gamma=7.15 and p_inf=B-A=89500.
Its initial liquid sound speed is sqrt(7150). A pure-liquid smooth isentrope
then has the same pressure-density relation as the reference Tait law.
HeliosK's energy-dependent EOS and mixed cells are not an exact implementation
of ALPACA's barotropic model. Gas gamma is 1.4 with zero pressure offset.

The diffuse indicator width is dx/2 and the compression speed is 1.0. In mixed
cells the initial phase momenta are averaged using the liquid mass fraction,
so the prescribed gas and liquid velocities approach their reference values
in the respective pure phases. These numerical settings can affect damping
and period; matching input parameters alone does not establish validation.

Phase-mass admissibility allows a relative tolerance of 1e-10 for accumulated
floating-point differences between separately evolved total and liquid mass.
This check does not clip or modify conserved quantities. Indicator bounds
retain their 1e-12 tolerance; resolved negative phase masses still fail.

## Results and quantitative checks

Open this series in VisIt or a ParaView installation with Silo support:

```text
~/HeliosK/output/oscillating_drop_2d/phase.visit
```

Plot `level_set=0.5` to see the interface. Two reflections across x=0 and y=0
show the full drop. A completed run writes 101 frames into the manifest;
files left from older runs are not part of the new manifest.

After the solver completes the script builds and runs
`analyze_oscillating_drop`. It reads the manifest, integrates each leaf cell
once, follows external Silo group files when present, and writes:

```text
output/oscillating_drop_2d/diagnostics.csv
```

The CSV records liquid area, liquid mass, liquid kinetic energy, the integral
of velocity squared in liquid-side cells, shape quadrupole, maximum velocity,
minimum pressure and indicator bounds. Integrals are for the simulated quarter
domain. Positive quadrupole indicates vertical elongation, negative indicates
horizontal elongation. This is a shape measure, not an exact ellipse fit.

For the inviscid small-amplitude mode n=2 in an unbounded 2D domain:

```text
omega^2 = 6 sigma / ((rho_liquid + rho_gas) R^3)
T_shape = 2 pi / omega
T_kinetic = pi / omega
```

ALPACA's `python/alpacapy/post_analysis/oscillating_drop.py` compares the
kinetic observable, so its reference period is half of the shape period.
The tool prints both theoretical periods and estimates the kinetic period
from broad interior maxima using three-point parabolic interpolation.
This peak selection differs from ALPACA's SciPy peak-width rule. Inspect the
CSV along with the reported error; acoustic transients, finite boundaries,
finite amplitude and numerical damping can affect the estimate. The tool
reports an unresolved period as an error instead of claiming success when
fewer than two peaks remain. It also rejects nonphysical states and an
incomplete run that stops before t=1.

Download the complete output directory from a local terminal:

```bash
rsync -avz sugon:~/HeliosK/output/oscillating_drop_2d/ \
  /mnt/hgfs/D/linux_windows/heliosk_oscillating_drop/
```

To refine the uniform grid, increase `mesh.ncells` and reduce
`multiphase.interface_width` in proportion to the cell spacing. Explicit
capillary timesteps scale approximately as dx^(3/2), so finer runs cost more.
Keep output timing fixed when comparing periods across resolutions.

## Current verification

Cluster CPU checks passed for quarter-domain initialization, symmetry ghost
values, physical-time output and the phase-mass roundoff predicate (114
assertions in three cases). A 128 by 128 short run to t=0.002 completed with
sixteen MPI processes and exit status zero. The complete t=1 run, its damping
and its period error remain unvalidated. The four-hour PBS limit is a runtime
allowance, not a measured prediction or the simulated final time.

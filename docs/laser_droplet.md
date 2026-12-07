# Laser on a circular droplet-shaped fluid target

This small CPU example represents a dense circular tin-like target in a dilute
background of the **same prescribed material**. The existing fixed-Z ideal-1T
plasma closure is used everywhere. Density 7000 kg/m^3 and A=118.71 are input
choices; they do not introduce a liquid-tin EOS or establish its validity.
Ionization Z=1 is imposed, including in the 3000 K core. This is an optical and
hydrodynamic coupling demonstration, not a quantitative liquid-tin prediction.
There is no phase change, surface tension, electron conduction or cavitation EOS.

## Run

From the repository root:

```bash
conda activate hpc
cmake -S . -B build/laser2d -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DHELIOSK_DIM=2 -DHELIOSK_MODEL=euler
cmake --build build/laser2d --target heliosk --parallel 2
OMP_NUM_THREADS=1 OMP_PROC_BIND=spread OMP_PLACES=threads \
  mpiexec --output :raw -np 1 ./build/laser2d/heliosk examples/laser_droplet_2d.yaml
```

## Geometry and initial state

| Parameter | Value |
| --- | --- |
| Cartesian domain | x in [0,120] um, y in [-40,40] um |
| Uniform mesh | 96 x 64; dx=dy=1.25 um; AMR off |
| Circular target center | (70,0) um |
| Reference radius | 15 um (diameter 30 um) |
| Smooth-interface tanh scale | 1.25 um; not the full transition thickness |
| Core / ambient density | 7000 / 17.85 kg/m^3 |
| Core reference temperature | 3000 K |
| Fixed material | A=118.71, Z=1, gamma=5/3 |
| Initial velocity | zero everywhere |
| Fluid boundaries | zero-gradient on all four sides |

Geometry is a fluid density field, not a rigid IBM obstacle or an STL surface.
In planar Cartesian 2D the circle is extruded through the omitted direction;
it is not an axisymmetric simulation or a finite 3D sphere.

With r=|x-center|, R=`droplet.radius` and w=`droplet.interface_width`,

```
f(r) = (1 - tanh((r-R)/w))/2
rho(r) = rho_ambient + (rho_core-rho_ambient)*f(r)
p0 = (1+Z)*rho_core*kB*T_core/(A*atomic_mass)
T(r) = T_core*rho_core/rho(r)
u(r) = 0
```

Initial pressure is uniform (about 2.94 GPa for these ideal-plasma inputs), so
there is no intended initial pressure-driven blast. The ambient temperature is
about 1.18e6 K, not 3000 K. The radius locates the **density midpoint**; the
critical-density surface lies elsewhere in the transition. The smooth tail
approaches the ambient density, so the background is not vacuum or air.

Change the `droplet:` section of `examples/laser_droplet_2d.yaml` to change the
target. Values must be finite, densities positive with ambient less than core,
0 < width < radius, core temperature at least `plasma.T_floor`, and the
reference circle must fit strictly inside the domain. Resolve the interface
with the mesh when changing its width. The initializer also supports a sphere
in a separately configured 3D build with three-component coordinates and a
3D beam sampler; the supplied example remains 2D.

## Laser and time

The 351 nm beam travels from left to right. Equal 18 um semi-widths at the
lens plane x=-10 um and target plane x=70 um give parallel incident rays.
The 64 deterministic rays sample y in [-18,18] um, with Gaussian weights
proportional to exp[-(y/10 um)^2], normalized to the specified line power.

The pulse rises linearly from 0 to 1e11 W/m in 10 ps, stays at that power until
70 ps, and falls linearly to zero at 80 ps. Its incident energy is 7 J/m.
The simulation ends at 100 ps, including 20 ps after the pulse.
These planar powers/energies are per omitted depth; they are not a circular
3D beam's total W/J. Hydro/source coupling uses `strang_midpoint` and heating
subcycling with `dt_heating_cfl: 0.2`.

## View the results

Open `output/laser_droplet_2d/droplet.visit` in VisIt. On Windows the path is:

```
\\wsl.localhost\Ubuntu-24.04\home\jyaane\HeliosK\output\laser_droplet_2d\droplet.visit
```

Plot `rho` first to locate the circle, then `laser_depo` to see the illuminated
side, `Te` and `p` for heating, and `u`/`v` for the early flow response.
`ne_over_nc=1` marks the instantaneous critical-density contour. The coarse,
short example resolves the initial heating stage; it is not a converged
prediction of droplet breakup or recoil. Its source fields are interval averages
and become zero after the pulse; view an illuminated frame to see deposition.
`laser_summary.csv` supplies a global power audit; multiply power by each dt
to integrate energy. Ray-path CSVs are sampled every five hydro steps during
illumination and contain only the first 64 ray IDs.

For a laser-off control, copy the YAML to a different filename, replace the two
nonzero pulse powers with zero, and give **both** `output.dir` and
`laser.diagnostics.summary_csv` a different output directory. Keep the laser
enabled so the same material/initial-condition path is used.

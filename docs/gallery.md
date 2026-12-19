# HeliosK example gallery

[Build guide](guide.md) · [Input files](../examples/) · [Home](../README.md)

The figures show individual simulation runs. Linked inputs provide starting
points and may use smaller grids or different numerical settings.

## Laser heating

![Selected ray paths over electron density on the left and laser power deposition near the critical surface on the right](../assets/laser-droplet-2d.png)

At 19.65 ps, the 351 nm beam deposits most of its power along the illuminated
edge of the [2D plasma target](../examples/laser_droplet_2d.yaml). The dashed
line marks the critical density contour. During step 10 the plasma absorbed
74.83 GW per meter of depth, 98.36% of the incident power.

The [README](../README.md) combines the two fields and selected ray paths
from this run. The 96 × 64 base mesh has one level of adaptive refinement.

## Mach 3 flow past a cylinder

![Density, pressure, Mach number and numerical Schlieren around a cylinder](../assets/cylinder-mach3-ibm.png)

The detached bow shock and downstream wake are visible at *t* = 6.
This [cut-cell case](../examples/cylinder_mach3.yaml) used a uniform
1024 × 512 mesh with 128 cells across the cylinder diameter, *R* = 0.5
and *γ* = 1.4. The stagnation pressure reached 12.063, compared with the
Rayleigh–Pitot value of 12.061. The corresponding densities were 6.026
and 6.012. The WENO5-JS, HLLC and SSPRK3 run took 12,710 steps in 3.98
minutes on 48 MPI ranks.

The README shows density at *t* = 2 on a uniform 288 × 144 mesh.

## Adaptive mesh refinement

![Riemann problem with density contours on the left and refinement levels on the right](../assets/riemann2d-amr.png)

At *t* = 0.3, three refinement levels track the shocks in the
[2D Riemann problem](../examples/riemann2d.yaml). The 128 × 128 root
mesh reaches an effective resolution of 1024 × 1024 near the shocks.
The 32-rank run used about 40% of the cells of a uniform fine mesh.

## Riemann problem on four GPUs

![Evolution of density and numerical Schlieren for the 4096 × 4096 Riemann problem](../assets/riemann2d-4096.gif)

Density and numerical Schlieren show jet roll-up and secondary shocks over
18 snapshots from *t* = 0 to 1.5. Four MPI ranks on four Tesla V100 GPUs
advanced a uniform 4096 × 4096 mesh with WENO5-JS, HLLC and SSPRK3.
The run took 83,071 steps in 26.4 minutes, including Silo output.

## Kelvin–Helmholtz instability

![Shear layers rolling up beside the evolving quadtree refinement pattern](../assets/kh512-amr-l5.gif)

The [double shear layer](../examples/kh.yaml) evolves to *t* = 2.
The left panel shows density and the right panel shows the five levels
of refinement above the 512 × 512 root mesh. The active mesh grew from
256 to 18,769 blocks of 32 × 32 cells, reaching 7.2% of the cells in a
uniform 16,384 × 16,384 grid. The four-V100 run took 152,420 steps in
34.1 minutes and produced 32 snapshots.

The README shows density in the upper shear layer at the same time on a
uniform 160 × 160 mesh.

## Oscillating drop

<p>
  <img src="../assets/oscillating_drop_0_1s_25fps_density.gif" alt="Density of the oscillating liquid drop" width="49%">
  <img src="../assets/oscillating_drop_0_1s_25fps_pressure.gif" alt="Pressure of the oscillating liquid drop" width="49%">
</p>

The left panel shows density and the right panel shows pressure from
*t* = 0 to 1. An initial strain deforms the drop, then surface tension
drives its oscillation. The initial radius is 0.4, the liquid and gas
densities are 100 and 5, and the surface tension coefficient is 200.
Compare the [sharp-interface treatment](sharp_interface.md) with the
[conservative level-set case](oscillating_drop.md).

## Laser impulse on a tin droplet

![Early deformation of a 67 µm tin droplet after a laser impulse](ins_vof/predictive/167302/shape.png)

The [3D incompressible calculation](../examples/tin_predictive_3d.yaml)
uses geometric VOF and adapts the mesh around thin sheets, rims and
ligaments. The [refinement study](ins_vof/predictive.md) describes its
mesh settings and restart checks.

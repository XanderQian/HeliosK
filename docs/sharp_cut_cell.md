# Compressible two-material cut cells

Use `HELIOSK_MODEL=sharp_cut_cell` for two immiscible, inviscid fluids on
a Cartesian block mesh. The [Mach 2 shock](../examples/shock_droplet_cut_2d.yaml)
strikes a 1 mm water column. The [moving sphere](../examples/moving_cut_drop_3d.yaml)
exercises tetrahedral cuts, periodic boundaries and 3D AMR.

## Run the 2D shock case

```bash
conda activate hpc
cmake -S . -B build/cut2 -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DHELIOSK_DIM=2 -DHELIOSK_MODEL=sharp_cut_cell \
  -DHELIOSK_SHARP_RECONSTRUCTION=Weno9JS -DHELIOSK_ENABLE_HDF5=ON
cmake --build build/cut2 --parallel 2 --target heliosk heliosk_tests
OMP_NUM_THREADS=1 ./build/cut2/heliosk_tests --order decl
OMP_NUM_THREADS=1 mpiexec -np 2 ./build/cut2/heliosk_tests \
  '[sharp_cut_cell],[checkpoint]' --order decl
sed '/^output:/a\  format: hdf5' examples/shock_droplet_cut_2d.yaml > build/cut2/shock.yaml
./build/cut2/heliosk build/cut2/shock.yaml
python3 tools/check_shock_droplet.py output/shock_droplet_cut_2d
```

The checked-in case writes Silo, including with MPI. The commands above
select single-rank HDF5 for the frame audit, which needs NumPy and h5py.
Use separate output directories for independent runs. For the adaptive
comparison set `amr.enable: true` and pass `--level 2` to the audit.

Both materials in the shock case use the stiffened-gas law
$p=(\gamma-1)\rho e-\gamma p_\infty$. The liquid has $\gamma=4.4$ and
$p_\infty=600$ MPa. Air has $\gamma=1.4$ and $p_\infty=0$. The input
`incident_shock: {mach: 2.0, x: 0.002}` applies the normal shock jump to
the gas on the low-x side. The unshocked pressure is 101325 Pa. The shock
moves at 680.59 m/s and should first contact the drop near 0.735 µs.
The audit checks the incident front, pressure response, liquid mass,
positive acoustic pressure in each occupied subcell and zero fields in
absent phases for all 121 frames through 3 µs. It also compares pressure
in mirrored liquid cells about $y=2$ mm, weighting the RMS by the common
liquid volume. Each leaf contributes its own pressure on its footprint.
The example requires the maximum RMS to stay below 5% of the incident
pressure jump and each local difference below the jump. An independent
oblique-contact test checks the decay of a 1 kPa pulse on both diagonals,
since a symmetric oscillation could pass the mirror check. Closed-domain
regressions check both masses and the combined momentum and energy.

## Physical and geometric state

The signed distance $\phi$ is positive in liquid. Each shared vertex
uses the average of the surrounding cell-centre values. HeliosK clips
the six Kuhn–Freudenthal tetrahedra of a brick. In two dimensions,
four equal triangles meet at the bilinearly interpolated centre of
each rectangle. This split preserves reflection symmetry for curved
cuts. The same rule integrates a moving edge in space and time. Each material occupies a
fraction $a_k$ of the cell, with
$a_l=\alpha$ and $a_g=1-\alpha$. The stored Euler vectors are

$$Q_k = a_k (\rho_k,\ \rho_k \mathbf u_k,\ E_k).$$

A vanishing material has zero conserved quantities. Use `liquid_rho`
times `volume_fraction` times the cell volume for its mass. In 2D this
gives mass per unit depth. The unprefixed plot variables show the
larger subcell and `liquid_*` and `gas_*` show the separate intensive
states. An absent material plots as zero. Check pressure bounds only
where the material is present.

Each `multiphase.liquid` and `multiphase.gas` independently accepts
`eos: stiffened_gas` with `gamma` and `pressure_offset`, `eos: ideal_gas`
with `gamma`, or `eos: feos` with `table`. A tabulated phase requires
an initial state in its density and pressure range. For example, use
`{eos: feos, table: data/feos/sn_pte.bin}` for equilibrium tin. The
analytic incident-shock initializer requires an ideal or stiffened gas.
Liquid tension is admissible when $p+p_\infty$ remains positive.
There is no phase change, cavitation law, surface tension, solid IBM,
laser heating or axisymmetric source in this model. Supported exterior
conditions are periodic, symmetry and zero gradient.

## Interface motion and fluxes

Let $\mathbf n$ point from liquid to gas, $u_k=\mathbf u_k\cdot\mathbf n$
and $Z_k=\rho_k c_k$. Physical one-sided subcells supply a linear acoustic
Riemann problem at the interface. A swept pure cell obtains its missing
trace directly from nearby occupied subcells.

$$u_*=\frac{Z_l u_l+Z_g u_g+p_l-p_g}{Z_l+Z_g},\qquad
p_* = p_g + Z_g(u_*-u_g).$$

The tangential transport velocity uses the same impedance weights.
This selects a parametrization of the moving surface without applying
a tangential traction. The interface transfers opposite impulses and
pressure work to the two fluids. There is no interfacial mass flux.

The separate hydro stencils use a bounded, device-parallel normal
extension with axial donor searches. They only supply missing samples
for same-material reconstruction. The acoustic solve never reads them.
The build shares `HELIOSK_SHARP_RECONSTRUCTION` with the
[ghost-fluid solver](sharp_interface.md#face-reconstruction). All 23
choices are tested with analytic and tabulated materials. The halo is
$\max(3,r+1)$ cells for a reconstruction of radius $r$.

During SSPRK3, Cartesian face apertures are integrated in space and
time with the simplex clipper. If $B(0,c)$ is the mean liquid aperture
from the beginning of the step to its fractional time $c$, the effective
stage apertures are $B(0,1)$, $2B(0,1/2)-B(0,1)$ and
$1.5B(0,1)-0.5B(0,1/2)$, evaluated with the actual stage distances.
These are quadrature coefficients and can leave $[0,1]$ near a face
crossing. Only the physical fractions lie in $[0,1]$. The pressure
impulse uses the difference of the two apertures along each coordinate.
The liquid work is $-p_*[\alpha_{\rm out}-\alpha_0-w(\alpha_{\rm in}-\alpha_0)]$
for stage weight $w=1,1/4,2/3$. The gas receives the opposite work.
Coarse faces use the synchronized fine fluxes and apertures.

## Small cells and mesh adaptation

The moving two-material update adapts the weights of
[Berger and Giuliani, section 4](https://arxiv.org/pdf/2308.16332)
to piecewise-constant, same-material state redistribution at each stage.
An oblique interface can leave a half-volume subcell with two full
open faces. These subcells need stabilization even when their volume
slightly exceeds one half. We use a full cell as the target volume.
A cut subcell $j$ distributes its neighborhood over same-level
neighbors $i$ with more of the same material. In cell units, use

$$
w_{ji}=\frac{\max(0,a_i-a_j)}{\lVert i-j\rVert^2},\qquad
p_{ji}=\frac{w_{ji}}{\sum_k w_{jk}},\qquad
N_i=\max\left(1,\sum_j p_{ji}\right).
$$

At a local maximum, use $a_i$ in place of $\max(0,a_i-a_j)$.
A cell without occupied neighbors keeps its state. The pair $(j,i)$
receives $p_{ji}(1-a_j)/N_i$ of donor $i$ and a fraction $p_{ji}$
of the state retained by $j$ after its own donations. This treats
equivalent neighbors equally across blocks and MPI ranks.
The borrowed fraction goes continuously to zero as $a_j$ tends to one.
Weighted integrals and volumes give each neighborhood mean. A second
weighted sum returns those means to their constituent cells. The shares
partition each integral, including the residual of a disappearing
subcell. GPU kernels gather from halos without concurrent writes to
neighboring states. The analysis for a static boundary does not establish
stability for arbitrary moving two-material configurations.

Both phases enter the acoustic CFL bound. No factor proportional to a
tiny subcell volume is applied. A failed stage stops with a cell
diagnostic. The solver never discards a residual, clamps material
pressure or retries with a smaller time step.

The ENO transport and Godunov distance iteration share the level-set
operators of the ghost-fluid model. A device scan selects an eight-cell
band plus a growth layer at the beginning of each full step. The three
stages use this list for transport and stencil extension. Every full
step reinitializes the distance with `reinitialization_interval: 1`.
`reinitialization_steps` sets the number of pseudo-time sweeps (default
four). These sweeps leave the samples supporting interface cuts fixed
and only exchange one layer per sweep.

The standard AMR interface criterion protects the finest leaves around
the contour. Choose a regrid cadence and safety zone that keep the
interface stencil on those leaves between adaptations. Coarser pure
regions use the standard conservative transfer. Restart files include
both subcell vectors and the geometry. The single-rank CUDA graph uses
the same geometric stages and band selection, with recapture on a
changed mesh.

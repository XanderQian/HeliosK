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
| Focal spot | 100 µm diameter at 1/e² intensity (58.9 µm FWHM), 8192 rays |
| Radiation | 20 groups with LTE opacities, Marshak escape boundary |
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

For a single node with 64 physical cores and an OpenMP build, a simple
Open MPI layout uses 32 ranks with two threads each. Run in a fresh
output directory and keep the input's relative data paths accessible.

```bash
export OMP_NUM_THREADS=2 OMP_PROC_BIND=spread OMP_PLACES=threads
mpiexec -n 32 --map-by slot:PE=2 --bind-to core \
    build/tin/heliosk examples/tin_feos_6mJ_2d.yaml
```

Each photon group has one CPU rank during the implicit exchange.
With 20 groups, up to 20 ranks solve diffusion systems concurrently.
All ranks participate in the spatial phases.

### Adaptive mesh

The example sets a 400 × 128 base grid. To refine the density and
pressure fronts, add the following top-level mapping to the input.

```yaml
amr:
  enable: true
  max_level: 1
  regrid_interval: 4
```

The finest cell width is then 0.625 µm. Refinement takes place before
the initial radiation field is set and every fourth time step thereafter.
For additional refinement near the critical electron density, set
`laser.amr_refinement.track_critical_surface` to `true`. The default
range of electron density divided by critical density is 0.1 to 2.

Open `output/tin_feos_6mJ/tin.visit` for the field series. Integrate
`input_power` and `deposited_power` in `laser_summary.csv` against each
row's `dt` to recover incident and deposited energy. Reflected rays can
interact again. Counting reflection as a loss would double count that
power. The final `FEOS` line reports matter and radiation energy
changes, photon escape, hydrodynamic outflow and the remaining residual
against laser deposition. `escape_J` includes both `photon_advection_J`
and `photon_diffusion_J`. Add the total once in the energy balance. Mass
inside the domain can fall as the plume leaves the open boundaries.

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
- [Radiation advection](../src/radiation/advection.cpp) advances photon
  enthalpy with the limited mass flux and upwind face density at each
  SSPRK3 stage. A donor reserves the outgoing enthalpy before supplying
  work. The force and work use the same limiting factor. The material
  and radiation energy equations receive equal and opposite work.
  Fine faces supply the coarse face flux across refinement boundaries.
- [Multigroup exchange](../src/radiation/transport.cpp) follows laser
  deposition. The implicit solve freezes the absorption, emission and
  Rosseland means and the normal face resistance at the start of this
  split step. All groups use the same trial matter temperature. The FEOS
  inversion resolves the saturation boundaries when the iterates cross
  the liquid–vapor region. Only a converged solution updates the fields.
- Electron conduction blends Wiedemann–Franz and Spitzer–Harm transport.
  The conservative face flux is checked against saturation before and
  after heating or cooling. Fine-face fluxes determine the coarse-face
  transfer at level boundaries. Coupling rises from zero at
  `vacuum_density` to full strength at twice that density.

## Radiation closure and convergence

With material participation $\alpha$ and Rosseland extinction
$\chi_g=\alpha\rho\kappa_{R,g}$, the Levermore–Pomraning closure uses

$
R_g=\frac{|\nabla E_g|}{\chi_g E_g},\qquad
\lambda_g=\frac{2+R_g}{6+3R_g+R_g^2},\qquad
\beta_g=\frac{3-\lambda_g-(R_g\lambda_g)^2}{2}.
$

The advected enthalpy density is $\alpha\beta_g E_g$. The radiation
force density is $-\alpha\lambda_g\nabla E_g$. The wave speed bound uses
$c^2_\mathrm{FEOS}+4\alpha\sum_g E_g/(9\rho)$ for the squared sound
speed and includes the larger outer radial face in the CFL condition.

The implicit solve alternates spectral sweeps. Each group solves a
symmetric diffusion system with a common material temperature. A carried
face current resolves small resistances in transparent regions. Both
the photon field and the current use the group's energy scale throughout
the solve, including across coarse and fine faces. This preserves faint
Wien tails when multiplication by the face area would otherwise underflow.
The extra iteration term cancels in the converged flux equation. The FEOS
energy residual includes the net exchange over all bands.

Each group must also balance photons in every cell. For a group
normalized by its peak energy density, let $r_i$ be the integrated
residual including the carried current and synchronized face fluxes.
The local scale is

$$
S_i = a_i + c\Delta t\sum_{f\in i} A_f,\qquad
a_i = V_i(1+c\Delta t\,\alpha_i\rho_i\kappa_{a,i}).
$$

The face term measures how much volume light can traverse in one step.
It stays finite when a uniform transverse vacuum makes the diffusion
diagonal $D_i$ large. Both residual tests apply to the initial guess
and to each candidate solution. PCG accumulates the energy increment
separately. At each residual refresh, a compensated sum represents the
normalized photon energy as a rounded value $E_i$ and a remainder $e_i$.
The halo exchange carries both terms together. A face of conductance
$G_f$ uses $G_f[(E_L-E_R)+(e_L-e_R)]$. The reaction term also includes
the remainder. A difference smaller than one unit in the last place of
the mean energy can still drive a measurable flux. Both tests use the
full residual, including after the global energy correction.

The frozen current is linear in the photon energy on the current leaf
mesh. A uniform conservation correction rescales the current on
each face and the energy in each cell by the same factor. Reconstructing
the jump from two independently rounded projections can introduce a
one-ulp error in the energies and a much larger error in the current.
If the projection also removes a negative roundoff value, the solver
recomputes the fluxes. Both residual tests run after either correction.
The candidate photon field remains separate from the Krylov iterate.
If projection erases a small but significant current or concentrates
an imbalance in a bright cell, PCG continues from the unprojected
iterate and its true residual. Only a nonnegative, balanced candidate
contributes to matter exchange and escape. The iteration limit, physical
time step and convergence tolerances stay fixed.

| Check | Acceptance criterion |
| --- | --- |
| Group diffusion | Maximum diagonally scaled true residual at most $2\times10^{-13}$ after group normalization |
| Local photon balance | Maximum absolute residual divided by $S_i$ at most $2\times10^{-13}$ |
| Photon current | Relative term $10^{-9}$ plus an absolute term of $\epsilon a_rT_\mathrm{min}^4/N_g$ in energy density |
| Matter exchange | Energy density residual at most $10^{-7}\rho c_v T$ |

A failed solve stops the step. The outer loop allows 1024 iterations
at fixed physical time and step size.

## Parallel decomposition

Hydrodynamics, radiation advection and electron conduction use the
spatial block partition. Two operations change the distribution of work
on multi-rank CPU runs.

- **Hybrid laser transport.** Each rank traces an interleaved set of
  incident rays and their reflected and transmitted branches. Ranks share
  the frozen optical state and its reconstruction slopes once per trace.
  They sum the volumetric heating and optical energy density back onto
  the spatial blocks. A rank can receive heat even if it launched no rays.
- **Implicit radiation.** Each frequency owner receives its groups in
  leaf order. It keeps the original block sizes, levels, periodic seams
  and annular volumes. The group owners reduce heating and its
  temperature derivative over disjoint cell ranges, solve each FEOS
  energy balance once and share the resulting temperature. They return
  the converged spectrum and material energy to the spatial ranks.

The [multigrid preconditioner](../src/linear_solver/multigrid.hpp)
assembles one coupling per interior face or fine subface. For each band,
it groups up to four adjacent cells along the strongest conductances
in the leaf mesh. Weaker connections still enter the Galerkin operator.
The hierarchy is reused for the temperature sweeps at fixed opacity.
PCG checks the result against the synchronized finite-volume fluxes.
Regridding transfers each band conservatively and rebuilds the operator
from the new leaves. The unrefined case uses the same algorithm.

Each CPU group owner stores the complete leaf forest and its assigned
groups. Account for this memory when refining. Device-memory runs retain
spatial ownership. A single GPU can run PCG in a conditional CUDA graph
with CUDA 12.4 or newer and a compatible driver. Set `cuda_graph: false`
under `radiation` to drive it from the host.

## Applicability

This single-material model uses a single temperature for matter and
evolves the radiation spectrum independently. The [opacity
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

The Catch2 regressions cover the pressure impulse and opposite photon
work, the radiation CFL, positive enthalpy transport across coarse and
fine faces, photon escape, and a manufactured eight-group equilibrium
temperature with a non-equilibrium spectrum. The latter compares both
spectral sweep directions. The FEOS tests also cover changes of energy
datum and crossings of the Maxwell coexistence region.
Periodic vacuum ramps and alternating bright and dark rows check the
local transfer even when the net energy change over the domain is zero.
Two successive refinements and coarsenings test the transfer of a
20-group spectrum. An axisymmetric vacuum test checks subnormal photon
currents at a hanging face. MPI tests compare every band on a Hilbert-ordered
cylinder with a single-rank solve, verify optical heating and residence
on a graded plasma, and check that failures propagate across all ranks.

### Historical reference

The measurements below used the earlier group-split solver, before
radiation advection, pressure work and coupled exchange were introduced.
They provide a baseline for the original 400 × 128 example.

A single Tesla V100-SXM2 ran the unchanged example to 30 ns in 323 s
(3064 steps), compared with 431 s (3065 steps) at `c24ee80`. Each
timing includes startup and 31 output frames. The initial radiation
energy was 4.85981 × 10⁻¹³ J. All 51,200 cells matched the local material
temperature. The step-integrated incident energy reached
3 mJ at 15 ns and 6 mJ at 30 ns.

| Energy over 30 ns | `c24ee80` (mJ) | Optimized (mJ) |
| --- | ---: | ---: |
| Absorbed laser energy | 2.12490342 | 2.12496389 |
| Matter energy increase | 0.30333946 | 0.30334951 |
| Radiation energy increase | 0.0000000670 | 0.0000000670 |
| Radiation escaping the domain | 0.61056702 | 0.61058541 |
| Hydrodynamic energy outflow | 1.21099688 | 1.21102890 |

The optimized run closed the energy balance to 1.71 × 10⁻¹⁵ J before
rounding. Integrated absorption differed by 0.00285%. The largest
volume-weighted relative L1 difference in the deposition rate at
matching output times was 2.32% at 18 ns. These numbers
check the discrete balances. Quantitative predictions still require mesh
and time convergence studies. In a separate 250 ps gray calculation
starting at peak power, changing the CFL from 0.3 to 0.015 changed
deposition from 14.02 to 18.00 µJ. At either CFL, shifting the specific
energy datum by 100 kJ/kg changed deposition by less than 4 × 10⁻¹³
in relative terms.

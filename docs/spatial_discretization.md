# Gas dynamics on cell faces

The 2D and 3D ideal-gas Euler and compressible Navier–Stokes solvers
select the inviscid discretization at build time. The choice applies to
regular and cut-cell fluxes. Viscous stresses, heat conduction, conservative
flux limiting, coarse–fine synchronization and SSPRK3 are shared.

```bash
conda activate hpc
cmake --preset release -B build/hybrid \
  -DKokkos_DIR="$PWD/extern_libs/install/kokkos/lib/cmake/Kokkos" \
  -DHELIOSK_MODEL=euler -DHELIOSK_DIM=3 \
  -DHELIOSK_GAS_SCHEME=HybridCentralWeno
cmake --build build/hybrid --target heliosk --parallel 2
./build/hybrid/heliosk examples/sod.yaml
```

| `HELIOSK_GAS_SCHEME` | Face discretization | Ghost cells |
| --- | --- | ---: |
| `Weno7JS` (default) | Primitive WENO7-JS, PVRS speeds and HLLC-LM | 4 |
| `CharacteristicWeno5Z` | Characteristic WENO5-Z, PVRS speeds and HLLC-LM | 3 |
| `AllSpeedHLLC` | Primitive WENO7-JS, Roe wave bounds and a pressure-sensitive HLLC-LM/HLLE blend | 4 |
| `HybridCentralWeno` | Six-point central flux in smooth flow, characteristic WENO or first-order states with the all-speed solver elsewhere | 3 |
| `KineticEnergyPreserving` | Symmetric two-point flux for resolved smooth flows | 1 |
| `EntropyStable` | Two-point flux with local Lax–Friedrichs dissipation, first order | 1 |

The separate two-phase and sharp-interface models keep their own schemes.
Laser cases using `hydro_scheme: pcm_hlle` explicitly select first-order HLLE.
All modes use an acoustic CFL limit. Low-Mach correction changes numerical
dissipation without changing the time integration.

## Characteristics and shock detection

The arithmetic mean of the two adjacent primitive states defines a common
sound speed and acoustic impedance for both traces. Nonlinear WENO weights
act on the two acoustic amplitudes, the density perturbation at constant
pressure and each transverse velocity. The face limiter acts on the
reconstructed primitive states after the inverse transformation.

The all-speed solver uses the maximum relative pressure jump
`J = |p_R − p_L| / (p_R + p_L)` across the face, its reconstructed traces
and each transverse neighbor of the two adjacent cells. It uses HLLC-LM
for `J ≤ 0.05`, HLLE for `J ≥ 0.25` and linear blending in between.
The transverse check adds shear dissipation next to grid-aligned shocks
to suppress odd–even decoupling. MPI overlap excludes the outer transverse
rows from the interior pass until their halos arrive.

The hybrid scheme uses the cell-based pressure jumps before reconstruction.
Its roughness measure is the largest absolute second difference in the
six-cell strip divided by the local sum with weights (1, 2, 1) for pressure
and density. For velocity the denominator is four times the sound speed
plus both absolute first differences. The first matching row wins.

| Condition | Treatment |
| --- | --- |
| `J ≥ 0.25` | Piecewise constant states and HLLE |
| `J ≥ 0.15` or roughness ≥ 0.05 | Characteristic WENO3-Z |
| `J ≥ 0.05` or roughness ≥ 0.005 | Characteristic WENO5-Z |
| Otherwise | Central flux differencing |

## Physical boundaries

A truncated central stencil can reflect an outgoing acoustic wave even
when the ghost states satisfy a characteristic far-field condition. On the
three faces nearest a physical boundary, the hybrid scheme uses
characteristic WENO3-Z or the first-order shock treatment. The two-point
kinetic-energy-preserving scheme adds the same dissipation as the entropy
stable flux at the boundary, then tapers it by `(1 − d / w)²` over the
next faces. Here `d` counts cells from the boundary and `w` is four cells
or the block width, whichever is smaller. Dissipation vanishes at `d ≥ w`.
These closures leave periodic seams, internal block faces and MPI
interfaces unchanged.

## Energy and entropy properties

The symmetric Ranocha flux uses logarithmic means of density and inverse
temperature. Its momentum flux equals the mass flux times the arithmetic
mean velocity plus the normal pressure term. This preserves the discrete
kinetic energy balance including pressure work. Use the undamped mode for
smooth flows. For shocks, choose a dissipative scheme.

For ideal-gas entropy variables `v`, the two-point flux satisfies
`[v] · F = [ρ u_n]`, where brackets denote the right value minus the left.
The entropy-stable variant subtracts `λ [U] / 2` with the maximum local
acoustic signal speed `λ`, giving a nonpositive entropy residual.

The central branch sums symmetric pairs crossing each face at separations
one, two and three with weights `3/2`, `−3/10` and `1/30`, respectively.
This gives sixth-order centered differencing for equally spaced point
values. The two-point identities apply to the inviscid semidiscrete
operator on a uniform periodic mesh. Switching stencils, physical
boundaries, limiting, AMR transfer and time stepping can change the
balances and the observed order of accuracy.

The [gas flux tests](../test/finite_volume/test_gas_flux.cpp) check these
identities, smooth-wave convergence, characteristic traces, shock sensing,
physical boundary closures and low-Mach scaling. The
[acoustic pulse test](../test/boundary/test_physical_boundary.cpp) measures
the residual after a wave has left the domain. The
[overlap tests](../test/finite_volume/test_flux_divergence.cpp)
compare split MPI face evaluations against a complete halo exchange.

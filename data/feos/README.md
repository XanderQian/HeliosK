# Single-temperature Sn equilibrium table

Run the generator from the HeliosK root. The solver itself needs only
`sn_pte.bin` and never links FEOS.

```bash
conda activate hpc
export CUDA_VISIBLE_DEVICES=''
./scripts/generate_sn_feos.sh
```

The script builds the unmodified **Frankfurt FEOS 16.7** library in a
temporary directory using `$FEOS_ROOT/Code`. The default root is
`~/flash-work/issue154/FEOS`. This checkout lacks the release's
`EOS-Data` directory. If `$FEOS_ROOT/EOS-Data/FEOS_TF-Table_1197.dat` is
absent, the script extracts only the hydrogen Thomas–Fermi table from
`$FEOS_ARCHIVE` (default `~/flash-work/issue134/FEOS.tar.gz`). It verifies
the table's SHA-256 digest before use. Both inputs are local. The upstream
[FEOS release](https://doi.org/10.17632/6vjsv6v48p.1) is GPLv3 or later.

## Material calibration

The distributed 2160 entry describes Sn at 7700 kg/m³ and about 300 K.
It puts 6900 kg/m³ on the liquid–vapor plateau at 505 K. To start in
liquid, [sn.dat](sn.dat) sets the zero-pressure point to 6900 kg/m³ and
504.999959 K and assumes an isothermal bulk modulus of 40 GPa. The small
temperature offset places the initial 505 K state just on the liquid side
of saturation, at about 100 Pa. These are model choices. The atomic
weight (118.69), nuclear charge (50), cohesive energy (2.552 MJ/kg), and
soft-sphere exponents (0.5 and 2.0) retain FEOS 2160 values.

[The generator](../../tools/generate_sn_feos.cpp) calls `FEOS_Init_Mat`
with both Maxwell construction and soft-sphere correction enabled. It
requires a reliable Maxwell solution at every subcritical temperature
knot. Near the critical point the grid spans 5405 to 5470 K in one
interval because the upstream Maxwell solve can fail to bracket roots
inside this interval. `FEOS_Get_Crit_Point` returns 5504.74 K,
599.47 kg/m³ and 68.846 MPa. `FEOS_Get_Binodal` supplies the coexisting
densities for interpolation and the vapor mass fraction diagnostic.

`FEOS_Get_EOS` with task 0 and Maxwell flag 1 returns total matter
pressure, specific energy and charge, including the latent heat on
coexistence isotherms. A uniform +100 kJ/kg energy datum keeps cold
states positive without changing energy differences. The table has no
radiation energy. The charge in a coexistence cell is a mass-weighted
optical approximation, as discussed in FEOS manual §12.2. At 505 K and
6900 kg/m³, the solver gives 99.15 Pa, 100000.009 J/kg, 2466.96 m/s,
charge 3.519 and heat capacity 215.74 J/(kg K).

## Interpolation and layout

Density spans 10⁻¹⁰ to 20,000 kg/m³ (528 nodes). Temperature spans 320 to
10⁸ K (391 nodes). The table and loader reject nonmonotone isochores and
decreasing isothermal pressure. On each isotherm, pressure varies linearly
with density between knots. Specific energy and mean charge vary linearly
with specific volume. The loader reconstructs a constant-pressure Maxwell
line through the first and last coexistence knots. Near the critical point,
when only one knot remains, the specific-volume slope comes from its
lower-density neighbor. The last coexistence interval ends at the FEOS
critical point.

The solver inserts saturated liquid and vapor states at the edges of the
Maxwell line. At fixed density, the crossing of either moving boundary
splits the temperature interval. This preserves constant pressure and the
volume lever rule throughout coexistence. The same linear segments in
temperature serve both forward and inverse lookups. Heat capacity is the
energy slope, with the right derivative at interior temperature knots.
The solver differentiates the interpolated pressure and energy along
`de = P dρ / ρ²` to obtain the acoustic speed
`c_s² = (∂P/∂ρ)_T + (∂P/∂T)_ρ [P / ρ² − (∂e/∂ρ)_T] / c_v`.
The original nodal sound speed and heat capacity remain in the binary
for validation.

Hydrodynamic admissibility checks density and internal energy against
the table bounds. Individual lookups saturate at the nearest edge.

The little-endian binary starts with eight bytes `SnPTE01\0`, followed
by two unsigned 32-bit counts `nr, nt`. The remainder uses IEEE binary64
values in SI. In order, these are the critical temperature, density and
pressure, the density axis (`nr`), temperature axis (`nt`), saturated
liquid and vapor densities (each `nt`), then `nr × nt` records of
`P, e, c_s, Zbar, c_v`, temperature varying fastest. The saturated
densities coincide at the critical density above the critical point.

## Model references

- S. Faik, A. Tauschwitz and I. Iosilevskiy, [The equation of state
  package FEOS for high energy density matter](https://doi.org/10.1016/j.cpc.2018.01.008),
  *Comput. Phys. Commun.* **227**, 117–125 (2018).
- A. Kemp and J. Meyer-ter-Vehn, *Nucl. Instrum. Methods Phys. Res. A*
  **415**, 674–676 (1998).
- R. M. More et al., [A new quotidian equation of state (QEOS) for hot
  dense matter](https://doi.org/10.1063/1.866963), *Phys. Fluids* **31**,
  3059 (1988).

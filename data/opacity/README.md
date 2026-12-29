# Tin opacity tables

These are unmodified copies of `CULPPAMR3D/data/opacity/sn8.bin` and
`sn20.bin` supplied with this case. The original `tin.py` describes a
semi-empirical LTE spectrum calibrated against gray moments from Yan et al.
(2024, DOI 10.1063/5.0226453). Its unresolved bands are unsuitable for
line-resolved spectral diagnostics.

The reader in `src/radiation/opacity.cpp` uses little-endian data. Both
tables span 0.05–50 eV and 1e-5–1e3 kg/m³ on logarithmic axes. Outside
those bounds it holds the nearest mass opacity fixed. The actual cell
density still multiplies the mass opacity. Group emission uses the local
temperature, including when the opacity is clamped.

- `SN8LTE01` stores the temperature and density counts as uint32. The
  eight bands have lower edges 0, 3.5, 7.344, 25, 65, 85, 100 and 200 eV.
- `SNMGFLD1` stores temperature, density, group and mean counts as uint32,
  then the temperature and density bounds and all group edges as float64.
  The first edge must be zero. The last band includes the entire Wien tail.

Both payloads are C-order float64 natural logarithms of m²/kg, indexed by
temperature, density, mean and group. Two means specify the LTE Planck
and Rosseland values. Three specify absorption, emission and Rosseland
values separately.

The original local generator can write additional group counts. Run
`python tin.py --groups N --build --output PATH` in its source directory
with NumPy and the associated CULPPAMR3D data files available. Set
`radiation.opacity_table` to that path. Omit `radiation.groups` to infer
the count from the file.

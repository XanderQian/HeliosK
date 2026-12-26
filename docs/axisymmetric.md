# Axisymmetric compressible flow

Use a 2D build of `euler`, `navier_stokes`, `two_phase` or `sharp_interface`
for a body of revolution with zero azimuthal velocity. The first mesh
coordinate is axial distance $z$ and the second is radius $r$. The output
is a meridional slice. The default coordinate system remains Cartesian.

```yaml
mesh:
  coordinates: axisymmetric
  low: [0, 0]
  high: [1, 0.5]
  ncells: [128, 64]
  periodic: [false, false]
boundary:
  y_lo: symmetry
  y_hi: zero_gradient
```

The radial lower bound must be zero. The axis defaults to symmetry and
mirrors radial momentum with odd parity. Other components use even parity.
Choose blocks wide enough to fill the reflected stencil. Cartesian immersed
cut cells, swirl and the 3D incompressible VOF solver are outside this mode.

## Finite-volume balance

Each cell represents a complete ring. For center radius $r$ and radial
faces $r_\pm = r \pm \Delta r/2$ the volume is
$V = 2\pi r\,\Delta r\,\Delta z$. Axial and radial face areas are
$2\pi r\,\Delta r$ and $2\pi r_\pm\,\Delta z$.
The inner radial face of the first row has zero area. The radial contribution
to the residual of each conserved quantity is

$$
-\frac{F_{r,+}-F_{r,-}}{\Delta r}
-\frac{(F_{r,+}+F_{r,-})/2-S}{r}.
$$

Only radial momentum has $S=p-\tau_{\theta\theta}$. This form cancels
constant pressure before division by radius. The viscous stress includes
the circumferential strain $u_r/r$, with its regular derivative limit on
the axis. The CFL bound uses the outer radial area divided by cell volume.
The Cartesian face limiter alone cannot guarantee positivity for the
geometric source. Each stage checks the resulting cell state and reports
inadmissible updates without a time-step retry.

AMR uses ring volumes to average fine cells and axial face areas to
synchronize fluxes. Linear refinement removes the volume-weighted mean
of the child increments. This preserves the parent integral even next
to the axis. For a full-domain integral of plotted data, weight each
leaf cell by $V$.

## Drops and laser heating

The [spherical drop](../examples/axisymmetric_drop.yaml) uses the Allaire
model. Set the drop center on the axis and its translational radial velocity
to zero. The conservative level set and ghost fluid models include both
principal curvatures, so a sphere of radius $R$ has
$p_\mathrm{liquid}-p_\mathrm{gas}=2\sigma/R$. The optional strain rate $a$
imposes $u_z=-2a(z-z_c)$ and $u_r=ar$ in the liquid. The ghost fluid
diagnostic fraction includes the first radial moment of the reconstructed cut.

The [coaxial laser](../examples/axisymmetric_laser.yaml) uses Euler. Beam
power is the total in watts. Both lens and target centers lie on the axis.
Uniform samples correspond to equal areas of the circular aperture.
Rays that cross the axis continue with reversed radial velocity. Deposited
energy density and the power audit use the same ring volume. Azimuthal
beam modes require a 3D run.

```bash
./build/euler-2d/heliosk examples/axisymmetric_laser.yaml
./build/two-phase-2d/heliosk examples/axisymmetric_drop.yaml
```

The [regression tests](../test/finite_volume/test_axisymmetric.cpp) check
radial expansion, viscous work, AMR conservation, ring quadrature, and the
curvature and pressure jump of a sphere.

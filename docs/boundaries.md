# Compressible flow boundaries

The ideal-gas Euler and Navier–Stokes solvers support the open boundaries,
profiles and damping layers below. The two-phase models retain their own
boundary choices. These settings apply to the faces of the computational
domain. Immersed solids have separate [wall conditions](guide.md).

Set each face in `boundary` using `x_lo`, `x_hi`, `y_lo`, `y_hi` and, in 3D,
`z_lo`, `z_hi`. Both faces of a periodic axis must agree with `mesh.periodic`.
Nonperiodic faces default to `zero_gradient` except for the symmetry axis
of an axisymmetric mesh. Primitive variables are ordered as
`[rho, u, v, p]` or `[rho, u, v, w, p]`. The gas constant is one, so
temperature is pressure divided by density.

## Inlets and outlets

A subsonic channel can use a reservoir at the inlet and static pressure at
the outlet. The optional direction points into the domain and defaults to
the inward normal.

```yaml
boundary:
  x_lo: total_inlet
  x_lo_total_pressure: 1.1
  x_lo_total_temperature: 1.0
  x_lo_direction: [1.0, 0.0]
  x_hi: pressure_outlet
  x_hi_pressure: 1.0
  y_lo: symmetry
  y_hi: symmetry
```

For outward normal velocity $u_n$ and sound speed $c$, the open boundary
takes $u_n+2c/(\gamma-1)$ from the adjacent fluid cell at a subsonic face.
A supersonic outflow extrapolates all variables.

| Condition | Additional keys for face `x_lo` | Behavior |
|---|---|---|
| `total_inlet` or `subsonic_inlet` | `x_lo_total_pressure`, `x_lo_total_temperature` | Solve for the speed along the prescribed direction using stagnation enthalpy. Limit the solution to the interval from rest to Mach one. |
| `pressure_outlet` or `subsonic_outlet` | `x_lo_pressure` | Continue the interior entropy and tangential velocity to the prescribed static pressure. Limit an expanding outflow to sonic speed. |
| `characteristic_farfield` or `non_reflecting` | `x_lo_prim` | Take the incoming acoustic invariant from the specified exterior. Entropy and tangential velocity come from the upwind side. Supersonic inflow takes the full exterior state. |
| `supersonic_inlet` | `x_lo_prim` | Specify all primitive variables. The normal velocity must point inwards and exceed the sound speed. |
| `supersonic_outlet` or `zero_gradient` | — | Copy the closest interior state into all ghost layers. |
| `fixed_value` | `x_lo_prim` | Impose a full state independent of the local Mach number. |

Use `characteristic_farfield` at an outlet likely to experience backflow.
A pressure outlet alone cannot supply an incoming flow's entropy or tangential
velocity. The non-reflecting approximation treats waves normal to the face.
Oblique waves, transverse variations and finite resolution can produce
residual reflections.

## Walls and profiles

`symmetry` and `wall` reverse only normal velocity. For a moving lid in a
viscous calculation use `moving_wall` with a tangential velocity.
The mesh stays fixed. This condition is adiabatic. For a prescribed wall
temperature use `noslip_isothermal` and supply `y_hi_temperature`, for example.
Both `noslip_adiabatic` and `noslip_isothermal` accept a velocity or default
to a stationary wall. If a cold wall would produce a nonpositive ghost
temperature by linear reflection, the solver reflects the logarithm of
temperature in that layer. On thin axes it fills the layers from the
inside out so that repeated reflections have valid donors.

```yaml
boundary:
  y_hi: moving_wall
  y_hi_profile: [[0, 0, 0], [0.1, 1, 0]]
```

Replace the constant data with a face's `_profile` to ramp a boundary in time.
Use at least two rows with strictly increasing times. Each row contains time
followed by the full primitive state, the outlet pressure, the two reservoir
quantities $(p_0,T_0)$, or the wall velocity vector as appropriate.
Wall temperature and reservoir direction stay fixed. Each Runge–Kutta stage
linearly interpolates these values and uses the nearest endpoint outside the
table. Choose steps small enough to resolve the shortest imposed ramp.

## Sponge layers

The [2D pulsed inlet](../examples/pulsed_inlet_2d.yaml) launches a density
pulse at Mach 3. Run it with a 2D Euler build.

```sh
./build/release/heliosk examples/pulsed_inlet_2d.yaml
```

Each `_sponge` mapping specifies a physical `width`, a positive `rate` in
inverse time and a reference `prim`. At cell-center distance $d$ from that
face, add the following source to the conserved state $U$ at every stage.

$$
S=\mathrm{rate}\,\max(0,1-d/\mathrm{width})^2(U_{\mathrm{ref}}-U).
$$

Overlapping layers add their sources. The explicit stability limit adds
the sum of the specified rates to the inverse hydrodynamic time step. Sponge layers exchange mass, momentum
and energy with their reference state. They require a nonperiodic face
and a mesh without immersed solids. Runs with profiles or sponge layers use
the regular Runge–Kutta path with CUDA Graph capture disabled.

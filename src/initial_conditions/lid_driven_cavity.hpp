//---------------------------------------------------------------------------//
/*!
  \file lid_driven_cavity.hpp
  \brief Quiescent low-Mach initial state for the lid-driven cavity.

  The cavity is impulsively started: the interior is initially uniform and at
  rest, while the tangential lid velocity is imposed through a moving no-slip
  boundary state. The reference density, velocity, and length are unity; the
  Reynolds number is therefore controlled directly by the configured shear
  viscosity. A large background pressure keeps the compressible solver in the
  low-Mach regime (for gamma = 1.4, p = 100 gives c ~= 11.8 and Ma_lid ~=
  0.085).
*/
#ifndef HELIOSK_INITIAL_CONDITIONS_LID_DRIVEN_CAVITY_HPP
#define HELIOSK_INITIAL_CONDITIONS_LID_DRIVEN_CAVITY_HPP

#include "initial_conditions/cell_state.hpp"
#include "model/conservation_laws.hpp"

namespace heliosk
{
namespace initial_conditions
{
template <class M>
    requires model::EulerFluxModel<M>
struct LidDrivenCavity
{
    using ModelType = M;
    using Params = typename M::Params;

    Scalar density = Scalar( 1.0 );
    Scalar pressure = Scalar( 100.0 );

    KOKKOS_INLINE_FUNCTION void
    operator()( const Kokkos::Array<Scalar, Dim>& /*x*/,
                const Kokkos::Array<Scalar, Dim>& /*xi*/, Scalar* U,
                const Params& params ) const noexcept
    {
        using PrimitiveIndex = typename M::PrimitiveIndex;
        Scalar P[M::nprim()]{};
        P[PrimitiveIndex::rho] = density;
        P[PrimitiveIndex::p] = pressure;
        M::primToCons( P, U, params );
    }
};

} // namespace initial_conditions
} // namespace heliosk

#endif // end HELIOSK_INITIAL_CONDITIONS_LID_DRIVEN_CAVITY_HPP

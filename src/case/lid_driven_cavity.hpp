#ifndef HELIOSK_CASE_LID_DRIVEN_CAVITY_HPP
#define HELIOSK_CASE_LID_DRIVEN_CAVITY_HPP

#include "case/case_base.hpp"
#include "model/model.hpp"

namespace heliosk
{
namespace cases
{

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
template <class M>
    requires( model::UsesEulerFlux<M>::value && model::PhysicalModel<M> )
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
        using PIdx = typename M::PIdx;
        Scalar P[M::nprim()]{};
        P[PIdx::rho] = density;
        P[PIdx::p] = pressure;
        M::primToCons( P, U, params );
    }
};

} // namespace cases
} // namespace heliosk

#endif // end HELIOSK_CASE_LID_DRIVEN_CAVITY_HPP

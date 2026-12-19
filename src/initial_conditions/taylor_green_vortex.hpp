//---------------------------------------------------------------------------//
/*!
  \file taylor_green_vortex.hpp
  \brief Periodic three-dimensional Taylor-Green vortex initial state.

  The reference density and velocity are unity. The constant background
  pressure sets the reference Mach number to 0.1 (the HiOCFD C3.5
  specification) while the standard Taylor-Green pressure variation is
  superimposed:

    u = sin(x) cos(y) cos(z),
    v = -cos(x) sin(y) cos(z),
    w = 0,
    p = p0 + rho0/16 (cos(2x) + cos(2y)) (cos(2z) + 2).
*/
#ifndef HELIOSK_INITIAL_CONDITIONS_TAYLOR_GREEN_VORTEX_HPP
#define HELIOSK_INITIAL_CONDITIONS_TAYLOR_GREEN_VORTEX_HPP

#include "initial_conditions/cell_state.hpp"
#include "model/conservation_laws.hpp"

namespace heliosk
{
namespace initial_conditions
{
template <class M>
    requires model::EulerFluxModel<M>
struct TaylorGreenVortex
{
    using ModelType = M;
    using Params = typename M::Params;

    Scalar density = Scalar( 1.0 );
    Scalar velocity = Scalar( 1.0 );
    // c0 = sqrt(gamma p0 / rho0) = 10 for gamma = 1.4: reference Mach 0.1,
    // matching the HiOCFD C3.5 Taylor-Green specification.
    Scalar pressure = Scalar( 71.42857142857143 );

    KOKKOS_INLINE_FUNCTION void
    operator()( const Kokkos::Array<Scalar, Dim>& x,
                const Kokkos::Array<Scalar, Dim>& /*xi*/, Scalar* U,
                const Params& params ) const noexcept
    {
        using PrimitiveIndex = typename M::PrimitiveIndex;
        Scalar P[M::nprim()]{};
        P[PrimitiveIndex::rho] = density;

        if constexpr ( Dim == 3 )
        {
            const Scalar cx = Kokkos::cos( x[0] );
            const Scalar sx = Kokkos::sin( x[0] );
            const Scalar cy = Kokkos::cos( x[1] );
            const Scalar sy = Kokkos::sin( x[1] );
            const Scalar cz = Kokkos::cos( x[2] );

            P[PrimitiveIndex::u] = velocity * sx * cy * cz;
            P[PrimitiveIndex::u + 1] = -velocity * cx * sy * cz;
            P[PrimitiveIndex::u + 2] = Scalar( 0.0 );
            P[PrimitiveIndex::p] =
                pressure +
                density * velocity * velocity / Scalar( 16.0 ) *
                    ( Kokkos::cos( Scalar( 2.0 ) * x[0] ) +
                      Kokkos::cos( Scalar( 2.0 ) * x[1] ) ) *
                    ( Kokkos::cos( Scalar( 2.0 ) * x[2] ) + Scalar( 2.0 ) );
        }

        M::primToCons( P, U, params );
    }
};

} // namespace initial_conditions
} // namespace heliosk

#endif // end HELIOSK_INITIAL_CONDITIONS_TAYLOR_GREEN_VORTEX_HPP

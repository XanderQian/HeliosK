#ifndef HELIOSK_IBM_WALL_RIEMANN_HPP
#define HELIOSK_IBM_WALL_RIEMANN_HPP

#include <Kokkos_Core.hpp>

#include "model/euler_model.hpp"
#include "types.hpp"

namespace heliosk
{
namespace ibm
{

//---------------------------------------------------------------------------//
/*!
  \file wall_riemann.hpp
  \brief Closed-form exact 1D solid-wall Riemann solver for ideal gas Euler.

  Evaluates the exact interface pressure p* from the local 1D symmetric Riemann
  problem normal to an impermeable rigid wall (unit normal n_wall pointing from
  solid into fluid), covering both shock compression (u_n < 0) and rarefaction
  expansion / vacuum floor (u_n >= 0) without iteration.
*/
template <class ModelType, class SoundSpeedType>
    requires model::UsesEulerFlux<ModelType>::value
struct ExactWallRiemann
{
    using Params = typename ModelType::Params;
    using PIdx = typename ModelType::PIdx;
    using CIdx = typename ModelType::CIdx;

    //! Compute exact rigid-wall contact pressure p* given primitive fluid state
    //! P, unit normal n_wall (solid -> fluid), and normal wall velocity
    //! vn_wall.
    template <std::size_t NSD>
    KOKKOS_INLINE_FUNCTION static Scalar
    wallPressure( const Scalar* P, const Scalar* n_wall, const Params& params,
                  const Scalar vn_wall = Scalar( 0.0 ) ) noexcept
    {
        const Scalar rho = P[PIdx::rho];
        const Scalar p = P[PIdx::p];
        if ( rho <= Scalar( 1.0e-14 ) || p <= Scalar( 1.0e-14 ) )
            return Scalar( 1.0e-13 );

        Scalar un = -vn_wall;
        for ( std::size_t d = 0; d < NSD; ++d )
            un += P[PIdx::u + d] * n_wall[d];

        const Scalar c = SoundSpeedType::evaluate( P, params );
        if ( c <= Scalar( 1.0e-14 ) )
            return Kokkos::fmax( p, Scalar( 1.0e-13 ) );

        const Scalar gamma = params.gamma;
        Scalar p_star = p;
        if ( un < Scalar( 0.0 ) )
        {
            const Scalar mn = -un / c;
            const Scalar gp1 = gamma + Scalar( 1.0 );
            const Scalar z = Scalar( 0.25 ) * gamma * mn *
                             ( gp1 * mn + Kokkos::sqrt( gp1 * gp1 * mn * mn +
                                                        Scalar( 16.0 ) ) );
            p_star = p * ( Scalar( 1.0 ) + z );
        }
        else
        {
            const Scalar fac = Kokkos::fmax(
                Scalar( 0.0 ), Scalar( 1.0 ) - Scalar( 0.5 ) *
                                                   ( gamma - Scalar( 1.0 ) ) *
                                                   ( un / c ) );
            const Scalar exponent =
                ( Scalar( 2.0 ) * gamma ) / ( gamma - Scalar( 1.0 ) );
            p_star = p * Kokkos::pow( fac, exponent );
        }
        return Kokkos::fmax( p_star, Scalar( 1.0e-13 ) );
    }

    //! Evaluate rigid-wall force/energy flux contribution F_wall added as
    //! +(wall_area / cell_vol) * F_wall to cell RHS.
    template <std::size_t NSD>
    KOKKOS_INLINE_FUNCTION static void
    wallFlux( const Scalar* P, const Scalar* n_wall, const Params& params,
              Scalar* flux_out, const Scalar vn_wall = Scalar( 0.0 ) ) noexcept
    {
        const Scalar p_star = wallPressure<NSD>( P, n_wall, params, vn_wall );
        flux_out[CIdx::rho] = Scalar( 0.0 );
        for ( std::size_t d = 0; d < NSD; ++d )
            flux_out[CIdx::rhou + d] = p_star * n_wall[d];
        flux_out[CIdx::E] = p_star * vn_wall;
    }
};

} // namespace ibm
} // namespace heliosk

#endif // end HELIOSK_IBM_WALL_RIEMANN_HPP

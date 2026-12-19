//---------------------------------------------------------------------------//
/*!
  \file wall_riemann.hpp
  \brief Rigid-wall pressure and viscous traction for a stationary solid.

  Evaluates the exact interface pressure p* from the local 1D symmetric Riemann
  problem normal to an impermeable rigid wall (unit normal n_wall pointing from
  solid into fluid), covering both shock compression (u_n < 0) and rarefaction
  expansion / vacuum floor (u_n >= 0) without iteration.
*/
#ifndef HELIOSK_IBM_WALL_RIEMANN_HPP
#define HELIOSK_IBM_WALL_RIEMANN_HPP

#include <Kokkos_Core.hpp>

#include "math/precision.hpp"
#include "model/euler_model.hpp"

namespace heliosk
{
namespace ibm
{
template <class ModelType, class SoundSpeedType>
    requires model::EulerFluxModel<ModelType>
struct ExactWallRiemann
{
    using Params = typename ModelType::Params;
    using PrimitiveIndex = typename ModelType::PrimitiveIndex;
    using ConservedIndex = typename ModelType::ConservedIndex;

    //! Compute exact rigid-wall contact pressure p* given primitive fluid state
    //! P, unit normal n_wall (solid -> fluid), and normal wall velocity
    //! vn_wall.
    template <std::size_t NSD>
    KOKKOS_INLINE_FUNCTION static Scalar
    wallPressure( const Scalar* P, const Scalar* n_wall, const Params& params,
                  const Scalar vn_wall = Scalar( 0.0 ) ) noexcept
    {
        const Scalar rho = P[PrimitiveIndex::rho];
        const Scalar p = P[PrimitiveIndex::p];
        if ( rho <= Scalar( 1.0e-14 ) || p <= Scalar( 1.0e-14 ) )
            return Scalar( 1.0e-13 );

        Scalar un = -vn_wall;
        for ( std::size_t d = 0; d < NSD; ++d )
            un += P[PrimitiveIndex::u + d] * n_wall[d];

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
        flux_out[ConservedIndex::rho] = Scalar( 0.0 );
        for ( std::size_t d = 0; d < NSD; ++d )
            flux_out[ConservedIndex::rhou + d] = p_star * n_wall[d];
        flux_out[ConservedIndex::E] = p_star * vn_wall;
    }
};

//---------------------------------------------------------------------------//
/*!
  \brief First-order wall distance for a cut volume with conservative mixing.

  Approximate the fluid portion by a slab of thickness alpha * h_n, with
  h_n the grid spacing along the normal in the cell metric. A small donor
  shares a state with its fluid neighbor, so use the centroid of the slab
  plus one full neighbor. This is exact for an axis-aligned planar wall
  with one full recipient and stays finite for a vanishing donor volume.
*/
template <std::size_t NSD>
KOKKOS_INLINE_FUNCTION Scalar inverseWallDistance(
    const Scalar* normal, const Kokkos::Array<Scalar, NSD>& inv_dx,
    Scalar alpha, bool mixed ) noexcept
{
    Scalar metric = 0;
    for ( std::size_t d = 0; d < NSD; ++d )
    {
        const Scalar nd = normal[d] * inv_dx[d];
        metric += nd * nd;
    }
    const Scalar thickness = mixed ? 1 + alpha : alpha;
    return 2 * Kokkos::sqrt( metric ) / thickness;
}

//! The wall normal points into the fluid, so viscous traction enters the
//! volume RHS as -tau.n. A fixed adiabatic wall does no work and passes no
//! heat.
template <class ModelType>
    requires model::ViscousModel<ModelType>
KOKKOS_INLINE_FUNCTION void
addWallTraction( const Scalar* primitive, const Scalar* normal,
                 Scalar inv_distance, const typename ModelType::Params& params,
                 Scalar* flux ) noexcept
{
    // No slip fixes all tangential derivatives at zero on the wall.
    Scalar gradient[Dim][Dim];
    for ( std::size_t i = 0; i < Dim; ++i )
        for ( std::size_t j = 0; j < Dim; ++j )
            gradient[i][j] = primitive[ModelType::PrimitiveIndex::u + i] *
                             normal[j] * inv_distance;
    for ( std::size_t i = 0; i < Dim; ++i )
        for ( std::size_t j = 0; j < Dim; ++j )
            flux[ModelType::ConservedIndex::rhou + i] -=
                ModelType::viscousStress( gradient, j, i, params ) * normal[j];
}

} // namespace ibm
} // namespace heliosk

#endif // end HELIOSK_IBM_WALL_RIEMANN_HPP

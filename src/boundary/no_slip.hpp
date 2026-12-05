#ifndef HELIOSK_BOUNDARY_NO_SLIP_HPP
#define HELIOSK_BOUNDARY_NO_SLIP_HPP

#include <array>

#include "boundary/boundary.hpp"

namespace heliosk
{
namespace boundary
{

//---------------------------------------------------------------------------//
/*!
  \file no_slip.hpp
  \brief No-slip wall ghost filling across adaptive blocks.

  Ghost velocities are mirrored about the prescribed wall velocity,
      u_g = 2 u_wall - u_i,
  so linear interpolation to the wall face gives the imposed velocity and the
  compact face-normal viscous derivative has the correct one-sided scaling.
  Density is copied from the mirrored interior state. Adiabatic walls copy
  pressure as well; isothermal walls mirror temperature about the prescribed
  wall temperature and close pressure with p = rho T in the ideal-gas
  normalization R = 1.
*/
template <class Model, bool Isothermal, class FieldType, class MaskView,
          class LevelView>
void fillNoSlip(
    FieldType& field, const int dir, const int side,
    const std::array<Scalar, FieldType::num_space_dim>& wall_velocity,
    const Scalar wall_temperature, const typename Model::Params& params,
    const MaskView& phys_bc_masks, const LevelView& block_levels,
    const int target_level = -1 )
{
    using PIdx = typename Model::PIdx;
    constexpr std::size_t NSD = FieldType::num_space_dim;
    constexpr int ncons = Model::ncons();
    constexpr int nprim = Model::nprim();
    static_assert( FieldType::num_components == ncons,
                   "fillNoSlip: field component count mismatch" );
    using exec_space = typename FieldType::execution_space;

    Kokkos::Array<Scalar, NSD> wall_u;
    for ( std::size_t d = 0; d < NSD; ++d )
        wall_u[d] = wall_velocity[d];

    auto view = field.view();
    auto local_grid = field.layout()->localGrid();
    auto owned = local_grid->indexSpace(
        Cabana::Grid::Own(), Cabana::Grid::Cell(), Cabana::Grid::Local() );
    auto ghosted = local_grid->indexSpace(
        Cabana::Grid::Ghost(), Cabana::Grid::Cell(), Cabana::Grid::Local() );

    const int nblocks = local_grid->numLocalBlocks();
    const int owned_lo = static_cast<int>( owned.min( dir + 1 ) );
    const int owned_hi = static_cast<int>( owned.max( dir + 1 ) ) - 1;

    Kokkos::Array<long, NSD + 1> lo, hi;
    for ( std::size_t d = 0; d < NSD + 1; ++d )
    {
        lo[d] = ghosted.min( d );
        hi[d] = ghosted.max( d );
    }
    if ( side == 0 )
        hi[dir + 1] = owned.min( dir + 1 );
    else
        lo[dir + 1] = owned.max( dir + 1 );

    if ( nblocks == 0 || lo[dir + 1] >= hi[dir + 1] )
        return;

    const int face_idx = faceIndex( dir, side );
    using policy_t = Kokkos::MDRangePolicy<exec_space, Kokkos::Rank<NSD + 1>,
                                           Kokkos::IndexType<long>>;
    #if HELIOSK_DIM == 3
        Kokkos::parallel_for(
            "boundary_no_slip", policy_t( lo, hi ),
            KOKKOS_LAMBDA( const long b, const long i, const long j,
                           const long k ) {
                if ( phys_bc_masks( b, face_idx ) == 0 ||
                     ( target_level >= 0 &&
                       block_levels( b ) != target_level ) )
                {
                    return;
                }
                const long idx[3] = { i, j, k };
                const int g = static_cast<int>( idx[dir] );
                const int src_dir = ( side == 0 ) ? mirrorLow( g, owned_lo )
                                                  : mirrorHigh( g, owned_hi );
                long src[3] = { i, j, k };
                src[dir] = src_dir;

                Scalar inner[ncons], primitive[nprim], ghost_prim[nprim],
                    ghost[ncons];
                for ( int c = 0; c < ncons; ++c )
                    inner[c] = view( b, src[0], src[1], src[2], c );
                Model::consToPrim( inner, primitive, params );
                for ( int c = 0; c < nprim; ++c )
                    ghost_prim[c] = primitive[c];

                for ( std::size_t d = 0; d < NSD; ++d )
                    ghost_prim[PIdx::u + d] =
                        Scalar( 2.0 ) * wall_u[d] - primitive[PIdx::u + d];

                // Bind before constexpr-if: nvcc rejects extended-lambda
                // variables first captured inside constexpr branches.
                const Scalar wall_temp = wall_temperature;
                if constexpr ( Isothermal )
                {
                    const Scalar temperature_inner =
                        primitive[PIdx::p] / primitive[PIdx::rho];
                    const Scalar temperature_ghost =
                        Scalar( 2.0 ) * wall_temp - temperature_inner;
                    ghost_prim[PIdx::p] =
                        ghost_prim[PIdx::rho] * temperature_ghost;
                }

                Model::primToCons( ghost_prim, ghost, params );
                for ( int c = 0; c < ncons; ++c )
                    view( b, i, j, k, c ) = ghost[c];
            } );
    #else
        Kokkos::parallel_for(
            "boundary_no_slip", policy_t( lo, hi ),
            KOKKOS_LAMBDA( const long b, const long i, const long j ) {
                if ( phys_bc_masks( b, face_idx ) == 0 ||
                     ( target_level >= 0 &&
                       block_levels( b ) != target_level ) )
                {
                    return;
                }
                const long idx[2] = { i, j };
                const int g = static_cast<int>( idx[dir] );
                const int src_dir = ( side == 0 ) ? mirrorLow( g, owned_lo )
                                                  : mirrorHigh( g, owned_hi );
                long src[2] = { i, j };
                src[dir] = src_dir;

                Scalar inner[ncons], primitive[nprim], ghost_prim[nprim],
                    ghost[ncons];
                for ( int c = 0; c < ncons; ++c )
                    inner[c] = view( b, src[0], src[1], c );
                Model::consToPrim( inner, primitive, params );
                for ( int c = 0; c < nprim; ++c )
                    ghost_prim[c] = primitive[c];

                for ( std::size_t d = 0; d < NSD; ++d )
                    ghost_prim[PIdx::u + d] =
                        Scalar( 2.0 ) * wall_u[d] - primitive[PIdx::u + d];

                // Bind before constexpr-if: nvcc rejects extended-lambda
                // variables first captured inside constexpr branches.
                const Scalar wall_temp = wall_temperature;
                if constexpr ( Isothermal )
                {
                    const Scalar temperature_inner =
                        primitive[PIdx::p] / primitive[PIdx::rho];
                    const Scalar temperature_ghost =
                        Scalar( 2.0 ) * wall_temp - temperature_inner;
                    ghost_prim[PIdx::p] =
                        ghost_prim[PIdx::rho] * temperature_ghost;
                }

                Model::primToCons( ghost_prim, ghost, params );
                for ( int c = 0; c < ncons; ++c )
                    view( b, i, j, c ) = ghost[c];
            } );
    #endif
}

} // namespace boundary
} // namespace heliosk

#endif // end HELIOSK_BOUNDARY_NO_SLIP_HPP

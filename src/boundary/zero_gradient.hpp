#ifndef HELIOSK_BOUNDARY_ZERO_GRADIENT_HPP
#define HELIOSK_BOUNDARY_ZERO_GRADIENT_HPP

#include "boundary.hpp"

namespace heliosk
{
namespace boundary
{

//---------------------------------------------------------------------------//
/*!
  \file zero_gradient.hpp
  \brief Zero-gradient (outflow) ghost filling across adaptive blocks.

  Every ghost cell copies the nearest owned interior cell along the face
  normal: all components are advected out unchanged. Applied only to local
  blocks touching the physical domain boundary on (dir, side).
*/
template <class Model, class FieldType, class MaskView, class LevelView>
void fillZeroGradient( FieldType& field, const int dir, const int side,
                       const MaskView& phys_bc_masks,
                       const LevelView& block_levels,
                       const int target_level = -1 )
{
    constexpr std::size_t NSD = FieldType::num_space_dim;
    constexpr int ncons = Model::ncons();
    static_assert( FieldType::num_components == ncons,
                   "fillZeroGradient: field component count mismatch" );
    using exec_space = typename FieldType::execution_space;

    auto view = field.view();
    auto local_grid = field.layout()->localGrid();
    auto owned = local_grid->indexSpace(
        Cabana::Grid::Own(), Cabana::Grid::Cell(), Cabana::Grid::Local() );
    auto ghosted = local_grid->indexSpace(
        Cabana::Grid::Ghost(), Cabana::Grid::Cell(), Cabana::Grid::Local() );

    const int nblocks = local_grid->numLocalBlocks();
    const int donor = ( side == 0 )
                          ? static_cast<int>( owned.min( dir + 1 ) )
                          : ( static_cast<int>( owned.max( dir + 1 ) ) - 1 );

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
    if constexpr ( NSD == 3 )
    {
        Kokkos::parallel_for(
            "boundary_zero_gradient", policy_t( lo, hi ),
            KOKKOS_LAMBDA( const long b, const long i, const long j,
                           const long k ) {
                if ( phys_bc_masks( b, face_idx ) == 0 ||
                     ( target_level >= 0 &&
                       block_levels( b ) != target_level ) )
                {
                    return;
                }
                long src[3] = { i, j, k };
                src[dir] = donor;
                for ( int c = 0; c < ncons; ++c )
                    view( b, i, j, k, c ) =
                        view( b, src[0], src[1], src[2], c );
            } );
    }
    else
    {
        Kokkos::parallel_for(
            "boundary_zero_gradient", policy_t( lo, hi ),
            KOKKOS_LAMBDA( const long b, const long i, const long j ) {
                if ( phys_bc_masks( b, face_idx ) == 0 ||
                     ( target_level >= 0 &&
                       block_levels( b ) != target_level ) )
                {
                    return;
                }
                long src[2] = { i, j };
                src[dir] = donor;
                for ( int c = 0; c < ncons; ++c )
                    view( b, i, j, c ) = view( b, src[0], src[1], c );
            } );
    }
}

template <class Model, class FieldType>
void fillZeroGradient( FieldType& field, const int dir, const int side,
                       const int target_level = -1 )
{
    using mem_space = typename FieldType::memory_space;
    const auto& local_grid = *field.layout()->localGrid();
    const auto masks = impl::blockBoundaryMasks<mem_space>( local_grid );
    const auto levels = impl::blockLevels<mem_space>( local_grid );
    fillZeroGradient<Model>( field, dir, side, masks, levels, target_level );
}

} // namespace boundary
} // namespace heliosk

#endif // end HELIOSK_BOUNDARY_ZERO_GRADIENT_HPP

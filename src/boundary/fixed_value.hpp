#ifndef HELIOSK_BOUNDARY_FIXED_VALUE_HPP
#define HELIOSK_BOUNDARY_FIXED_VALUE_HPP

#include <array>

#include "boundary.hpp"

namespace heliosk
{
namespace boundary
{

//---------------------------------------------------------------------------//
/*!
  \file fixed_value.hpp
  \brief Fixed-value (Dirichlet/inflow) ghost filling across adaptive blocks.

  Every ghost cell of a physical boundary face is set to a prescribed
  conservative state, e.g. the far-field state of an inflow boundary.
*/
template <class Model, class FieldType, class MaskView, class LevelView>
void fillFixedValue( FieldType& field, const int dir, const int side,
                     const std::array<Scalar, Model::CIdx::ncons>& state,
                     const MaskView& phys_bc_masks,
                     const LevelView& block_levels,
                     const int target_level = -1 )
{
    constexpr std::size_t NSD = FieldType::num_space_dim;
    constexpr int ncons = Model::ncons();
    static_assert( FieldType::num_components == ncons,
                   "fillFixedValue: field component count mismatch" );
    using exec_space = typename FieldType::execution_space;

    Kokkos::Array<Scalar, ncons> fixed;
    for ( int m = 0; m < ncons; ++m )
        fixed[m] = state[m];

    auto view = field.view();
    auto local_grid = field.layout()->localGrid();
    auto owned = local_grid->indexSpace(
        Cabana::Grid::Own(), Cabana::Grid::Cell(), Cabana::Grid::Local() );
    auto ghosted = local_grid->indexSpace(
        Cabana::Grid::Ghost(), Cabana::Grid::Cell(), Cabana::Grid::Local() );

    const int nblocks = local_grid->numLocalBlocks();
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
            "boundary_fixed_value", policy_t( lo, hi ),
            KOKKOS_LAMBDA( const long b, const long i, const long j,
                           const long k ) {
                if ( phys_bc_masks( b, face_idx ) == 0 ||
                     ( target_level >= 0 &&
                       block_levels( b ) != target_level ) )
                {
                    return;
                }
                for ( int c = 0; c < ncons; ++c )
                    view( b, i, j, k, c ) = fixed[c];
            } );
    }
    else
    {
        Kokkos::parallel_for(
            "boundary_fixed_value", policy_t( lo, hi ),
            KOKKOS_LAMBDA( const long b, const long i, const long j ) {
                if ( phys_bc_masks( b, face_idx ) == 0 ||
                     ( target_level >= 0 &&
                       block_levels( b ) != target_level ) )
                {
                    return;
                }
                for ( int c = 0; c < ncons; ++c )
                    view( b, i, j, c ) = fixed[c];
            } );
    }
}

template <class Model, class FieldType>
void fillFixedValue( FieldType& field, const int dir, const int side,
                     const std::array<Scalar, Model::CIdx::ncons>& state,
                     const int target_level = -1 )
{
    using mem_space = typename FieldType::memory_space;
    const auto& local_grid = *field.layout()->localGrid();
    const auto masks = impl::blockBoundaryMasks<mem_space>( local_grid );
    const auto levels = impl::blockLevels<mem_space>( local_grid );
    fillFixedValue<Model>( field, dir, side, state, masks, levels,
                           target_level );
}

} // namespace boundary
} // namespace heliosk

#endif // end HELIOSK_BOUNDARY_FIXED_VALUE_HPP

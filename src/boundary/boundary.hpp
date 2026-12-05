#ifndef HELIOSK_BOUNDARY_BOUNDARY_HPP
#define HELIOSK_BOUNDARY_BOUNDARY_HPP

#include <cctype>
#include <cstddef>
#include <stdexcept>
#include <string>

#include <Cabana_Grid.hpp>
#include <Kokkos_Core.hpp>

#include "types.hpp"

namespace heliosk
{
namespace boundary
{

//---------------------------------------------------------------------------//
/*!
  \file boundary.hpp
  \brief Physical boundary condition types, parsing, and ghost geometry.

  Boundary filling happens after or interleaved with fillGhosts(): interior
  block exchange covers sibling/cross-rank ghosts, this module covers ghost
  cells at physical domain edges on non-periodic faces. Faces are indexed as
  2*dim + side with side 0 = low, 1 = high.
*/
enum class Type
{
    Periodic,
    Wall,
    ZeroGradient,
    FixedValue,
    Symmetry,
    NoSlipAdiabatic,
    NoSlipIsothermal
};

//! Parse a boundary type name, tolerant of case and separators.
inline Type parseType( std::string value )
{
    std::string key;
    for ( unsigned char c : value )
        if ( std::isalnum( c ) )
            key.push_back( (char)std::toupper( c ) );
    if ( key == "PERIODIC" )
        return Type::Periodic;
    if ( key == "WALL" )
        return Type::Wall;
    if ( key == "NOSLIP" || key == "NOSLIPWALL" || key == "NOSLIPADIABATIC" )
        return Type::NoSlipAdiabatic;
    if ( key == "NOSLIPISOTHERMAL" || key == "ISOTHERMALWALL" )
        return Type::NoSlipIsothermal;
    if ( key == "ZEROGRADIENT" || key == "OUTFLOW" || key == "NEUMANN" )
        return Type::ZeroGradient;
    if ( key == "FIXEDVALUE" || key == "DIRICHLET" || key == "INFLOW" )
        return Type::FixedValue;
    if ( key == "SYMMETRY" || key == "SLIPWALL" || key == "REFLECTIVE" )
        return Type::Symmetry;
    throw std::runtime_error( "unknown boundary type: " + value );
}

//! Face index of direction dim, side 0 = low / 1 = high.
constexpr int faceIndex( int dim, int side ) { return 2 * dim + side; }

//! Mirror of a ghost index across the low owned face in one direction.
//! lo is the first owned cell index in the local ghosted coordinates.
//! The first ghost layer lo-1 maps onto the first owned cell lo.
KOKKOS_INLINE_FUNCTION constexpr int mirrorLow( int ghost, int owned_lo )
{
    return 2 * owned_lo - 1 - ghost;
}

//! Mirror of a ghost index across the high owned face in one direction.
//! hi is the last owned cell index in the local ghosted coordinates.
KOKKOS_INLINE_FUNCTION constexpr int mirrorHigh( int ghost, int owned_hi )
{
    return 2 * owned_hi + 1 - ghost;
}

namespace impl
{

template <class MemorySpace, class LocalGridType>
Kokkos::View<int**, Kokkos::LayoutRight, MemorySpace>
blockBoundaryMasks( const LocalGridType& local_grid )
{
    constexpr std::size_t NSD = LocalGridType::num_space_dim;
    const auto& ggrid = local_grid.globalGrid();
    const int nlocal = ggrid.numLocalLeaves();
    Kokkos::View<int**, Kokkos::LayoutRight, MemorySpace> masks(
        "boundary_masks", nlocal, 2 * NSD );
    auto h = Kokkos::create_mirror_view( masks );
    for ( int b = 0; b < nlocal; ++b )
    {
        const auto& blk = ggrid.localLeaf( b );
        for ( int d = 0; d < static_cast<int>( NSD ); ++d )
        {
            for ( int side = 0; side < 2; ++side )
            {
                h( b, faceIndex( d, side ) ) =
                    ggrid.isPhysicalBoundary( blk, d, side ) ? 1 : 0;
            }
        }
    }
    Kokkos::deep_copy( masks, h );
    return masks;
}

template <class MemorySpace, class LocalGridType>
Kokkos::View<int*, MemorySpace> blockLevels( const LocalGridType& local_grid )
{
    const auto& ggrid = local_grid.globalGrid();
    const int nlocal = ggrid.numLocalLeaves();
    Kokkos::View<int*, MemorySpace> levels( "boundary_block_levels", nlocal );
    auto h = Kokkos::create_mirror_view( levels );
    for ( int b = 0; b < nlocal; ++b )
        h( b ) = ggrid.localLeaf( b ).level;
    Kokkos::deep_copy( levels, h );
    return levels;
}

} // namespace impl

} // namespace boundary
} // namespace heliosk

#endif // end HELIOSK_BOUNDARY_BOUNDARY_HPP

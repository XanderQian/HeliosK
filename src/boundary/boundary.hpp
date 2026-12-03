#ifndef HELIOSK_BOUNDARY_BOUNDARY_HPP
#define HELIOSK_BOUNDARY_BOUNDARY_HPP

#include <array>
#include <cctype>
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

  Boundary filling happens after fillGhosts(): halo exchange covers ghost
  cells across ranks, this module covers ghost cells at physical domain
  edges on non-periodic faces. Faces are indexed as 2*dim + side with
  side 0 = low, 1 = high.
*/
enum class Type
{
    Periodic,
    Wall,
    ZeroGradient,
    FixedValue,
    Symmetry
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
    if ( key == "WALL" || key == "NOSLIPWALL" )
        return Type::Wall;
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

} // namespace boundary
} // namespace heliosk

#endif // end HELIOSK_BOUNDARY_BOUNDARY_HPP

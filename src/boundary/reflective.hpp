#ifndef HELIOSK_BOUNDARY_REFLECTIVE_HPP
#define HELIOSK_BOUNDARY_REFLECTIVE_HPP

#include "boundary.hpp"

namespace heliosk
{
namespace boundary
{

//---------------------------------------------------------------------------//
/*!
  \file reflective.hpp
  \brief Reflective (wall/symmetry) ghost filling.

  Ghost states copy the mirrored interior cell with the normal momentum
  negated: density, energy and tangential momenta are unchanged. The fill
  covers every ghost layer of one face of a cell-centered conservative
  field and assumes the face is a physical domain boundary.
*/
template <class Model, class FieldType>
void fillReflective( FieldType& field, int dir, int side )
{
    using CIdx = typename Model::CIdx;
    constexpr std::size_t NSD = FieldType::num_space_dim;

    auto view = field.view();
    auto layout = field.layout();
    auto owned =
        layout->indexSpace( Cabana::Grid::Own(), Cabana::Grid::Local() );
    auto ghosted =
        layout->indexSpace( Cabana::Grid::Ghost(), Cabana::Grid::Local() );

    // Owned bounds along the normal direction, in local coordinates.
    const int lo = (int)owned.min( dir );
    const int hi = (int)owned.max( dir ) - 1;

    // Iterate the ghost slab of this face: full range in tangential
    // directions, ghost layers only along dir.
    Kokkos::Array<long, NSD + 1> min, max;
    for ( std::size_t d = 0; d < NSD + 1; ++d )
    {
        min[d] = ghosted.min( d );
        max[d] = ghosted.max( d );
    }
    if ( side == 0 )
        max[dir] = owned.min( dir );
    else
        min[dir] = owned.max( dir );

    using policy_t =
        Kokkos::MDRangePolicy<Kokkos::Rank<NSD + 1>, Kokkos::IndexType<long>>;
    if constexpr ( NSD == 3 )
    {
        Kokkos::parallel_for(
            "boundary_reflective", policy_t( min, max ),
            KOKKOS_LAMBDA( const long i, const long j, const long k,
                           const long c ) {
                long idx[3] = { i, j, k };
                const int g = (int)idx[dir];
                const int src_dir =
                    side == 0 ? mirrorLow( g, lo ) : mirrorHigh( g, hi );
                long src[3] = { i, j, k };
                src[dir] = src_dir;
                Scalar v = view( src[0], src[1], src[2], c );
                if ( c == CIdx::rhou + dir )
                    v = -v;
                view( i, j, k, c ) = v;
            } );
    }
    else
    {
        Kokkos::parallel_for(
            "boundary_reflective", policy_t( min, max ),
            KOKKOS_LAMBDA( const long i, const long j, const long c ) {
                long idx[2] = { i, j };
                const int g = (int)idx[dir];
                const int src_dir =
                    side == 0 ? mirrorLow( g, lo ) : mirrorHigh( g, hi );
                long src[2] = { i, j };
                src[dir] = src_dir;
                Scalar v = view( src[0], src[1], c );
                if ( c == CIdx::rhou + dir )
                    v = -v;
                view( i, j, c ) = v;
            } );
    }
}

} // namespace boundary
} // namespace heliosk

#endif // end HELIOSK_BOUNDARY_REFLECTIVE_HPP

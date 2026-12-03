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
  \brief Zero-gradient (outflow) ghost filling.

  Every ghost cell copies the nearest owned interior cell along the face
  normal: all components are advected out unchanged. Assumes the face is
  a physical domain boundary.
*/
template <class Model, class FieldType>
void fillZeroGradient( FieldType& field, int dir, int side )
{
    constexpr std::size_t NSD = FieldType::num_space_dim;

    auto view = field.view();
    auto layout = field.layout();
    auto owned =
        layout->indexSpace( Cabana::Grid::Own(), Cabana::Grid::Local() );
    auto ghosted =
        layout->indexSpace( Cabana::Grid::Ghost(), Cabana::Grid::Local() );

    const int donor =
        side == 0 ? (int)owned.min( dir ) : (int)owned.max( dir ) - 1;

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
            "boundary_zero_gradient", policy_t( min, max ),
            KOKKOS_LAMBDA( const long i, const long j, const long k,
                           const long c ) {
                long src[3] = { i, j, k };
                src[dir] = donor;
                view( i, j, k, c ) = view( src[0], src[1], src[2], c );
            } );
    }
    else
    {
        Kokkos::parallel_for(
            "boundary_zero_gradient", policy_t( min, max ),
            KOKKOS_LAMBDA( const long i, const long j, const long c ) {
                long src[2] = { i, j };
                src[dir] = donor;
                view( i, j, c ) = view( src[0], src[1], c );
            } );
    }
}

} // namespace boundary
} // namespace heliosk

#endif // end HELIOSK_BOUNDARY_ZERO_GRADIENT_HPP

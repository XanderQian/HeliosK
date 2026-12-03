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
  \brief Fixed-value (Dirichlet/inflow) ghost filling.

  Every ghost cell of the face is set to a prescribed conservative state,
  e.g. the far-field state of an inflow boundary.
*/
template <class Model, class FieldType>
void fillFixedValue( FieldType& field, int dir, int side,
                     const std::array<Scalar, Model::CIdx::ncons>& state )
{
    constexpr std::size_t NSD = FieldType::num_space_dim;
    constexpr int ncons = Model::ncons();

    Kokkos::Array<Scalar, ncons> fixed;
    for ( int m = 0; m < ncons; ++m )
        fixed[m] = state[m];

    auto view = field.view();
    auto layout = field.layout();
    auto owned =
        layout->indexSpace( Cabana::Grid::Own(), Cabana::Grid::Local() );
    auto ghosted =
        layout->indexSpace( Cabana::Grid::Ghost(), Cabana::Grid::Local() );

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
            "boundary_fixed_value", policy_t( min, max ),
            KOKKOS_LAMBDA( const long i, const long j, const long k,
                           const long c ) { view( i, j, k, c ) = fixed[c]; } );
    }
    else
    {
        Kokkos::parallel_for(
            "boundary_fixed_value", policy_t( min, max ),
            KOKKOS_LAMBDA( const long i, const long j, const long c ) {
                view( i, j, c ) = fixed[c];
            } );
    }
}

} // namespace boundary
} // namespace heliosk

#endif // end HELIOSK_BOUNDARY_FIXED_VALUE_HPP

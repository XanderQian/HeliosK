//---------------------------------------------------------------------------//
/*!
  \file test_elliptic_operator.cpp
  \brief Composite flux energy and mixed-boundary Helmholtz stencils.
*/
#include <catch2/catch_test_macros.hpp>

#include "linear_solver/elliptic_operator.hpp"

namespace heliosk
{
namespace linear
{
//---------------------------------------------------------------------------//
TEST_CASE( "A coarse face has a single normal pressure jump",
           "[linear][elliptic]" )
{
    EllipticOperator op;
    op.neighbor = Neighbors( "neighbors", 5 );
    op.weight = Weights( "conductance", 5 );
    op.transition = Kokkos::View<CoarseFace*>( "interface", 1 );
    Values x( "pressure", 5 ), y( "flux", 5 );
    Kokkos::parallel_for(
        "coarse_face", 5, KOKKOS_LAMBDA( int i ) {
            if ( i == 0 )
                op.transition( 0 ) = { 0, { 1, 2, 3, 4 } };
            op.neighbor( i, i == 0 ? 1 : 0 ) = -1;
            op.weight( i, i == 0 ? 1 : 0 ) = i == 0 ? 4 : -1;
            x( i ) = i;
        } );
    for ( int pass = 0; pass < 2; ++pass )
    {
        Kokkos::parallel_for(
            "composite_flux", 5,
            KOKKOS_LAMBDA( int i ) { y( i ) = op.apply( i, x ); } );
        const auto flux =
            Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace{}, y );
        // The first field has a pressure jump of -2.5, the second is
        // constant and belongs to the Neumann null space.
        REQUIRE( flux( 0 ) == ( pass == 0 ? -10 : 0 ) );
        for ( int i = 1; i < 5; ++i )
            REQUIRE( flux( i ) == -0.25 * flux( 0 ) );
        Kokkos::deep_copy( x, Scalar( 3 ) );
    }
}

//---------------------------------------------------------------------------//
TEST_CASE( "The Helmholtz stencil reproduces mixed boundary fluxes",
           "[linear][elliptic]" )
{
    // Unit cells, u(x)=1+2x, u(0)=1, u'(4)=2, reaction a_i=i+1.
    constexpr int n = 4;
    EllipticOperator op;
    op.neighbor = Neighbors( "neighbors", n );
    op.weight = Weights( "conductance", n );
    op.reaction = Values( "reaction", n );
    Values x( "solution", n ), source( "source", n );
    Kokkos::parallel_for(
        "helmholtz_cells", n, KOKKOS_LAMBDA( int i ) {
            op.reaction( i ) = i + 1;
            op.neighbor( i, 0 ) = i;
            op.weight( i, 0 ) = i == 0 ? 2 : 1;
            if ( i < n - 1 )
            {
                op.neighbor( i, 1 ) = i + 2;
                op.weight( i, 1 ) = 1;
            }
            x( i ) = 2 * i + 2;
        } );
    Kokkos::parallel_for(
        "integrated_flux", n,
        KOKKOS_LAMBDA( int i ) { source( i ) = op.apply( i, x ); } );
    const auto rhs =
        Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace{}, source );
    for ( int i = 0; i < n; ++i )
    {
        const Scalar boundary = i == 0 || i == n - 1 ? 2 : 0;
        REQUIRE( rhs( i ) == ( 2 * i + 2 ) * ( i + 1 ) + boundary );
    }
}

} // namespace linear
} // namespace heliosk

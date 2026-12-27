//---------------------------------------------------------------------------//
/*!
  \file test_elliptic_operator.cpp
  \brief Composite flux energy and cell-integrated Helmholtz solves.
*/
#include <cmath>

#include <catch2/catch_test_macros.hpp>

#include "linear_solver/conjugate_gradient.hpp"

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
TEST_CASE( "PCG recovers a linear solution with mixed boundary conditions",
           "[linear][elliptic][pcg]" )
{
    // Unit cells, u(x)=1+2x, u(0)=1, u'(4)=2, reaction a_i=i+1.
    constexpr int n = 4;
    EllipticOperator op;
    op.neighbor = Neighbors( "neighbors", n );
    op.weight = Weights( "conductance", n );
    op.reaction = Values( "reaction", n );
    Values x( "solution", n ), rhs( "source", n ), r( "residual", n ),
        z( "correction", n ), p( "direction", n ), ap( "image", n );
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
            rhs( i ) = ( 2 * i + 2 ) * op.reaction( i );
            if ( i == 0 || i == n - 1 )
                rhs( i ) += 2;
        } );

    const auto residual = KOKKOS_LAMBDA( int i, Scalar& peak )
    {
        r( i ) = rhs( i ) - op.apply( i, x );
        peak = Kokkos::max( peak, Kokkos::abs( r( i ) ) );
    };
    const auto jacobi = KOKKOS_LAMBDA( int i, Scalar& sum )
    {
        z( i ) = r( i ) /
                 ( op.reaction( i ) + op.weight( i, 0 ) + op.weight( i, 1 ) );
        sum += r( i ) * z( i );
    };
    const auto energy = KOKKOS_LAMBDA( int i, Scalar& sum )
    {
        ap( i ) = op.apply( i, p );
        sum += p( i ) * ap( i );
    };
    const auto measure = KOKKOS_LAMBDA( int, Scalar value )
    {
        return Kokkos::abs( value );
    };
    int evaluations = 0;
    const auto refresh = [&]()
    {
        ++evaluations;
        Scalar peak;
        Kokkos::parallel_reduce( "helmholtz_residual", n, residual,
                                 Kokkos::Max<Scalar>( peak ) );
        return peak;
    };
    Scalar error = refresh();
    const auto solve = [&]( int limit )
    {
        return conjugateGradient(
            n, x, r, z, p, ap, 1.e-12, limit, error,
            [&]()
            {
                Scalar rz;
                Kokkos::parallel_reduce( "helmholtz_jacobi", n, jacobi, rz );
                return rz;
            },
            [&]()
            {
                Scalar pap;
                Kokkos::parallel_reduce( "helmholtz_energy", n, energy, pap );
                return pap;
            },
            measure, []( Scalar local ) { return local; }, refresh );
    };
    REQUIRE( solve( 0 ) == -1 );
    REQUIRE( solve( n ) == n );
    REQUIRE( evaluations == 2 );
    REQUIRE( error <= 1.e-12 );
    REQUIRE( solve( 0 ) == 0 );
    const auto solution =
        Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace{}, x );
    for ( int i = 0; i < n; ++i )
        REQUIRE( std::abs( solution( i ) - 2 * i - 2 ) < 1.e-12 );
}

} // namespace linear
} // namespace heliosk

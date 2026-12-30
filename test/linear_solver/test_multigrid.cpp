//---------------------------------------------------------------------------//
/*!
  \file test_multigrid.cpp
  \brief Aggregate rank, repeated Galerkin assembly and periodic null spaces.
*/
#include <cmath>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "linear_solver/multigrid.hpp"

namespace heliosk
{
namespace linear
{
//---------------------------------------------------------------------------//
TEST_CASE( "Smoothed prolongation preserves periodic aggregate modes",
           "[linear][mlmg]" )
{
    // Pair adjacent cells. The coarse grid is small enough for the direct
    // solve. An eigenmode in the range of P must be recovered in one cycle.
    constexpr int n = 32;
    std::vector<Multigrid::Edge> edges;
    for ( int i = 0; i < n; ++i )
        edges.push_back( { i, ( i + 1 ) % n } );
    Multigrid mg;
    mg.build( { n, 1, 1 }, { { 0, 0, 0, 0 } }, edges, {} );
    Values w( "conductance", n ), shift( "reaction", n ), rhs( "source", n ),
        z( "correction", n ), r( "first_load", n ), s( "second_load", n ),
        u( "first_response", n ), v( "second_response", n );
    auto conductance = Kokkos::create_mirror_view( w );
    auto b = Kokkos::create_mirror_view( rhs );
    auto first = Kokkos::create_mirror_view( r );
    auto second = Kokkos::create_mirror_view( s );
    for ( int i = 0; i < n; ++i )
    {
        first( i ) = ( 7 * i + 4 ) % n - 15.5;
        second( i ) = ( 5 * i + 9 ) % n - 15.5;
    }
    Kokkos::deep_copy( r, first );
    Kokkos::deep_copy( s, second );

    // Both modes have scaled eigenvalue 50/33. A transfer damped by 0.66
    // would annihilate them, making the Galerkin system rank deficient.
    for ( const bool anchored : { false, true } )
    {
        const auto mode = [=]( int i )
        { return anchored || i % 4 < 2 ? 1. : -1.; };
        for ( int i = 0; i < n; ++i )
        {
            conductance( i ) = anchored ? 1 : ( i % 2 ? 25 : 8 );
            b( i ) = ( anchored ? 12.5 : 50 ) * mode( i );
        }
        Kokkos::deep_copy( w, conductance );
        Kokkos::deep_copy( rhs, b );
        Kokkos::deep_copy( shift, Scalar( 12.5 ) );
        mg.update( w, anchored ? shift : Values{} );
        mg.apply( rhs, z );
        const auto x =
            Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace{}, z );
        for ( int i = 0; i < n; ++i )
            REQUIRE( std::abs( x( i ) - mode( i ) ) < 1.e-10 );

        // PCG also requires symmetry and positivity for general loads.
        mg.apply( r, u );
        mg.apply( s, v );
        const auto y =
            Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace{}, u );
        const auto t =
            Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace{}, v );
        Scalar ru = 0, sv = 0, skew = 0;
        for ( int i = 0; i < n; ++i )
        {
            ru += first( i ) * y( i );
            sv += second( i ) * t( i );
            skew += first( i ) * t( i ) - second( i ) * y( i );
        }
        REQUIRE( ru > 0 );
        REQUIRE( sv > 0 );
        REQUIRE( std::abs( skew ) < 1.e-10 * std::sqrt( ru * sv ) );
    }
}

//---------------------------------------------------------------------------//
TEST_CASE( "Strong diffusion pairs span block boundaries and a periodic seam",
           "[linear][mlmg][amr]" )
{
    // Every strong pair straddles a geometric coarsening boundary.
    // The mode is constant on each such pair and reverses across every
    // weak face. Its exact solution is in the coarse interpolation space.
    constexpr int n = 32;
    std::vector<Multigrid::Leaf> leaves;
    std::vector<Multigrid::Edge> edges;
    for ( int i = 0; i < n / 4; ++i )
        leaves.push_back( { 0, i, 0, 0 } );
    for ( int i = 0; i < n; ++i )
        edges.push_back( { i, ( i + 1 ) % n } );
    MultigridOptions options;
    options.prolongation = Prolongation::Constant;
    Multigrid mg;
    Values w( "conductance", n ), shift( "reaction", n ), rhs( "source", n ),
        z( "correction", n );
    Kokkos::deep_copy( shift, 2. );
    for ( int offset : { 1, 0 } )
    {
        const auto mode = [=]( int i )
        { return ( i + offset ) % 4 < 2 ? 1. : -1.; };
        auto conductance = Kokkos::create_mirror_view( w );
        auto b = Kokkos::create_mirror_view( rhs );
        for ( int i = 0; i < n; ++i )
        {
            conductance( i ) = i % 2 == offset ? 1.e12 : 1.;
            b( i ) = 4 * mode( i );
        }
        Kokkos::deep_copy( w, conductance );
        Kokkos::deep_copy( rhs, b );
        mg.build( { 4, 1, 1 }, leaves, edges, options, w );
        mg.update( w, shift );
        mg.apply( rhs, z );
        const auto x =
            Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace{}, z );
        for ( int i = 0; i < n; ++i )
            CHECK( std::abs( x( i ) - mode( i ) ) < 1.e-11 );
    }
}

//---------------------------------------------------------------------------//
TEST_CASE( "Repeated Galerkin assembly preserves the periodic constant mode",
           "[linear][mlmg]" )
{
    // Both of the first two layers are large enough for grouped products.
    // The same sparsity must remain valid after the coefficients change.
    constexpr int m = 128, n = m * m;
    std::vector<Multigrid::Edge> edges;
    for ( int i = 0; i < m; ++i )
        for ( int j = 0; j < m; ++j )
        {
            const int k = i * m + j;
            edges.push_back( { k, ( i + 1 ) % m * m + j } );
            edges.push_back( { k, i * m + ( j + 1 ) % m } );
        }
    Values w( "conductance", edges.size() ), shift( "reaction", n ),
        rhs( "source", n ), z( "correction", n );
    Kokkos::deep_copy( rhs, Scalar( 1 ) );
    for ( auto transfer : { Prolongation::Smoothed, Prolongation::Constant } )
    {
        MultigridOptions options;
        options.prolongation = transfer;
        Multigrid mg;
        mg.build( { m, m, 1 }, { { 0, 0, 0, 0 } }, edges, options );
        for ( Scalar reaction : { 0.5, 4. } )
        {
            Kokkos::deep_copy( shift, reaction );
            Kokkos::deep_copy( w, 1 / reaction );
            mg.update( w, shift );
            mg.apply( rhs, z );
            const auto x =
                Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace{}, z );
            Scalar error = 0;
            for ( int i = 0; i < n; ++i )
                error += std::abs( x( i ) - 1 / reaction );
            REQUIRE( error / n < 1.e-11 );
        }
    }
}

//---------------------------------------------------------------------------//
TEST_CASE( "A zero reaction restores the periodic bottom null space",
           "[linear][mlmg]" )
{
    constexpr int n = 8;
    std::vector<Multigrid::Edge> edges;
    for ( int i = 0; i < n; ++i )
        edges.push_back( { i, ( i + 1 ) % n } );
    Multigrid mg;
    mg.build( { n, 1, 1 }, { { 0, 0, 0, 0 } }, edges, {} );
    Values w( "conductance", n ), shift( "reaction", n ), rhs( "source", n ),
        z( "correction", n );
    Kokkos::deep_copy( w, Scalar( 1 ) );
    auto b = Kokkos::create_mirror_view( rhs );
    for ( int i = 0; i < n; ++i )
        b( i ) = 3 + ( i % 2 ? -4 : 4 );
    Kokkos::deep_copy( rhs, b );
    for ( Scalar reaction : { 2., 0. } )
    {
        Kokkos::deep_copy( shift, reaction );
        mg.update( w, shift );
        mg.apply( rhs, z );
        const auto x =
            Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace{}, z );
        // The alternating mode has eigenvalue 4. The constant source
        // contributes only when the reaction anchors the solution.
        for ( int i = 0; i < n; ++i )
        {
            const Scalar expected = ( reaction ? 3 / reaction : 0 ) +
                                    ( i % 2 ? -4 : 4 ) / ( 4 + reaction );
            REQUIRE( std::abs( x( i ) - expected ) < 1.e-12 );
        }
    }
}

} // namespace linear
} // namespace heliosk

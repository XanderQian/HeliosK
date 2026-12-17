//---------------------------------------------------------------------------//
/*!
  \file test_interface.cpp
  \brief Ray intersections, PLIC cut volumes, normals and height curvature.
*/
#include <cmath>
#include <random>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "vof/curvature.hpp"

using heliosk::Scalar;
using heliosk::vof::curvature;
using heliosk::vof::fraction;
using heliosk::vof::intercept;
using heliosk::vof::Plane;
using heliosk::vof::plicIntersection;
using heliosk::vof::reconstruct;
using heliosk::vof::sphereIntersection;
using heliosk::vof::Vector;

namespace interface_test
{

using Fractions = Kokkos::View<Scalar*****, Kokkos::HostSpace>;
constexpr Vector low{ -0.5, -0.5, -0.5 };
constexpr Vector high{ 0.5, 0.5, 0.5 };

} // namespace interface_test

//---------------------------------------------------------------------------//
TEST_CASE( "A sphere admits the incident ray root and rejects tangencies and "
           "exits",
           "[vof][interface][laser]" )
{
    const Vector center{ 4, -2, 1 }, forward{ 1, 0, 0 };
    Scalar distance = -1;
    REQUIRE(
        sphereIntersection( { -1, -2, 1 }, forward, center, 2, distance ) );
    REQUIRE( distance == 3 );
    REQUIRE(
        sphereIntersection( { -1, -2, 2.2 }, forward, center, 2, distance ) );
    REQUIRE( distance == Catch::Approx( 3.4 ) );
    REQUIRE( sphereIntersection( { 1, -6, 1 }, { 0.6, 0.8, 0 }, center, 2,
                                 distance ) );
    REQUIRE( distance == Catch::Approx( 3 ) );
    REQUIRE( sphereIntersection( { 2, -2, 1 }, forward, center, 2, distance ) );
    REQUIRE( distance == 0 );

    distance = 37;
    REQUIRE_FALSE(
        sphereIntersection( { -1, 0, 1 }, forward, center, 2, distance ) );
    REQUIRE_FALSE(
        sphereIntersection( { 3, -2, 1 }, forward, center, 2, distance ) );
    REQUIRE_FALSE(
        sphereIntersection( { 7, -2, 1 }, forward, center, 2, distance ) );
    REQUIRE_FALSE(
        sphereIntersection( { -1, -2, 1 }, forward, center, 0, distance ) );
    REQUIRE( distance == 37 );

    // The squared lens distance exceeds the squared radius by 18 orders.
    const Vector zero{ 0, 0, 0 };
    REQUIRE_FALSE( sphereIntersection( { -1, 2.e-9, 0 }, forward, zero, 1.e-9,
                                       distance ) );
    REQUIRE( sphereIntersection( { -1, 6.e-10, 0 }, forward, zero, 1.e-9,
                                 distance ) );
    REQUIRE( std::abs( distance - ( 1 - 8.e-10 ) ) < 1.e-15 );
}

//---------------------------------------------------------------------------//
TEST_CASE( "PLIC ray entry is front-facing and clipped to the physical cell",
           "[vof][interface][laser]" )
{
    const Vector center{ 1, -2, 3 }, forward{ 0, 0, 1 };
    const Plane plane{ { 1, 0, -1 }, 0.25 };
    Scalar distance = -1;
    REQUIRE( plicIntersection( plane, center, 2, { 1.25, -2, 0 }, forward,
                               distance ) );
    REQUIRE( distance == 2.75 );
    REQUIRE(
        plicIntersection( plane, center, 2, { 2, -1, 0 }, forward, distance ) );
    REQUIRE( distance == 3.5 );
    REQUIRE( plicIntersection( plane, center, 2, { 1.25, -2, 2.75 }, forward,
                               distance ) );
    REQUIRE( distance == 0 );
    // A tilted ray crosses the same physical point from a different origin.
    REQUIRE( plicIntersection( plane, center, 2, { 1.25, -3.5, 0.75 },
                               { 0, 0.6, 0.8 }, distance ) );
    REQUIRE( distance == Catch::Approx( 2.5 ) );

    distance = 37;
    REQUIRE_FALSE( plicIntersection( plane, center, 2, { 1, -2, 5 },
                                     { 0, 0, -1 }, distance ) );
    REQUIRE_FALSE( plicIntersection( plane, center, 2, { 1, -4, 2.5 },
                                     { 0, 1, 0 }, distance ) );
    REQUIRE_FALSE(
        plicIntersection( plane, center, 2, { 1, -2, 3 }, forward, distance ) );
    REQUIRE_FALSE( plicIntersection( plane, center, 2, { 2.001, -2, 0 },
                                     forward, distance ) );
    REQUIRE_FALSE(
        plicIntersection( plane, center, 2, { 0, -2, 0 }, forward, distance ) );
    REQUIRE_FALSE(
        plicIntersection( plane, center, 0, center, forward, distance ) );
    REQUIRE( distance == 37 );
}

//---------------------------------------------------------------------------//
TEST_CASE( "PLIC integrates tetrahedra, prisms and face sweeps",
           "[vof][interface]" )
{
    using namespace interface_test;
    const Plane corner{ { 1, 1, 1 }, -1 };
    REQUIRE( fraction( corner, low, high ) == Catch::Approx( 1. / 48 ) );
    const Plane prism{ { 0, 1, -1 }, -0.5 };
    REQUIRE( fraction( prism, low, high ) == Catch::Approx( 1. / 8 ) );
    const Plane slab{ { -2, 0, 0 }, -0.6 };
    const Vector left{ 0.2, -0.5, -0.5 };
    REQUIRE( fraction( slab, low, left ) == 0 );
    REQUIRE( fraction( slab, left, high ) == Catch::Approx( 2. / 3 ) );
}

//---------------------------------------------------------------------------//
TEST_CASE( "PLIC inverse and AMR subdivision preserve the liquid volume",
           "[vof][interface]" )
{
    using namespace interface_test;
    std::mt19937 gen( 5751 );
    std::uniform_real_distribution<Scalar> sample( -1, 1 );
    for ( int t = 0; t < 128; ++t )
    {
        Vector n{ sample( gen ), sample( gen ), sample( gen ) };
        if ( t == 0 )
            n = { 1, 0, 0 };
        if ( t == 1 )
            n = { 1.e-15, -0.9, 1.e-9 };
        if ( t == 2 )
            n = { 0, -1, 1 };
        if ( t == 3 )
            n = { -1, 1, -1 };
        for ( Scalar c :
              { 0., 1.e-12, 0.03, 0.21, 0.5, 0.90001, 1 - 1.e-11, 1. } )
        {
            const Plane p{ n, intercept( n, c ) };
            CAPTURE( t, c, p.alpha );
            REQUIRE( std::abs( fraction( p, low, high ) - c ) < 1.e-13 );
            Scalar total = 0;
            for ( int child = 0; child < 8; ++child )
            {
                Vector lo, hi;
                for ( int d = 0; d < 3; ++d )
                {
                    lo[d] = child & ( 1 << d ) ? 0 : -0.5;
                    hi[d] = lo[d] + 0.5;
                }
                const Scalar f = fraction( p, lo, hi );
                REQUIRE( f >= 0 );
                REQUIRE( f <= 1 );
                total += f / 8;
            }
            REQUIRE( std::abs( total - c ) < 1.e-13 );
        }
    }
}

//---------------------------------------------------------------------------//
TEST_CASE( "Oblique flat cuts recover the unit normal and zero curvature",
           "[vof][interface]" )
{
    using namespace interface_test;
    Fractions v( "tilted plane", 1, 9, 9, 9, 1 );
    for ( int axis = 0; axis < 3; ++axis )
        for ( Scalar sign : { -1., 1. } )
        {
            Vector n;
            n[axis] = sign;
            n[( axis + 1 ) % 3] = 0.2;
            n[( axis + 2 ) % 3] = -0.3;
            for ( int i = -4; i <= 4; ++i )
                for ( int j = -4; j <= 4; ++j )
                    for ( int k = -4; k <= 4; ++k )
                    {
                        const Scalar alpha =
                            0.1 - i * n[0] - j * n[1] - k * n[2];
                        v( 0, i + 4, j + 4, k + 4, 0 ) =
                            fraction( { n, alpha }, low, high );
                    }
            const Plane p = reconstruct( v, 0, 4, 4, 4 );
            for ( int d = 0; d < 3; ++d )
                REQUIRE( p.normal[d] ==
                         Catch::Approx( n[d] / std::sqrt( 1.13 ) )
                             .margin( 1.e-13 ) );
            REQUIRE( p.alpha == Catch::Approx( 0.1 / std::sqrt( 1.13 ) ) );
            int method = -1;
            REQUIRE( std::abs( curvature( v, 0, 4, 4, 4, 0.25, &method ) ) <
                     1.e-12 );
            REQUIRE( method == 0 );
        }
}

//---------------------------------------------------------------------------//
TEST_CASE( "Height functions recover signed spherical curvature and flag "
           "incomplete patches",
           "[vof][interface]" )
{
    using namespace interface_test;
    Fractions v( "sphere pole", 1, 9, 9, 9, 1 );
    const Scalar radius = 32;
    const Scalar dx = 0.025;
    for ( Scalar sign : { -1., 1. } )
    {
        // The pole passes through the central cell centre. Integrate each
        // column with tensor Gauss quadrature in units of the cell width.
        for ( int i = -4; i <= 4; ++i )
            for ( int j = -4; j <= 4; ++j )
            {
                Scalar height = 0;
                const Scalar q = 0.5 / std::sqrt( 3. );
                for ( Scalar x : { i - q, i + q } )
                    for ( Scalar y : { j - q, j + q } )
                        height +=
                            0.25 *
                            ( std::sqrt( radius * radius - x * x - y * y ) -
                              radius );
                for ( int k = -4; k <= 4; ++k )
                {
                    const Scalar f = Kokkos::clamp( 0.5 + height - k, 0., 1. );
                    v( 0, i + 4, j + 4, k + 4, 0 ) = sign > 0 ? f : 1 - f;
                }
            }
        int method = -1;
        const auto exact =
            Catch::Approx( sign * 2 / ( radius * dx ) ).epsilon( 0.002 );
        REQUIRE( curvature( v, 0, 4, 4, 4, dx, &method ) == exact );
        REQUIRE( method == 0 );

        // A distant sheet beyond the first pure layer should not pollute
        // the local height on either side of a liquid or gas film.
        v( 0, 5, 5, 8, 0 ) = 0.5;
        v( 0, 4, 4, 8, 0 ) = 0.5;
        REQUIRE( curvature( v, 0, 4, 4, 4, dx, &method ) == exact );
        REQUIRE( method == 0 );

        // A reversing transition without a pure endpoint is invalid.
        v( 0, 5, 5, 5, 0 ) = sign > 0 ? 0.7 : 0.3;
        REQUIRE( curvature( v, 0, 4, 4, 4, dx, &method ) == exact );
        REQUIRE( method == 1 );
    }
}

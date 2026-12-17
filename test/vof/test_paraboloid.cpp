//---------------------------------------------------------------------------//
/*!
  \file test_paraboloid.cpp
  \brief PLIC cut moments, oriented film curvature and fit conditioning.
*/
#include <cmath>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "vof/paraboloid.hpp"

namespace heliosk
{
namespace vof
{
//---------------------------------------------------------------------------//
TEST_CASE( "PLIC facets reproduce square, triangle and hexagon moments",
           "[vof][curvature][plic]" )
{
    const Vector x{ 1, 0, 0 }, y{ 0, 1, 0 };
    const auto square = plic::facetMoments( { { 0, 0, -2 }, 0.5 }, x, y );
    REQUIRE( square.area == Catch::Approx( 1 ) );
    REQUIRE( square.centroid[2] == Catch::Approx( -0.25 ) );
    REQUIRE( square.xx == Catch::Approx( 1. / 12 ) );
    REQUIRE( square.yy == Catch::Approx( 1. / 12 ) );
    REQUIRE( std::abs( square.xy ) < 1.e-14 );

    for ( Scalar sign : { -1., 1. } )
    {
        const Vector n{ sign, sign, sign };
        const auto triangle = plic::facetMoments( { n, -sign }, x, y );
        REQUIRE( triangle.area == Catch::Approx( std::sqrt( 3. ) / 8 ) );
        for ( int d = 0; d < 3; ++d )
            REQUIRE( triangle.centroid[d] == Catch::Approx( -1. / 3 ) );
        REQUIRE( triangle.xx == Catch::Approx( 1. / 72 ) );
        REQUIRE( triangle.xy == Catch::Approx( -1. / 144 ) );
        REQUIRE( triangle.yy == Catch::Approx( 1. / 72 ) );

        const auto hexagon = plic::facetMoments( { n, 0 }, x, y );
        REQUIRE( hexagon.area == Catch::Approx( 3 * std::sqrt( 3. ) / 4 ) );
        for ( int d = 0; d < 3; ++d )
            REQUIRE( std::abs( hexagon.centroid[d] ) < 1.e-14 );
        const auto sliver = plic::facetMoments( { n, 1.5 - 1.e-7 }, x, y );
        REQUIRE( sliver.area == 0 );
    }
}

//---------------------------------------------------------------------------//
TEST_CASE( "Projected facet averages recover a tilted quadratic graph",
           "[vof][curvature][plic]" )
{
    plic::Paraboloid fit;
    for ( int i = -1; i <= 1; ++i )
        for ( int j = -1; j <= 1; ++j )
        {
            plic::Facet cut;
            cut.xx = 0.05 + 0.02 * i * i;
            cut.xy = 0.01 * i * j;
            cut.yy = 0.06 + 0.03 * j * j;
            const Scalar height = 0.1 * i - 0.2 * j - 0.1 * ( i * i + cut.xx ) +
                                  0.12 * ( i * j + cut.xy ) -
                                  0.07 * ( j * j + cut.yy );
            fit.addFacet( cut, i, j, height, 1. / ( 1 + i * i + j * j ) );
        }
    Scalar kappa = 0;
    REQUIRE( fit.curvature( kappa ) );
    const Scalar exact =
        ( 0.2 * 1.04 - 2 * 0.02 * 0.12 + 0.14 * 1.01 ) / std::pow( 1.05, 1.5 );
    REQUIRE( kappa == Catch::Approx( exact ).margin( 1.e-12 ) );
}

//---------------------------------------------------------------------------//
TEST_CASE( "A nearby opposite film interface cannot enter the tangent fit",
           "[vof][curvature][plic]" )
{
    Kokkos::View<Scalar*****, Kokkos::HostSpace> v( "thin_film", 1, 7, 7, 7,
                                                    1 );
    constexpr Scalar radius = 32;
    for ( int d = 0; d < 3; ++d )
        for ( Scalar sign : { -1., 1. } )
        {
            for ( int i = -3; i <= 3; ++i )
                for ( int j = -3; j <= 3; ++j )
                {
                    // Exact column average of z=-(x^2+y^2)/(2R).
                    const Scalar top =
                        0.5 - ( i * i + j * j + 1. / 6 ) / ( 2 * radius );
                    const Scalar bottom = 0.4 + 0.03 * i - 0.02 * j * j;
                    for ( int k = -3; k <= 3; ++k )
                    {
                        int p[3];
                        p[( d + 1 ) % 3] = 3 + i;
                        p[( d + 2 ) % 3] = 3 + j;
                        p[d] = 3 + k;
                        const Scalar c =
                            k == 0 ? top
                                   : ( k == -1 ? 1 : ( k == -2 ? bottom : 0 ) );
                        v( 0, p[0], p[1], p[2], 0 ) = sign > 0 ? c : 1 - c;
                    }
                }
            Vector n{};
            n[d] = sign;
            Scalar kappa = 0;
            CAPTURE( d, sign );
            REQUIRE( plic::fitParaboloid( v, 0, 3, 3, 3, n, kappa ) );
            REQUIRE( kappa ==
                     Catch::Approx( sign * 2 / radius ).margin( 1.e-11 ) );
        }
}

//---------------------------------------------------------------------------//
TEST_CASE( "Unsupported tangent patches preserve the caller's fallback",
           "[vof][curvature][plic]" )
{
    plic::Paraboloid collinear, one_sided, rough;
    const plic::Facet cut{};
    for ( int i = -1; i <= 1; ++i )
        for ( int j = -1; j <= 1; ++j )
        {
            collinear.addFacet( cut, i, 0, 0, 1 );
            one_sided.addFacet( cut, i + 1, j, 0, 1 );
            rough.addFacet( cut, i, j, ( i + j ) % 2 ? 0.4 : -0.4, 1 );
        }
    Scalar kappa = 0.75;
    REQUIRE_FALSE( collinear.curvature( kappa ) );
    REQUIRE_FALSE( one_sided.curvature( kappa ) );
    REQUIRE_FALSE( rough.curvature( kappa ) );
    REQUIRE( kappa == 0.75 );
}

} // namespace vof
} // namespace heliosk

#include <cmath>
#include <limits>
#include <vector>

#include <Kokkos_Core.hpp>
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "ibm/analytic_geometry.hpp"

using heliosk::Dim;
using heliosk::Scalar;
using heliosk::ibm::ParticleCloud;
using heliosk::ibm::SphereConfig;

//---------------------------------------------------------------------------//
TEST_CASE( "Particle distances and normals agree with exhaustive search",
           "[ibm][particles]" )
{
    std::vector<SphereConfig> spheres( 67 );
    for ( int i = 0; i < 67; ++i )
    {
        auto& s = spheres[i];
        for ( int d = 0; d < Dim; ++d )
            s.center[d] = ( ( i * ( 13 + 6 * d ) ) % 67 - 33 ) / 32.0;
        s.radius = ( 1 + i % 7 ) / 32.0;
    }
    // Two containing leaves have zero distance to their bounding boxes.
    // The closest center need not give the most negative signed distance.
    spheres[0].center.fill( 0 );
    spheres[0].radius = 0.125;
    spheres[1].center.fill( 0 );
    spheres[1].center[0] = 0.25;
    spheres[1].radius = 0.75;

    ParticleCloud<Dim> cloud( spheres );
    REQUIRE( cloud.numParticles() == 67 );
    constexpr int count = 211;
    Kokkos::View<Scalar* [Dim]> points( "points", count );
    Kokkos::View<Scalar* [Dim]> normals( "normals", count );
    Kokkos::View<Scalar*> phi( "phi", count );
    auto host = Kokkos::create_mirror_view( points );
    for ( int q = 0; q < count; ++q )
        for ( int d = 0; d < Dim; ++d )
            host( q, d ) =
                q < 2 ? spheres[q].center[d]
                      : ( ( q * ( 31 + 12 * d ) ) % count - 105 ) / 64.0;
    Kokkos::deep_copy( points, host );
    cloud.evaluateSignedDistance( points, phi, normals );
    const auto h_phi =
        Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(), phi );
    const auto h_normals =
        Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(), normals );
    for ( int q = 0; q < count; ++q )
    {
        Scalar expected = std::numeric_limits<Scalar>::max();
        int nearest = -1;
        Scalar distance = 0;
        for ( int i = 0; i < cloud.numParticles(); ++i )
        {
            Scalar sum = 0;
            for ( int d = 0; d < Dim; ++d )
            {
                const auto delta = host( q, d ) - spheres[i].center[d];
                sum += delta * delta;
            }
            const Scalar r = std::sqrt( sum );
            if ( r - spheres[i].radius < expected )
            {
                expected = r - spheres[i].radius;
                nearest = i;
                distance = r;
            }
        }
        CAPTURE( q, nearest );
        REQUIRE( h_phi( q ) == Catch::Approx( expected ).margin( 1e-13 ) );
        for ( int d = 0; d < Dim; ++d )
        {
            const Scalar n =
                distance == 0
                    ? Scalar( d == 0 )
                    : ( host( q, d ) - spheres[nearest].center[d] ) / distance;
            REQUIRE( h_normals( q, d ) == Catch::Approx( n ).margin( 1e-13 ) );
        }
    }
}

//---------------------------------------------------------------------------//
TEST_CASE( "Particle surface hits exclude buried boxes and preserve prior hits",
           "[ibm][particles]" )
{
    SphereConfig s;
    s.radius = 1;
    ParticleCloud<Dim> cloud( { s } );
    Kokkos::View<Scalar * [2 * Dim]> boxes( "boxes", 5 );
    Kokkos::View<int*> hits( "hits", 5 );
    auto host = Kokkos::create_mirror_view( boxes );
    for ( int d = 0; d < Dim; ++d )
    {
        host( 0, d ) = -0.1; // fully buried
        host( 0, Dim + d ) = 0.1;
        host( 1, d ) = d == 0 ? 1 : -0.1; // tangent
        host( 1, Dim + d ) = 1.1;
        host( 2, d ) = -2; // contains the sphere
        host( 2, Dim + d ) = 2;
        host( 3, d ) = 0.9; // only overlaps the bounding box
        host( 3, Dim + d ) = 1.1;
        host( 4, d ) = 2; // previously hit by another shape
        host( 4, Dim + d ) = 3;
    }
    Kokkos::deep_copy( boxes, host );
    Kokkos::deep_copy( Kokkos::subview( hits, 4 ), 1 );
    cloud.intersectsBoxes( boxes, hits );
    const auto h_hits =
        Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(), hits );
    REQUIRE( h_hits( 0 ) == 0 );
    REQUIRE( h_hits( 1 ) == 1 );
    REQUIRE( h_hits( 2 ) == 1 );
    REQUIRE( h_hits( 3 ) == 0 );
    REQUIRE( h_hits( 4 ) == 1 );

    cloud.buildFromConfigs( {} );
    REQUIRE( cloud.empty() );
    Kokkos::deep_copy( hits, 0 );
    cloud.intersectsBoxes( boxes, hits );
    REQUIRE( Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(),
                                                  hits )( 1 ) == 0 );
}

//---------------------------------------------------------------------------//
TEST_CASE( "Particle distance ties choose the original input order",
           "[ibm][particles]" )
{
    SphereConfig left, right;
    left.center[0] = -1;
    right.center[0] = 1;
    left.radius = right.radius = 0.5;
    ParticleCloud<Dim> cloud( { right, left } );
    Kokkos::View<Scalar* [Dim]> points( "origin", 1 );
    Kokkos::View<Scalar* [Dim]> normals( "normals", 1 );
    Kokkos::View<Scalar*> phi( "phi", 1 );
    const auto check = [&]( int sign )
    {
        cloud.evaluateSignedDistance( points, phi, normals );
        const auto h_normals =
            Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(), normals );
        REQUIRE( h_normals( 0, 0 ) == sign );
    };
    check( -1 );
    cloud.buildFromConfigs( { left, right } );
    check( 1 );
}

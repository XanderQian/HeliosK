#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mpi.h>
#include <string>
#include <vector>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "ibm/stl_surface.hpp"

using heliosk::Dim;
using heliosk::Scalar;
using heliosk::ibm::StlSurface;
using heliosk::ibm::StlSurfaceConfig;

namespace heliosk::test
{

std::vector<std::array<Scalar, 9>>
makeCubeTriangles( const Scalar x0, const Scalar x1, const Scalar y0,
                   const Scalar y1, const Scalar z0, const Scalar z1 )
{
    const std::array<Scalar, 3> p000 = { x0, y0, z0 };
    const std::array<Scalar, 3> p100 = { x1, y0, z0 };
    const std::array<Scalar, 3> p010 = { x0, y1, z0 };
    const std::array<Scalar, 3> p110 = { x1, y1, z0 };
    const std::array<Scalar, 3> p001 = { x0, y0, z1 };
    const std::array<Scalar, 3> p101 = { x1, y0, z1 };
    const std::array<Scalar, 3> p011 = { x0, y1, z1 };
    const std::array<Scalar, 3> p111 = { x1, y1, z1 };

    auto tri = []( const std::array<Scalar, 3>& a,
                   const std::array<Scalar, 3>& b,
                   const std::array<Scalar, 3>& c ) -> std::array<Scalar, 9>
    { return { a[0], a[1], a[2], b[0], b[1], b[2], c[0], c[1], c[2] }; };

    return {
        tri( p000, p010, p110 ), tri( p000, p110, p100 ), // z = z0
        tri( p001, p101, p111 ), tri( p001, p111, p011 ), // z = z1
        tri( p000, p100, p101 ), tri( p000, p101, p001 ), // y = y0
        tri( p010, p011, p111 ), tri( p010, p111, p110 ), // y = y1
        tri( p000, p001, p011 ), tri( p000, p011, p010 ), // x = x0
        tri( p100, p110, p111 ), tri( p100, p111, p101 )  // x = x1
    };
}

void writeAsciiStl( const std::string& path,
                    const std::vector<std::array<Scalar, 9>>& tris )
{
    std::ofstream out( path );
    out << "solid cube\n";
    for ( const auto& t : tris )
    {
        out << "  facet normal 0 0 0\n";
        out << "    outer loop\n";
        for ( int k = 0; k < 3; ++k )
        {
            out << "      vertex " << t[3 * k + 0] << " " << t[3 * k + 1] << " "
                << t[3 * k + 2] << "\n";
        }
        out << "    endloop\n";
        out << "  endfacet\n";
    }
    out << "endsolid cube\n";
}

void writeBinaryStl( const std::string& path,
                     const std::vector<std::array<Scalar, 9>>& tris )
{
    std::ofstream out( path, std::ios::binary );
    char header[80]{};
    // Intentionally start binary header with "solid" to test parser robustness.
    const char tag[] = "solid binary cube header";
    std::memcpy( header, tag, sizeof( tag ) - 1 );
    out.write( header, 80 );
    const std::uint32_t count = static_cast<std::uint32_t>( tris.size() );
    out.write( reinterpret_cast<const char*>( &count ), 4 );
    char rec[50]{};
    for ( const auto& t : tris )
    {
        std::memset( rec, 0, sizeof( rec ) );
        float fvals[9];
        for ( int m = 0; m < 9; ++m )
            fvals[m] = static_cast<float>( t[m] );
        std::memcpy( rec + 12, fvals, sizeof( fvals ) );
        out.write( rec, 50 );
    }
}

TEST_CASE( "StlSurface loads ASCII/Binary STL, welds vertices, and computes "
           "pseudonormal SDF",
           "[ibm][stl]" )
{
    int rank = 0;
    MPI_Comm_rank( MPI_COMM_WORLD, &rank );

    const auto tmp_dir =
        std::filesystem::temp_directory_path() / "heliosk_test_stl_surface";
    const std::string ascii_path = ( tmp_dir / "cube_ascii.stl" ).string();
    const std::string bin_path = ( tmp_dir / "cube_bin.stl" ).string();
    const std::string open_path = ( tmp_dir / "cube_open.stl" ).string();

    if ( rank == 0 )
    {
        std::filesystem::create_directories( tmp_dir );
        const auto cube_tris =
            makeCubeTriangles( 0.25, 0.75, 0.25, 0.75, 0.25, 0.75 );
        writeAsciiStl( ascii_path, cube_tris );
        writeBinaryStl( bin_path, cube_tris );

        auto open_tris = cube_tris;
        open_tris.pop_back(); // remove one triangle so mesh is non-watertight
        writeAsciiStl( open_path, open_tris );
    }
    MPI_Barrier( MPI_COMM_WORLD );

    for ( const auto& path : { ascii_path, bin_path } )
    {
        StlSurfaceConfig cfg;
        cfg.path = path;
        cfg.slice_z = Scalar( 0.5 );
        StlSurface<> surf( cfg );

        REQUIRE( surf.numTriangles() == 12 );
        REQUIRE( surf.numUniqueVertices() == 8 );
        REQUIRE( surf.isWatertight() );

        using FieldMemory = StlSurface<>::FieldMemory;
        // Test exterior face, interior, edge, and vertex Voronoi zones in 3D.
        Kokkos::View<Scalar* [3], FieldMemory> pts( "pts", 5 );
        Kokkos::View<Scalar*, FieldMemory> phi( "phi", 5 );
        Kokkos::View<Scalar* [3], FieldMemory> norms( "norms", 5 );
        auto hp = Kokkos::create_mirror_view( pts );
        hp( 0, 0 ) = 0.50;
        hp( 0, 1 ) = 0.50;
        hp( 0, 2 ) = 0.50; // deep inside: phi = -0.25
        hp( 1, 0 ) = 0.90;
        hp( 1, 1 ) = 0.50;
        hp( 1, 2 ) = 0.50; // outside +x face: phi = +0.15, n = (1,0,0)
        hp( 2, 0 ) = 0.85;
        hp( 2, 1 ) = 0.85;
        hp( 2, 2 ) = 0.50; // outside +x/+y edge: phi = sqrt(2)*0.10
        hp( 3, 0 ) = 0.85;
        hp( 3, 1 ) = 0.85;
        hp( 3, 2 ) = 0.85; // outside corner: phi = sqrt(3)*0.10
        hp( 4, 0 ) = 0.30;
        hp( 4, 1 ) = 0.50;
        hp( 4, 2 ) = 0.50; // near -x inside: phi = -0.05, n = (-1,0,0)
        Kokkos::deep_copy( pts, hp );

        surf.evaluateSignedDistance3D( pts, phi, norms );
        auto h_phi =
            Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(), phi );
        auto h_n =
            Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(), norms );

        REQUIRE( h_phi( 0 ) == Catch::Approx( -0.25 ).margin( 1.0e-6 ) );
        REQUIRE( h_phi( 1 ) == Catch::Approx( 0.15 ).margin( 1.0e-6 ) );
        REQUIRE( h_n( 1, 0 ) == Catch::Approx( 1.0 ).margin( 1.0e-6 ) );
        REQUIRE( h_n( 1, 1 ) == Catch::Approx( 0.0 ).margin( 1.0e-6 ) );
        REQUIRE( h_phi( 2 ) ==
                 Catch::Approx( std::sqrt( 2.0 ) * 0.10 ).margin( 1.0e-6 ) );
        REQUIRE( h_phi( 3 ) ==
                 Catch::Approx( std::sqrt( 3.0 ) * 0.10 ).margin( 1.0e-6 ) );
        REQUIRE( h_phi( 4 ) == Catch::Approx( -0.05 ).margin( 1.0e-6 ) );
        REQUIRE( h_n( 4, 0 ) == Catch::Approx( -1.0 ).margin( 1.0e-6 ) );

        // Test box intersection: disjoint, crossing face, and strictly
        // enclosed.
        Kokkos::View<Scalar**, Kokkos::LayoutRight, FieldMemory> boxes( "boxes",
                                                                        3, 6 );
        Kokkos::View<int*, FieldMemory> hits( "hits", 3 );
        auto hb = Kokkos::create_mirror_view( boxes );
        // Box 0: disjoint exterior
        hb( 0, 0 ) = 0.0;
        hb( 0, 1 ) = 0.0;
        hb( 0, 2 ) = 0.0;
        hb( 0, 3 ) = 0.1;
        hb( 0, 4 ) = 0.1;
        hb( 0, 5 ) = 0.1;
        // Box 1: crosses x = 0.25 face
        hb( 1, 0 ) = 0.2;
        hb( 1, 1 ) = 0.4;
        hb( 1, 2 ) = 0.4;
        hb( 1, 3 ) = 0.3;
        hb( 1, 4 ) = 0.6;
        hb( 1, 5 ) = 0.6;
        // Box 2: huge coarse box containing the whole cube
        hb( 2, 0 ) = 0.0;
        hb( 2, 1 ) = 0.0;
        hb( 2, 2 ) = 0.0;
        hb( 2, 3 ) = 1.0;
        hb( 2, 4 ) = 1.0;
        hb( 2, 5 ) = 1.0;
        Kokkos::deep_copy( boxes, hb );
        surf.intersectsBoxes<3>( boxes, hits );
        auto hh =
            Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(), hits );
        REQUIRE( hh( 0 ) == 0 );
        REQUIRE( hh( 1 ) == 1 );
        REQUIRE( hh( 2 ) == 1 );

        // Test dimension-generic slice/3D SDF query.
        Kokkos::View<Scalar* [Dim], FieldMemory> qd( "qd", 2 );
        Kokkos::View<Scalar*, FieldMemory> phi_d( "phi_d", 2 );
        Kokkos::View<Scalar* [Dim], FieldMemory> norms_d( "norms_d", 2 );
        auto hqd = Kokkos::create_mirror_view( qd );
        hqd( 0, 0 ) = 0.50;
        hqd( 0, 1 ) = 0.50;
        if constexpr ( Dim == 3 )
            hqd( 0, 2 ) = 0.50;
        hqd( 1, 0 ) = 0.90;
        hqd( 1, 1 ) = 0.50;
        if constexpr ( Dim == 3 )
            hqd( 1, 2 ) = 0.50;
        Kokkos::deep_copy( qd, hqd );
        surf.evaluateSignedDistance<Dim>( qd, phi_d, norms_d );
        auto hpd =
            Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(), phi_d );
        REQUIRE( hpd( 0 ) == Catch::Approx( -0.25 ).margin( 1.0e-6 ) );
        REQUIRE( hpd( 1 ) == Catch::Approx( 0.15 ).margin( 1.0e-6 ) );
    }

    // Non-watertight STL: verify ray parity fallback distinguishes deep inside
    // from far outside cleanly.
    {
        StlSurfaceConfig open_cfg;
        open_cfg.path = open_path;
        open_cfg.ray_sign_fallback = true;
        StlSurface<> open_surf( open_cfg );
        REQUIRE_FALSE( open_surf.isWatertight() );

        using FieldMemory = StlSurface<>::FieldMemory;
        Kokkos::View<Scalar* [3], FieldMemory> pts( "open_pts", 2 );
        Kokkos::View<Scalar*, FieldMemory> phi( "open_phi", 2 );
        Kokkos::View<Scalar* [3], FieldMemory> norms( "open_norms", 2 );
        auto hp = Kokkos::create_mirror_view( pts );
        hp( 0, 0 ) = 0.50;
        hp( 0, 1 ) = 0.50;
        hp( 0, 2 ) = 0.50;
        hp( 1, 0 ) = 0.05;
        hp( 1, 1 ) = 0.50;
        hp( 1, 2 ) = 0.50;
        Kokkos::deep_copy( pts, hp );
        open_surf.evaluateSignedDistance3D( pts, phi, norms );
        auto hphi =
            Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(), phi );
        REQUIRE( hphi( 0 ) < Scalar( 0.0 ) );
        REQUIRE( hphi( 1 ) > Scalar( 0.0 ) );
    }

    MPI_Barrier( MPI_COMM_WORLD );
    if ( rank == 0 )
        std::filesystem::remove_all( tmp_dir );
}

//---------------------------------------------------------------------------//
TEST_CASE(
    "STL slice resolves the triangle inside its bounds and honors inversion",
    "[ibm][stl]" )
{
    const auto mesh = heliosk::ibm::buildWeldedTriangleMesh(
        { { 0, 0, 0, 1, 0, 0, 0, 1, 0 } } );
    const StlSurface<> surface( mesh, true, 0, false );
    Kokkos::View<Scalar* [4]> boxes( "slice_boxes", 2 );
    Kokkos::View<int*> hits( "slice_hits", 2 );
    auto host = Kokkos::create_mirror_view( boxes );
    for ( int d = 0; d < 2; ++d )
    {
        host( 0, d ) = 0.1;
        host( 0, 2 + d ) = 0.2;
        host( 1, d ) = 0.8;
        host( 1, 2 + d ) = 0.9;
    }
    Kokkos::deep_copy( boxes, host );
    surface.intersectsBoxes<2>( boxes, hits );
    const auto h_hits =
        Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(), hits );
    REQUIRE( h_hits( 0 ) == 1 );
    REQUIRE( h_hits( 1 ) == 0 );

    Kokkos::View<Scalar* [3]> points( "points", 2 );
    Kokkos::View<Scalar* [3]> normals( "normals", 2 );
    Kokkos::View<Scalar*> phi( "phi", 2 );
    auto h_points = Kokkos::create_mirror_view( points );
    for ( int q = 0; q < 2; ++q )
    {
        h_points( q, 0 ) = 0.25;
        h_points( q, 1 ) = 0.25;
        h_points( q, 2 ) = q * 0.5;
    }
    Kokkos::deep_copy( points, h_points );
    surface.evaluateSignedDistance3D( points, phi, normals );
    const auto h_phi =
        Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(), phi );
    const auto h_normals =
        Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(), normals );
    REQUIRE( h_phi( 0 ) == 0 );
    REQUIRE( h_phi( 1 ) == Catch::Approx( -0.5 ) );
    REQUIRE( h_normals( 0, 2 ) == Catch::Approx( -1 ) );
    REQUIRE( h_normals( 1, 2 ) == Catch::Approx( -1 ) );
}

//---------------------------------------------------------------------------//
TEST_CASE( "Parity ray counts a shared edge once in either winding",
           "[ibm][stl]" )
{
    using heliosk::ibm::ParityRay;
    using heliosk::ibm::Triangle;
    const Triangle a{ { 0, 0, 1 }, { 1, 0, 1 }, { 1, 1, 1 } };
    const Triangle b{ { 0, 0, 1 }, { 1, 1, 1 }, { 0, 1, 1 } };
    const ParityRay ray{ { 0.25, 0.375, 0 }, { 0.25, 0.125, 1 }, 2 };
    REQUIRE( ray.crosses( a ) != ray.crosses( b ) );
    REQUIRE( ray.crosses( a ) == ray.crosses( { a.a, a.c, a.b } ) );
    REQUIRE( ray.crosses( b ) == ray.crosses( { b.b, b.a, b.c } ) );
    const ParityRay behind{ { 0.75, 0.625, 2 }, ray.direction, 2 };
    REQUIRE_FALSE( behind.crosses( a ) );
    REQUIRE_FALSE( behind.crosses( b ) );
}

} // namespace heliosk::test

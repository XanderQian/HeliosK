//---------------------------------------------------------------------------//
/*!
  \file test_vof_checkpoint.cpp
  \brief Cross-partition recovery of cell states and projected MAC faces.
*/
#include <chrono>
#include <filesystem>
#include <fstream>
#include <string>

#include <catch2/catch_test_macros.hpp>

#include "io/vof_checkpoint.hpp"

namespace heliosk
{
namespace vof
{
namespace checkpoint_test
{
//---------------------------------------------------------------------------//
//! Give all coordinates, components and both boundary planes distinct values.
template <bool Initialize>
bool matches( const Mesh& mesh, const MixtureState& state,
              const Cells<1>& pressure, const Faces<1>& velocity )
{
    const auto q = Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(),
                                                        state.view() );
    const auto p = Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(),
                                                        pressure.view() );
    const auto faces = faceViews( velocity );
    const std::array w{
        Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(), faces[0] ),
        Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(), faces[1] ),
        Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(), faces[2] ) };
    const auto n = mesh.blockCells();
    const int g = mesh.haloWidth();
    bool same = true;
    auto visit = [&]( Scalar& field, Scalar value )
    {
        if constexpr ( Initialize )
            field = value;
        else
            same = same && field == value;
    };
    for ( int b = 0; b < mesh.numLocalBlocks(); ++b )
    {
        const int gid = mesh.globalGrid()->localBeginGid() + b;
        for ( int i = g; i <= g + n[0]; ++i )
            for ( int j = g; j <= g + n[1]; ++j )
                for ( int k = g; k <= g + n[2]; ++k )
                {
                    const Scalar id = 100000 * gid + 1000 * i + 20 * j + k;
                    const bool x = i < g + n[0], y = j < g + n[1],
                               z = k < g + n[2];
                    if ( x && y && z )
                    {
                        visit( q( b, i, j, k, 0 ), id * 1.e-8 );
                        for ( int m = 1; m < 4; ++m )
                            visit( q( b, i, j, k, m ), id + m / 4. );
                        visit( p( b, i, j, k, 0 ), -id );
                    }
                    if ( y && z )
                        visit( w[0]( b, i, j, k, 0 ), -id - 0.25 );
                    if ( x && z )
                        visit( w[1]( b, i, j, k, 0 ), -id - 0.5 );
                    if ( x && y )
                        visit( w[2]( b, i, j, k, 0 ), -id - 0.75 );
                }
    }
    if constexpr ( Initialize )
    {
        Kokkos::deep_copy( state.view(), q );
        Kokkos::deep_copy( pressure.view(), p );
        for ( int d = 0; d < 3; ++d )
            Kokkos::deep_copy( faces[d], w[d] );
    }
    return same;
}

} // namespace checkpoint_test

//---------------------------------------------------------------------------//
TEST_CASE( "VOF restart preserves projected fields across MPI decompositions",
           "[vof][checkpoint][mpi]" )
{
    int rank;
    MPI_Comm_rank( MPI_COMM_WORLD, &rank );
    long long stamp =
        std::chrono::steady_clock::now().time_since_epoch().count();
    MPI_Bcast( &stamp, 1, MPI_LONG_LONG_INT, 0, MPI_COMM_WORLD );
    DropletInput cfg{};
    cfg.output.output_dir = "vof_checkpoint_" + std::to_string( stamp );
    cfg.high = { 2, 2, 3 };
    cfg.cells = { 16, 16, 24 };
    cfg.blocks = { 8, 8, 12 };
    cfg.periodic = { true, false, true };
    cfg.properties = { 1000, 1, 0.1, 0.01, 1 };
    cfg.end = 1;
    cfg.max_steps = 100;
    Mesh mesh( MPI_COMM_WORLD, cfg.low, cfg.high, cfg.cells, cfg.periodic, 4, 1,
               cfg.blocks );
    std::vector<Cabana::Grid::RefineFlag> flags(
        mesh.numLocalBlocks(), Cabana::Grid::RefineFlag::Keep );
    if ( mesh.globalGrid()->localBeginGid() == 0 && !flags.empty() )
        flags.front() = Cabana::Grid::RefineFlag::Refine;
    REQUIRE( mesh.adapt( flags, 0 ) );
    MixtureState state( "q", mesh.localGrid() );
    Cells<1> pressure( "pressure", mesh.localGrid() );
    Faces<1> velocity( mesh.localGrid() );
    checkpoint_test::matches<true>( mesh, state, pressure, velocity );
    if ( rank == 0 )
        std::filesystem::create_directory( cfg.output.output_dir );
    cfg.restart = checkpoint::write( mesh, state, pressure, velocity, cfg,
                                     { 13, 7, 0.25, 0.012, 0.375 } );
    Mesh single( MPI_COMM_SELF, cfg.low, cfg.high, cfg.cells, cfg.periodic, 4,
                 7, cfg.blocks );
    const auto t = checkpoint::restoreMesh( single, cfg );
    REQUIRE( t.step == 13 );
    REQUIRE( t.iterations == 7 );
    REQUIRE( t.time == 0.25 );
    REQUIRE( t.dt == 0.012 );
    REQUIRE( t.initial_volume == 0.375 );
    REQUIRE( single.numLocalBlocks() == mesh.numGlobalBlocks() );
    for ( int b = 0; b < single.numLocalBlocks(); ++b )
        REQUIRE( mesh.globalGrid()->globalLeaf( b ) ==
                 single.globalGrid()->localLeaf( b ) );
    MixtureState copy( "copy", single.localGrid() );
    Cells<1> p( "p", single.localGrid() );
    Faces<1> w( single.localGrid() );
    checkpoint::transferFields<true>( cfg.restart, single, copy, p, w );
    REQUIRE( checkpoint_test::matches<false>( single, copy, p, w ) );

    auto invalid = cfg;
    invalid.properties.sigma *= 2;
    REQUIRE_THROWS_AS( checkpoint::restoreMesh( mesh, invalid ),
                       std::invalid_argument );
    invalid = cfg;
    invalid.end = 0.2;
    REQUIRE_THROWS_AS( checkpoint::restoreMesh( mesh, invalid ),
                       std::invalid_argument );
    invalid = cfg;
    invalid.periodic[0] = false;
    REQUIRE_THROWS_AS( checkpoint::restoreMesh( mesh, invalid ),
                       std::invalid_argument );
    // Corrupt one rank's last record. All ranks must fail together.
    MPI_Barrier( MPI_COMM_WORLD );
    if ( rank == 0 )
    {
        std::fstream f( cfg.restart,
                        std::ios::binary | std::ios::in | std::ios::out );
        f.seekg( -1, std::ios::end );
        const int last = f.get();
        f.seekp( -1, std::ios::end );
        f.put( static_cast<char>( last ^ 1 ) );
    }
    MPI_Barrier( MPI_COMM_WORLD );
    REQUIRE_THROWS_AS( checkpoint::transferFields<true>(
                           cfg.restart, mesh, state, pressure, velocity ),
                       std::runtime_error );
    if ( rank == 0 )
        std::filesystem::resize_file( cfg.restart, 64 );
    REQUIRE_THROWS_AS( checkpoint::restoreMesh( mesh, cfg ),
                       std::runtime_error );
    if ( rank == 0 )
    {
        std::filesystem::remove( cfg.restart );
        std::filesystem::remove( cfg.output.output_dir );
    }
}

} // namespace vof
} // namespace heliosk

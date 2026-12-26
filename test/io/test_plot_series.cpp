//---------------------------------------------------------------------------//
/*!
  \file test_plot_series.cpp
  \brief Verify ordered publication, failure propagation and PMPIO references.
*/
#include "io/plot_series.hpp"

#include <chrono>
#include <fstream>

#include <catch2/catch_test_macros.hpp>
#include <silo.h>

namespace heliosk
{
namespace io
{
//---------------------------------------------------------------------------//
TEST_CASE( "Silo snapshots own their values and report failures on finish",
           "[io][silo]" )
{
    int rank;
    MPI_Comm_rank( MPI_COMM_WORLD, &rank );
    const auto dir =
        std::filesystem::temp_directory_path() /
        ( "heliosk_series_" + std::to_string( rank ) + "_" +
          std::to_string(
              std::chrono::steady_clock::now().time_since_epoch().count() ) );
    SiloConfig cfg;
    cfg.asynchronous = true;
    cfg.merge_blocks = true;
    cfg.output_dir = dir.string();
    cfg.filename_by_time = true;
    cfg.time_digits = 2;
    PlotSeries plots( cfg, MPI_COMM_SELF );
    PlotPatch patch{};
    patch.cells.fill( 1 );
    patch.spacing.fill( 1 );
    const auto submit = [&]( int cycle, double time )
    {
        auto& frame = plots.nextFrame();
        frame.cycle = cycle;
        frame.time = time;
        frame.patches = { patch, patch };
        frame.patches.back().index[0] = 1;
        frame.patches.back().low[0] = 1;
        frame.patches.back().offset = 1;
        frame.names = { "rho" };
        frame.values = { { 1.0 + cycle, 2.0 + cycle } };
        plots.publish();
    };
    for ( int i = 0; i < 4; ++i )
        submit( i, i * 0.1 );
    plots.finish();
    submit( 4, 0.301 );
    CHECK_THROWS_AS( plots.finish(), std::runtime_error );

    std::ifstream index( dir / "plt.visit" );
    for ( int i = 0; i < 4; ++i )
    {
        std::string name;
        REQUIRE( std::getline( index, name ) );
        CHECK( name == "plt_t0." + std::to_string( i ) + "0.silo" );
        auto* db = DBOpen( ( dir / name ).string().c_str(), DB_PDB, DB_READ );
        REQUIRE( db );
        auto* mesh = DBGetMultimesh( db, "mesh" );
        REQUIRE( mesh );
        REQUIRE( mesh->nblocks == 1 );
        DBFreeMultimesh( mesh );
        auto* rho = DBGetQuadvar( db, "/block_0/rho" );
        REQUIRE( rho );
        REQUIRE( rho->nels == 2 );
        CHECK( static_cast<double*>( rho->vals[0] )[0] == 1.0 + i );
        CHECK( static_cast<double*>( rho->vals[0] )[1] == 2.0 + i );
        DBFreeQuadvar( rho );
        DBClose( db );
    }
    CHECK( index.peek() == std::char_traits<char>::eof() );
    std::filesystem::remove_all( dir );
#ifndef HELIOSK_ENABLE_HDF5
    cfg.format = PlotFormat::Hdf5;
    CHECK_THROWS_AS( PlotSeries( cfg, MPI_COMM_SELF ), std::invalid_argument );
#endif
}

//---------------------------------------------------------------------------//
TEST_CASE( "PMPIO publishes merged rank groups only after successful writes",
           "[io][silo][mpi]" )
{
    int rank, size;
    MPI_Comm_rank( MPI_COMM_WORLD, &rank );
    MPI_Comm_size( MPI_COMM_WORLD, &size );
    if ( size < 2 )
        return;
    auto seed = static_cast<unsigned long long>(
        std::chrono::steady_clock::now().time_since_epoch().count() );
    MPI_Bcast( &seed, 1, MPI_UNSIGNED_LONG_LONG, 0, MPI_COMM_WORLD );
    const auto dir = std::filesystem::temp_directory_path() /
                     ( "heliosk_groups_" + std::to_string( seed ) );
    SiloConfig cfg;
    cfg.output_dir = dir.string();
    cfg.num_groups = 2;
    cfg.merge_blocks = true;
    PlotPatch patch{};
    patch.cells.fill( 1 );
    patch.spacing.fill( 1 );
    patch.low[0] = patch.index[0] = 2 * rank;
    PlotFrame frame;
    frame.patches = { patch, patch };
    frame.patches.back().index[0]++;
    frame.patches.back().low[0]++;
    frame.patches.back().offset = 1;
    frame.names = { "rho" };
    frame.values = { { 1.0 + rank, 2.0 + rank } };
    const auto file = writePlotFrame( frame, cfg, MPI_COMM_WORLD );
    if ( rank == 0 )
    {
        auto* db = DBOpen( file.c_str(), DB_PDB, DB_READ );
        REQUIRE( db );
        auto* mesh = DBGetMultimesh( db, "mesh" );
        REQUIRE( mesh );
        REQUIRE( mesh->nblocks == size );
        CHECK( std::string( mesh->meshnames[size - 1] ) ==
               "plt00000_group_1.silo:/block_" + std::to_string( size - 1 ) +
                   "/mesh" );
        DBFreeMultimesh( mesh );
        DBClose( db );
        CHECK( std::filesystem::exists( dir / "plt00000_group_1.silo" ) );
        std::filesystem::create_directory( dir / "plt00001.silo" );
    }
    MPI_Barrier( MPI_COMM_WORLD );
    frame.cycle = 1;
    cfg.num_groups = 1;
    CHECK_THROWS( writePlotFrame( frame, cfg, MPI_COMM_WORLD ) );
    if ( rank == 0 )
        frame.values[0].pop_back();
    frame.cycle = 2;
    CHECK_THROWS_AS( writePlotFrame( frame, cfg, MPI_COMM_WORLD ),
                     std::invalid_argument );
    cfg.asynchronous = true;
    CHECK_THROWS_AS( PlotSeries( cfg, MPI_COMM_WORLD ), std::invalid_argument );
    if ( rank == 0 )
    {
        std::ifstream index( dir / "plt.visit" );
        std::string name;
        CHECK( std::getline( index, name ) );
        CHECK( name == "plt00000.silo" );
        CHECK( index.peek() == std::char_traits<char>::eof() );
        std::filesystem::remove_all( dir );
    }
}
} // namespace io
} // namespace heliosk

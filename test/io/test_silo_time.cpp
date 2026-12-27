//---------------------------------------------------------------------------//
/*! \file test_silo_time.cpp
    \brief Physical-time plotfile series, metadata and collision protection.
*/
#ifdef HELIOSK_MODEL_SHARP_INTERFACE
#include "io/silo_writer.hpp"
#include "solver/compressible_flow.hpp"
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <filesystem>
#include <fstream>

TEST_CASE( "Time-named Silo series retains cycles and prevents frame overwrite",
           "[sharp_interface][io][mpi]" )
{
    using namespace heliosk;
    const auto repo = std::filesystem::path( __FILE__ )
                          .parent_path()
                          .parent_path()
                          .parent_path();
    auto cfg = io::loadInputFile(
        ( repo / "examples/oscillating_drop_sharp_2d.yaml" ).string() );
    cfg.num_cells.fill( 32 );
    cfg.amr.enabled = false;
    cfg.amr.block_cells.fill( sharp_halo_width > 8 ? 16 : 8 );
    cfg.output.output_dir =
        ( repo / "build/validation/silo_time_series" ).string();
    cfg.output.prefix = "phase";
    cfg.output.num_groups = 2;
    cfg.output.filename_by_time = true;
    cfg.output.time_digits = 6;
    int rank = 0, ranks = 1;
    MPI_Comm_rank( MPI_COMM_WORLD, &rank );
    MPI_Comm_size( MPI_COMM_WORLD, &ranks );
    if ( rank == 0 )
        std::filesystem::remove_all( cfg.output.output_dir );
    MPI_Barrier( MPI_COMM_WORLD );
    solver::CompressibleFlow solver( MPI_COMM_WORLD, cfg );
    const auto write = [&]( int step, double time )
    {
        return io::writeSiloPlotfile<WritePolicy>(
            solver.mesh(), solver.state(), solver.params(), step, time,
            cfg.output );
    };
    CHECK( std::filesystem::path( write( 0, 0.0 ) ).filename() ==
           "phase_t0.000000.silo" );
    CHECK( std::filesystem::path( write( 2611, 0.01 ) ).filename() ==
           "phase_t0.010000.silo" );
    CHECK( std::filesystem::path( write( 5212, 0.02 ) ).filename() ==
           "phase_t0.020000.silo" );
    CHECK_THROWS( write( 5213, 0.0200001 ) );
    if ( rank == 0 )
    {
        std::ifstream manifest( std::filesystem::path( cfg.output.output_dir ) /
                                "phase.visit" );
        std::vector<std::string> entries;
        for ( std::string entry; std::getline( manifest, entry ); )
            entries.push_back( entry );
        CHECK( entries == std::vector<std::string>{ "phase_t0.000000.silo",
                                                    "phase_t0.010000.silo",
                                                    "phase_t0.020000.silo" } );
        const auto path = std::filesystem::path( cfg.output.output_dir ) /
                          "phase_t0.020000.silo";
        auto* file = DBOpen( path.c_str(), DB_UNKNOWN, DB_READ );
        REQUIRE( file != nullptr );
        auto* mesh = DBGetQuadmesh( file, "/block_0/mesh" );
        REQUIRE( mesh != nullptr );
        CHECK( mesh->cycle == 5212 );
        CHECK( mesh->dtime == Catch::Approx( 0.02 ) );
        DBFreeQuadmesh( mesh );
        DBClose( file );
        if ( ranks > 1 )
            CHECK( std::filesystem::exists(
                std::filesystem::path( cfg.output.output_dir ) /
                "phase_t0.020000_group_1.silo" ) );
    }
    cfg.output.prefix = "legacy";
    cfg.output.filename_by_time = false;
    CHECK( std::filesystem::path( write( 2611, 0.01 ) ).filename() ==
           "legacy02611.silo" );
    MPI_Barrier( MPI_COMM_WORLD );
    if ( rank == 0 )
        std::filesystem::remove_all( cfg.output.output_dir );
}
#endif // end HELIOSK_MODEL_SHARP_INTERFACE

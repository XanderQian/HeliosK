#include "solver/compressible_flow.hpp"
#include <catch2/catch_test_macros.hpp>
#include <filesystem>
#include <silo.h>
#include <string>
#include <unistd.h>

TEST_CASE( "Laser solver writes SI material and deposition fields to Silo",
           "[laser][mpi][io][run]" )
{
    using namespace heliosk;
    io::SimulationInput input;
    input.case_name = "laser_linear_ramp";
    input.high_corner.fill( 8.0e-6 );
    input.high_corner[0] = 16.0e-6;
    input.num_cells.fill( 4 );
    input.num_cells[0] = 16;
    input.periodic.fill( true );
    input.periodic[0] = false;
    for ( std::size_t d = 0; d < Dim; ++d )
        for ( int side = 0; side < 2; ++side )
            input.boundaries.setFace( d, side,
                                      d == 0 ? boundary::Condition::ZeroGradient
                                             : boundary::Condition::Periodic );
    input.max_time = 1.0e-16;
    input.max_steps = 1;
    input.laser.enabled = true;
    laser::Pulse pulse;
    pulse.type = "flat_top";
    pulse.start = 0.0;
    pulse.end = 1.0;
    pulse.peak_power = 1.0e3;
    input.laser.pulses.push_back( pulse );
    laser::Beam beam;
    beam.wavelength = 1.0e-6;
    beam.num_rays = 4;
    beam.grid_type = Dim == 2 ? "uniform_1d" : "radial";
    beam.lens_position.fill( 4.0e-6 );
    beam.target_position.fill( 4.0e-6 );
    beam.lens_position[0] = -1.0e-6;
    beam.target_position[0] = 16.0e-6;
    beam.lens_semi_axes.fill( 1.0e-6 );
    beam.target_semi_axes.fill( 1.0e-6 );
    input.laser.beams.push_back( beam );
    int rank, pid = static_cast<int>( getpid() );
    MPI_Comm_rank( MPI_COMM_WORLD, &rank );
    MPI_Bcast( &pid, 1, MPI_INT, 0, MPI_COMM_WORLD );
    input.output.output_dir =
        "/tmp/heliosk_laser_smoke_" + std::to_string( pid );
    input.output.prefix = "laser";
    input.output.plot_interval = 1;
    input.laser.summary_csv = input.output.output_dir + "/energy.csv";
    solver::CompressibleFlow solver( MPI_COMM_WORLD, input );
    solver.run();
    CHECK( solver.stepCount() == 1 );
    if ( rank == 0 )
    {
        const auto filename = input.output.output_dir + "/laser00001.silo";
        DBfile* db = DBOpen( filename.c_str(), DB_PDB, DB_READ );
        REQUIRE( db != nullptr );
        for ( const auto& name : laser::diagnostic_names )
        {
            DBmultivar* multi = DBGetMultivar( db, name.c_str() );
            REQUIRE( multi != nullptr );
            CHECK( multi->nvars == solver.mesh().numGlobalBlocks() );
            DBFreeMultivar( multi );
        }
        DBquadvar* ne = DBGetQuadvar( db, "/block_0/ne" );
        REQUIRE( ne != nullptr );
        CHECK( static_cast<double*>( ne->vals[0] )[0] > 0.0 );
        DBFreeQuadvar( ne );
        DBClose( db );
        CHECK( std::filesystem::exists( input.laser.summary_csv ) );
    }
}

//---------------------------------------------------------------------------//
/*!
  \file test_compressible_checkpoint.cpp
  \brief Continued compressible runs, partition changes and damaged records.
*/
#include <chrono>
#include <filesystem>
#include <fstream>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "../mesh/conserved_integral.hpp"
#include "solver/compressible_flow.hpp"

namespace heliosk
{
namespace test
{
using solver::CompressibleFlow;

//! Compare every owned component, including the level set and both GFM states.
static void sameFlow( const CompressibleFlow& a, const CompressibleFlow& b )
{
    REQUIRE( a.stepCount() == b.stepCount() );
    REQUIRE( a.time() == Catch::Approx( b.time() ).epsilon( 1.e-12 ) );
    REQUIRE( a.mesh().numLocalBlocks() == b.mesh().numLocalBlocks() );
    const auto pa = a.positivityCounts(), pb = b.positivityCounts();
    REQUIRE( pa.reconstructions == pb.reconstructions );
    REQUIRE( pa.fluxes == pb.fluxes );
    REQUIRE( pa.inconclusive_splits == pb.inconclusive_splits );
    const auto qa = Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(),
                                                         a.state().view() );
    const auto qb = Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(),
                                                         b.state().view() );
    const auto own =
        a.state().indexSpace( Cabana::Grid::Own(), Cabana::Grid::Local() );
    Scalar error = 0;
    for ( int l = 0; l < a.mesh().numLocalBlocks(); ++l )
    {
        REQUIRE( a.mesh().globalGrid()->localLeaf( l ) ==
                 b.mesh().globalGrid()->localLeaf( l ) );
        for ( int i = own.min( 1 ); i < own.max( 1 ); ++i )
            for ( int j = own.min( 2 ); j < own.max( 2 ); ++j )
                for ( int k = firstK( own ); k < pastLastK( own ); ++k )
                    for ( int c = 0; c < ModelType::ConservedIndex::ncons; ++c )
                    {
                        const auto x = mesh::component( qa, l, i, j, k, c );
                        const auto y = mesh::component( qb, l, i, j, k, c );
                        if ( !std::isfinite( x ) || !std::isfinite( y ) )
                            FAIL( "Nonfinite state after restart" );
                        error = std::max( error, std::abs( x - y ) /
                                                     ( 1 + std::abs( x ) ) );
                    }
    }
    REQUIRE( error < 1.e-11 );
}

TEST_CASE( "AMR restart preserves a complete step across MPI repartitioning",
           "[io][checkpoint][mpi][multiphase][sharp_interface]" )
{
    int rank;
    MPI_Comm_rank( MPI_COMM_WORLD, &rank );
    long long stamp =
        std::chrono::steady_clock::now().time_since_epoch().count();
    MPI_Bcast( &stamp, 1, MPI_LONG_LONG_INT, 0, MPI_COMM_WORLD );
    const auto dir = "flow_checkpoint_" + std::to_string( stamp );
    io::SimulationInput cfg;
    cfg.boundaries.types.fill( boundary::Condition::ZeroGradient );
#if defined( HELIOSK_MODEL_SHARP_INTERFACE ) ||                                \
    defined( HELIOSK_MODEL_SHARP_CUT_CELL )
    constexpr int halo = sharp_halo_width;
#else
    constexpr int halo = ReconstructorType::requiredNumGhost();
#endif
    constexpr int width = std::max( 8, 2 * halo );
    cfg.num_cells.fill( width );
    cfg.num_cells[0] = 2 * width;
    cfg.amr.block_cells.fill( width );
    cfg.amr.enabled = true;
    cfg.amr.max_level = 1;
    cfg.amr.regrid_interval = 2;
    cfg.amr.order = Cabana::Grid::AdaptiveBlockOrder::Hilbert;
    cfg.cfl = 0.15;
    cfg.max_time = 1;
    cfg.max_steps = 4;
#if defined( HELIOSK_MODEL_TWO_PHASE ) ||                                      \
    defined( HELIOSK_MODEL_SHARP_INTERFACE ) ||                                \
    defined( HELIOSK_MODEL_SHARP_CUT_CELL )
    cfg.case_name = "two_phase_droplet";
    cfg.two_phase.center.fill( 0.5 );
    cfg.two_phase.velocity[0] = 0.1;
#if defined( HELIOSK_MODEL_SHARP_INTERFACE ) ||                                \
    defined( HELIOSK_MODEL_SHARP_CUT_CELL )
    cfg.eos_params.reinitialization_interval =
        model::MaterialCutCell<ModelType> ? 1 : 2;
    cfg.eos_params.reinitialization_steps = 1;
#else
    cfg.eos_params.interface_width = 0.04;
#endif
#else
    cfg.case_name = "sod";
#ifdef HELIOSK_MODEL_NAVIER_STOKES
    cfg.eos_params.enabled = true;
    cfg.eos_params.shear_viscosity = 1.e-4;
    cfg.ibm.enable = true;
    auto& solid = cfg.ibm.spheres.emplace_back();
    solid.center.fill( 0.5 );
    solid.center[0] = 0.25;
    solid.radius = 0.137;
#endif
#endif
    CompressibleFlow reference( MPI_COMM_SELF, cfg );
    reference.run();
    cfg.readCheckpoints(
        YAML::Load( "checkpoint: {interval: 1, keep: 2, directory: " + dir +
                    "}\ntime: {segment_steps: 3}" ) );
    CompressibleFlow first( MPI_COMM_WORLD, cfg );
    first.run();
    REQUIRE( first.stepCount() == 3 );
    REQUIRE( first.mesh().numGlobalBlocks() > 2 );
    REQUIRE_FALSE( std::filesystem::exists( dir + "/chk00000001.hkc" ) );
    REQUIRE( std::filesystem::exists( dir + "/chk00000002.hkc" ) );
    const auto path = dir + "/chk00000003.hkc";
    REQUIRE( std::filesystem::exists( path ) );
    REQUIRE_FALSE( std::filesystem::exists( path + ".part" ) );
    if ( rank == 0 )
        std::ofstream( dir + "/chk00000004.hkc.part" ) << "incomplete";
    MPI_Barrier( MPI_COMM_WORLD );
    cfg.checkpoint_interval = cfg.segment_steps = 0;
    cfg.restart = "latest";
    // The initial condition must not be evaluated during a restart.
    cfg.case_name = "unused";
    CompressibleFlow resumed( MPI_COMM_SELF, cfg );
    REQUIRE( resumed.time() == first.time() );
    REQUIRE( resumed.stepCount() == first.stepCount() );
    resumed.run();
    sameFlow( reference, resumed );

    auto changed = cfg;
    changed.output.output_dir = dir;
    changed.output.plot_interval = 1;
    changed.output.prefix = "previous";
    if ( rank == 0 )
        std::ofstream( dir + "/previous00004.silo" ) << "later result";
    MPI_Barrier( MPI_COMM_WORLD );
    REQUIRE_THROWS_AS( CompressibleFlow( MPI_COMM_WORLD, changed ),
                       std::runtime_error );
    changed.max_steps = 3;
    CompressibleFlow complete( MPI_COMM_WORLD, changed );
    complete.run();
    CHECK_FALSE( std::filesystem::exists( dir + "/previous00003.silo" ) );
    changed = cfg;
#ifdef HELIOSK_MODEL_SHARP_CUT_CELL
    changed.eos_params.gas.gamma += 0.1;
#else
    changed.eos_params.gamma += 0.1;
#endif
    REQUIRE_THROWS_AS( CompressibleFlow( MPI_COMM_WORLD, changed ),
                       std::invalid_argument );
    changed = cfg;
    changed.max_steps = 2;
    REQUIRE_THROWS_AS( CompressibleFlow( MPI_COMM_WORLD, changed ),
                       std::invalid_argument );
    cfg.restart = path + ".part";
    REQUIRE_THROWS_AS( CompressibleFlow( MPI_COMM_WORLD, cfg ),
                       std::runtime_error );
    cfg.restart = path;
    if ( rank == 0 )
    {
        std::fstream f( path, std::ios::binary | std::ios::in | std::ios::out );
        f.seekg( -1, std::ios::end );
        const int last = f.get();
        f.seekp( -1, std::ios::end );
        f.put( static_cast<char>( last ^ 1 ) );
    }
    MPI_Barrier( MPI_COMM_WORLD );
    REQUIRE_THROWS_AS( CompressibleFlow( MPI_COMM_WORLD, cfg ),
                       std::runtime_error );
    if ( rank == 0 )
        std::filesystem::remove_all( dir );
}

TEST_CASE( "Checkpoint settings and wall-time segments are collective",
           "[io][checkpoint]" )
{
    io::CheckpointSchedule cfg;
    REQUIRE_THROWS(
        cfg.readCheckpoints( YAML::Load( "time: {segment_steps: 0.5}" ) ) );
    REQUIRE_THROWS(
        cfg.readCheckpoints( YAML::Load( "time: {segment_wall_time: 2h}" ) ) );
    cfg.readCheckpoints( YAML::Load(
        "restart: {file: latest}\ncheckpoint: {wall_time_interval: 1.e6}\n"
        "time: {segment_wall_time: 1.e-12}" ) );
    REQUIRE( cfg.restart == "latest" );
    io::checkpoint::Series series( MPI_COMM_WORLD, cfg, 13, 0 );
    REQUIRE_FALSE( series.due( 13, 0, true ) );
    MPI_Barrier( MPI_COMM_WORLD );
    REQUIRE( series.due( 14, 0.1, false ) );
    REQUIRE( series.finished() );
    io::CheckpointSchedule physical;
    physical.readCheckpoints( YAML::Load(
        "checkpoint: {time_interval: 1}\ntime: {segment_time: 0.75}" ) );
    io::checkpoint::Series steps( MPI_COMM_WORLD, physical, 8, 2.5 );
    REQUIRE_FALSE( steps.due( 9, 2.75, false ) );
    REQUIRE( steps.due( 10, 3.125, false ) );
    REQUIRE_FALSE( steps.finished() );
    REQUIRE( steps.due( 11, 3.25, false ) );
    REQUIRE( steps.finished() );
    for ( const auto* yaml :
          { "checkpoint: {interval: -1}", "checkpoint: {keep: 0}",
            "checkpoint: {wall_time_interval: .nan}", "restart: ''",
            "time: {segment_steps: 3}", "checkpoint: {steps: 1}",
            "output: {checkpoint_interval: 2}\ncheckpoint: {interval: 3}" } )
        REQUIRE_THROWS_AS(
            io::CheckpointSchedule{}.readCheckpoints( YAML::Load( yaml ) ),
            std::invalid_argument );
}

TEST_CASE( "Retention follows the resumed head and preserves unrelated files",
           "[io][checkpoint]" )
{
    namespace fs = std::filesystem;
    int rank;
    MPI_Comm_rank( MPI_COMM_WORLD, &rank );
    const auto stamp =
        std::chrono::steady_clock::now().time_since_epoch().count();
    const auto dir = fs::path( "series_" + std::to_string( stamp ) + "_" +
                               std::to_string( rank ) );
    fs::create_directory( dir );
    const auto file = [&]( int step )
    { return dir / io::checkpoint::filename( step, ".hkc" ); };
    std::ofstream( file( 1 ) ) << "unrelated";
    io::CheckpointSchedule cfg;
    cfg.checkpoint_interval = 1;
    cfg.checkpoint_keep = 2;
    for ( int step = 2; step <= 4; ++step )
    {
        io::checkpoint::Series job( MPI_COMM_SELF, cfg, step - 1, step - 1 );
        std::ofstream( file( step ) ) << "saved state";
        job.keep( step, file( step ).string() );
        cfg.restart = file( step ).string();
    }
    REQUIRE( fs::exists( file( 1 ) ) );
    REQUIRE_FALSE( fs::exists( file( 2 ) ) );
    REQUIRE( fs::exists( file( 3 ) ) );
    REQUIRE( fs::exists( file( 4 ) ) );
    std::ofstream( file( 3 ) ) << "independent replacement";
    io::checkpoint::Series next( MPI_COMM_SELF, cfg, 4, 4 );
    std::ofstream( file( 5 ) ) << "saved state";
    next.keep( 5, file( 5 ).string() );
    REQUIRE( fs::exists( file( 3 ) ) );
    // Starting a new branch from an earlier step must not prune the old head.
    cfg.restart = file( 4 ).string();
    cfg.checkpoint_keep = 1;
    io::checkpoint::Series branch( MPI_COMM_SELF, cfg, 4, 4 );
    std::ofstream( file( 6 ) ) << "other branch";
    branch.keep( 6, file( 6 ).string() );
    REQUIRE( fs::exists( file( 4 ) ) );
    REQUIRE( fs::exists( file( 5 ) ) );
    REQUIRE( fs::exists( file( 6 ) ) );
    fs::remove_all( dir );
}

#if HELIOSK_DIM == 2 && !defined( HELIOSK_MODEL_TWO_PHASE ) &&                 \
    !defined( HELIOSK_MODEL_SHARP_INTERFACE ) &&                               \
    !defined( HELIOSK_MODEL_SHARP_CUT_CELL )
TEST_CASE( "Annular AMR continues a time-dependent inlet across two restarts",
           "[io][checkpoint][axisymmetric][boundary]" )
{
    auto cfg = io::parseInputString( R"(
case: mach3_flow
mesh:
  coordinates: axisymmetric
  high: [1, 0.5]
  ncells: [64, 32]
boundary:
  y_hi: symmetry
  x_lo: supersonic_inlet
  x_lo_profile: [[0, 1.4, 3, 0, 1], [0.03, 1.5, 3, 0, 1]]
  x_hi: supersonic_outlet
  x_hi_sponge: {width: 0.2, rate: 12, prim: [1.4, 3, 0, 1]}
amr:
  enable: true
  order: hilbert
  block_cells: [8, 8]
  max_level: 1
  regrid_interval: 3
  refine_threshold: 0.001
  derefine_threshold: 0.0001
  safety_zone: 0
  cuda_graph: true
time: {cfl: 0.25, max_time: 0.1, max_steps: 18}
output: {plot_interval: 0}
)" );
    CompressibleFlow reference( MPI_COMM_SELF, cfg );
    reference.run();

    int rank;
    MPI_Comm_rank( MPI_COMM_WORLD, &rank );
    const auto stamp =
        std::chrono::steady_clock::now().time_since_epoch().count();
    const auto dir =
        "pulse_" + std::to_string( stamp ) + "_" + std::to_string( rank );
    cfg.checkpoint_directory = dir;
    cfg.checkpoint_interval = cfg.segment_steps = 6;
    CompressibleFlow start( MPI_COMM_SELF, cfg );
    start.run();
    REQUIRE( start.stepCount() == 6 );
    REQUIRE( start.mesh().numGlobalBlocks() > 32 );
    cfg.restart = "latest";
    cfg.axisymmetric = false;
    REQUIRE_THROWS_AS( CompressibleFlow( MPI_COMM_SELF, cfg ),
                       std::invalid_argument );
    cfg.axisymmetric = true;
    CompressibleFlow next( MPI_COMM_SELF, cfg );
    next.run();
    REQUIRE( next.stepCount() == 12 );
    CompressibleFlow end( MPI_COMM_SELF, cfg );
    end.run();
    sameFlow( reference, end );
    CHECK_FALSE( std::filesystem::exists( dir + "/chk00000006.hkc" ) );
    std::filesystem::remove_all( dir );
}

TEST_CASE( "Laser restart preserves the heat source, pulse clock and energy",
           "[io][checkpoint][laser]" )
{
    const auto root = std::filesystem::path( __FILE__ )
                          .parent_path()
                          .parent_path()
                          .parent_path();
    auto cfg = io::loadInputFile(
        ( root / "examples/laser_linear_ramp_2d.yaml" ).string() );
    int rank;
    MPI_Comm_rank( MPI_COMM_WORLD, &rank );
    const auto stamp =
        std::chrono::steady_clock::now().time_since_epoch().count();
    const auto dir = "heat_checkpoint_" + std::to_string( stamp ) + "_" +
                     std::to_string( rank );
    cfg.max_steps = 4;
    cfg.max_time = cfg.laser.pulses.front().end = 1.e-9;
    cfg.output.plot_interval = 0;
    cfg.laser.write_ray_paths_every = 0;
    cfg.laser.summary_csv.clear();
    CompressibleFlow reference( MPI_COMM_SELF, cfg );
    reference.run();
    cfg.checkpoint_directory = dir;
    cfg.segment_steps = 2;
    cfg.checkpoint_interval = 10;
    cfg.laser.summary_csv = dir + "/summary.csv";
    CompressibleFlow first( MPI_COMM_SELF, cfg );
    first.run();
    REQUIRE( first.stepCount() == 2 );
    REQUIRE( first.depositedEnergy() > 0 );
    cfg.restart = "latest";
    CompressibleFlow resumed( MPI_COMM_SELF, cfg );
    REQUIRE( resumed.depositedEnergy() == first.depositedEnergy() );
    REQUIRE( resumed.computeDt( cfg.cfl ) == first.computeDt( cfg.cfl ) );
    resumed.run();
    REQUIRE( resumed.depositedEnergy() ==
             Catch::Approx( reference.depositedEnergy() ).epsilon( 1.e-12 ) );
    sameFlow( reference, resumed );
    std::ifstream in( cfg.laser.summary_csv );
    REQUIRE( std::count( std::istreambuf_iterator<char>( in ),
                         std::istreambuf_iterator<char>(), '\n' ) == 5 );
    cfg.restart = dir + "/chk00000002.hkc";
    REQUIRE_THROWS_AS( CompressibleFlow( MPI_COMM_SELF, cfg ),
                       std::runtime_error );
    std::filesystem::remove_all( dir );
}
#endif
} // namespace test
} // namespace heliosk

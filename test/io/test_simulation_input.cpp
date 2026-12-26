#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "io/simulation_input.hpp"
#include "solver/compressible_flow.hpp"

using heliosk::ModelType;
using heliosk::Scalar;
using heliosk::boundary::Condition;
using heliosk::boundary::faceIndex;
using heliosk::io::parseInputString;
using heliosk::solver::CompressibleFlow;

TEST_CASE( "YAML input parser reads boundaries, CFL, limits, output, and case",
           "[io][input]" )
{
    const std::string yaml = ( heliosk::Dim == 3 ) ? R"(
case: kh_instability
mesh:
  low: [-1.0, 0.0, 0.0]
  high: [1.0, 2.0, 0.5]
  ncells: [32, 16, 4]
  periodic: [false, true, true]
  decompose: [true, false, true]
eos:
  gamma: 1.6666666667
boundary:
  x_lo: fixed_value
  x_lo_prim: [2.0, 1.5, 0.0, 0.0, 3.0]
  x_hi: wall
time:
  cfl: 0.35
  max_time: 0.2
  max_steps: 500
output:
  dir: /tmp/heliosk_cfg_out
  prefix: kh
  plot_interval: 25
  num_groups: 2
)"
                                                   : R"(
case: kh_instability
mesh:
  low: [-1.0, 0.0]
  high: [1.0, 2.0]
  ncells: [32, 16]
  periodic: [false, true]
  decompose: [true, false]
eos:
  gamma: 1.6666666667
boundary:
  x_lo: fixed_value
  x_lo_prim: [2.0, 1.5, 0.0, 3.0]
  x_hi: wall
time:
  cfl: 0.35
  max_time: 0.2
  max_steps: 500
output:
  dir: /tmp/heliosk_cfg_out
  prefix: kh
  plot_interval: 25
  num_groups: 2
)";

    const auto cfg = parseInputString( yaml );
    REQUIRE( cfg.case_name == "kh_instability" );
    REQUIRE( cfg.low_corner[0] == Catch::Approx( -1.0 ) );
    REQUIRE( cfg.high_corner[1] == Catch::Approx( 2.0 ) );
    REQUIRE( cfg.num_cells[0] == 32 );
    REQUIRE_FALSE( cfg.periodic[0] );
    REQUIRE( cfg.periodic[1] );
    REQUIRE( cfg.decompose[0] );
    REQUIRE_FALSE( cfg.decompose[1] );
    if constexpr ( heliosk::Dim == 3 )
        REQUIRE( cfg.decompose[2] );
    REQUIRE( cfg.eos_params.gamma == Catch::Approx( 1.6666666667 ) );

    REQUIRE( cfg.boundaries.types[faceIndex( 0, 0 )] == Condition::FixedValue );
    REQUIRE( cfg.boundaries.types[faceIndex( 0, 1 )] == Condition::Wall );
    REQUIRE( cfg.boundaries.types[faceIndex( 1, 0 )] == Condition::Periodic );

    // Fixed primitive [rho=2, u=1.5, 0[, 0], p=3] -> rhou = 3.0
    REQUIRE( cfg.boundaries.fixed_states[faceIndex( 0, 0 )]
                                        [ModelType::ConservedIndex::rho] ==
             Catch::Approx( 2.0 ) );
    REQUIRE( cfg.boundaries.fixed_states[faceIndex( 0, 0 )]
                                        [ModelType::ConservedIndex::rhou] ==
             Catch::Approx( 3.0 ) );

    REQUIRE( cfg.cfl == Catch::Approx( 0.35 ) );
    REQUIRE( cfg.max_time == Catch::Approx( 0.2 ) );
    REQUIRE( cfg.max_steps == 500 );
    REQUIRE( cfg.output.output_dir == "/tmp/heliosk_cfg_out" );
    REQUIRE( cfg.output.prefix == "kh" );
    REQUIRE( cfg.output.plot_interval == 25 );
    REQUIRE( cfg.output.num_groups == 2 );
    CHECK( cfg.output.format == heliosk::io::PlotFormat::Silo );
    CHECK_FALSE( cfg.output.asynchronous );
    CHECK_FALSE( cfg.output.merge_blocks );
    const auto output =
        parseInputString(
            yaml +
            "  format: hdf5\n  asynchronous: true\n  merge_blocks: true\n" )
            .output;
    CHECK( output.format == heliosk::io::PlotFormat::Hdf5 );
    CHECK( output.asynchronous );
    CHECK( output.merge_blocks );
    CHECK_THROWS( parseInputString( yaml + "  format: unknown\n" ) );
}

TEST_CASE( "YAML input parser rejects inconsistent or invalid configurations",
           "[io][input]" )
{
    // Periodic mesh axis with non-periodic boundary condition must fail.
    const std::string mismatch_yaml = ( heliosk::Dim == 3 ) ? R"(
case: sod
mesh:
  periodic: [true, true, true]
boundary:
  x_lo: wall
time:
  max_time: 0.1
)"
                                                            : R"(
case: sod
mesh:
  periodic: [true, true]
boundary:
  x_lo: wall
time:
  max_time: 0.1
)";
    REQUIRE_THROWS_AS( parseInputString( mismatch_yaml ), std::runtime_error );

    // Unknown case name must fail.
    REQUIRE_THROWS_AS( parseInputString( R"(
case: invalid_case_xyz
time:
  max_time: 0.1
)" ),
                       std::runtime_error );

    // Out-of-range CFL must fail.
    REQUIRE_THROWS_AS( parseInputString( R"(
case: sod
time:
  cfl: 1.5
  max_time: 0.1
)" ),
                       std::runtime_error );

    // AMR defaults to disabled when omitted; explicit amr section toggles it.
    const auto def_cfg = parseInputString( R"(
case: sod
time:
  max_time: 0.1
)" );
    REQUIRE_FALSE( def_cfg.amr.enabled );
    REQUIRE_FALSE( def_cfg.amr.cuda_graph );
    using Order = Cabana::Grid::AdaptiveBlockOrder;
    REQUIRE( def_cfg.amr.order == Order::Morton );
    REQUIRE_THROWS_AS(
        parseInputString(
            "case: sod\ntime: {max_time: 0.1}\namr: {order: invalid}\n" ),
        std::invalid_argument );

    const std::string amr_yaml = ( heliosk::Dim == 3 ) ? R"(
case: sod
mesh:
  ncells: [64, 1, 1]
  periodic: [false, true, true]
boundary:
  lo: [zero_gradient, periodic, periodic]
  hi: [zero_gradient, periodic, periodic]
time:
  max_time: 0.1
amr:
  enable: true
  order: hilbert
  cuda_graph: true
  max_level: 2
  block_cells: [16, 1, 1]
  regrid_interval: 4
  refine_threshold: 0.25
  derefine_threshold: 0.04
  safety_zone: 1
)"
                                                       : R"(
case: sod
mesh:
  ncells: [64, 1]
  periodic: [false, true]
boundary:
  lo: [zero_gradient, periodic]
  hi: [zero_gradient, periodic]
time:
  max_time: 0.1
amr:
  enable: true
  order: hilbert
  cuda_graph: true
  max_level: 2
  block_cells: [16, 1]
  regrid_interval: 4
  refine_threshold: 0.25
  derefine_threshold: 0.04
  safety_zone: 1
)";
    const auto amr_cfg = parseInputString( amr_yaml );
    REQUIRE( amr_cfg.amr.enabled );
    REQUIRE( amr_cfg.amr.cuda_graph );
    REQUIRE( amr_cfg.amr.order == Order::Hilbert );
    REQUIRE( amr_cfg.amr.max_level == 2 );
    REQUIRE( amr_cfg.amr.block_cells[0] == 16 );
    REQUIRE( amr_cfg.amr.regrid_interval == 4 );
    REQUIRE( amr_cfg.amr.refine_threshold == Catch::Approx( 0.25 ) );
    REQUIRE( amr_cfg.amr.derefine_threshold == Catch::Approx( 0.04 ) );
}

TEST_CASE( "CompressibleFlow runs end-to-end from a YAML file and writes "
           "scheduled Silo output",
           "[run][io][yaml]" )
{
    int rank = 0;
    int size = 1;
    MPI_Comm_rank( MPI_COMM_WORLD, &rank );
    MPI_Comm_size( MPI_COMM_WORLD, &size );

    const std::string work_dir =
        "/tmp/heliosk_yaml_e2e_" + std::to_string( size ) + "ranks";
    const std::string yaml_path = work_dir + "/sod.yaml";
    const std::string plot_dir = work_dir + "/plots";

    if ( rank == 0 )
    {
        std::filesystem::remove_all( work_dir );
        std::filesystem::create_directories( work_dir );
        std::ofstream ofs( yaml_path );
        ofs << "case: sod\n"
            << "mesh:\n";
        if constexpr ( heliosk::Dim == 3 )
        {
            ofs << "  low: [0.0, 0.0, 0.0]\n"
                << "  high: [1.0, 1.0, 1.0]\n"
                << "  ncells: [16, 4, 4]\n"
                << "  periodic: [false, true, true]\n"
                << "boundary:\n"
                << "  lo: [symmetry, periodic, periodic]\n"
                << "  hi: [symmetry, periodic, periodic]\n";
        }
        else
        {
            ofs << "  low: [0.0, 0.0]\n"
                << "  high: [1.0, 1.0]\n"
                << "  ncells: [16, 4]\n"
                << "  periodic: [false, true]\n"
                << "boundary:\n"
                << "  lo: [symmetry, periodic]\n"
                << "  hi: [symmetry, periodic]\n";
        }
        ofs << "time:\n"
            << "  cfl: 0.3\n"
            << "  max_time: 0.05\n"
            << "  max_steps: 2\n"
            << "output:\n"
            << "  dir: " << plot_dir << "\n"
            << "  prefix: sod\n"
            << "  plot_interval: 1\n";
    }
    MPI_Barrier( MPI_COMM_WORLD );

    CompressibleFlow solver( MPI_COMM_WORLD, yaml_path );
    solver.run();

    REQUIRE( solver.stepCount() == 2 );
    REQUIRE( solver.time() > 0.0 );

    if ( rank == 0 )
    {
        REQUIRE( std::filesystem::exists( plot_dir + "/sod00000.silo" ) );
        REQUIRE( std::filesystem::exists( plot_dir + "/sod00001.silo" ) );
        REQUIRE( std::filesystem::exists( plot_dir + "/sod00002.silo" ) );
        REQUIRE( std::filesystem::exists( plot_dir + "/sod.visit" ) );
        std::filesystem::remove_all( work_dir );
    }
    MPI_Barrier( MPI_COMM_WORLD );
}

TEST_CASE( "YAML viscosity and moving no-slip wall configuration",
           "[io][input][viscosity]" )
{
    const std::string yaml = ( heliosk::Dim == 3 ) ? R"(
case: lid_driven_cavity
mesh:
  low: [0.0, 0.0, 0.0]
  high: [1.0, 1.0, 1.0]
  ncells: [16, 16, 1]
  periodic: [false, false, true]
boundary:
  x_lo: noslip_adiabatic
  x_hi: noslip_adiabatic
  y_lo: noslip_adiabatic
  y_hi: noslip_adiabatic
  y_hi_velocity: [1.0, 0.0, 0.0]
  z_lo: periodic
  z_hi: periodic
viscosity:
  enable: true
  shear: 0.001
  bulk: 0.0
  prandtl: 0.71
time:
  max_steps: 2
)"
                                                   : R"(
case: lid_driven_cavity
mesh:
  low: [0.0, 0.0]
  high: [1.0, 1.0]
  ncells: [16, 16]
  periodic: [false, false]
boundary:
  x_lo: noslip_adiabatic
  x_hi: noslip_adiabatic
  y_lo: noslip_adiabatic
  y_hi: noslip_adiabatic
  y_hi_velocity: [1.0, 0.0]
viscosity:
  enable: true
  shear: 0.001
  bulk: 0.0
  prandtl: 0.71
time:
  max_steps: 2
)";

#ifdef HELIOSK_MODEL_NAVIER_STOKES
    const auto cfg = parseInputString( yaml );
    REQUIRE( cfg.eos_params.enabled );
    REQUIRE( cfg.eos_params.shear_viscosity == Catch::Approx( 0.001 ) );
    REQUIRE( cfg.eos_params.bulk_viscosity == Catch::Approx( 0.0 ) );
    REQUIRE( cfg.eos_params.prandtl == Catch::Approx( 0.71 ) );

    const int lid_face = faceIndex( 1, 1 );
    REQUIRE( cfg.boundaries.types[lid_face] == Condition::NoSlipAdiabatic );
    REQUIRE( cfg.boundaries.wall_velocities[lid_face][0] ==
             Catch::Approx( 1.0 ) );
    REQUIRE( cfg.boundaries.wall_velocities[lid_face][1] ==
             Catch::Approx( 0.0 ) );
#else
    REQUIRE_THROWS_AS( parseInputString( yaml ), std::runtime_error );
#endif
}

TEST_CASE( "YAML parser validates no-slip wall metadata",
           "[io][input][viscosity]" )
{
    const std::string bad_velocity = ( heliosk::Dim == 3 ) ? R"(
case: sod
mesh:
  periodic: [false, true, true]
boundary:
  x_lo: zero_gradient
  x_lo_velocity: [1.0, 0.0, 0.0]
time:
  max_time: 0.1
)"
                                                           : R"(
case: sod
mesh:
  periodic: [false, true]
boundary:
  x_lo: zero_gradient
  x_lo_velocity: [1.0, 0.0]
time:
  max_time: 0.1
)";
    REQUIRE_THROWS_AS( parseInputString( bad_velocity ), std::runtime_error );

    const std::string missing_temperature = ( heliosk::Dim == 3 ) ? R"(
case: sod
mesh:
  periodic: [false, true, true]
boundary:
  x_lo: noslip_isothermal
time:
  max_time: 0.1
)"
                                                                  : R"(
case: sod
mesh:
  periodic: [false, true]
boundary:
  x_lo: noslip_isothermal
time:
  max_time: 0.1
)";
    REQUIRE_THROWS_AS( parseInputString( missing_temperature ),
                       std::runtime_error );
}

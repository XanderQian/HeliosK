//---------------------------------------------------------------------------//
/*! \file test_ghost_fluid.cpp
    \brief Sharp material states, interface jumps, geometry and MPI transport.
*/
#ifdef HELIOSK_MODEL_SHARP_INTERFACE
#include "amr/refinement_indicator.hpp"
#include "multiphase/ghost_fluid.hpp"
#include "solver/compressible_flow.hpp"
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>
#include <filesystem>
#include <yaml-cpp/yaml.h>

namespace heliosk
{
namespace test
{
namespace sharp
{
using M = model::SharpInterfaceModel;

io::SimulationInput input( int resolution = 32 )
{
    const auto example = std::filesystem::path( __FILE__ )
                             .parent_path()
                             .parent_path()
                             .parent_path() /
                         "examples/oscillating_drop_sharp_2d.yaml";
    auto result = io::loadInputFile( example.string() );
    result.num_cells.fill( resolution );
    result.amr.block_cells.fill( 8 );
    result.amr.enabled = false;
    result.amr.max_level = 0;
    result.output.plot_interval = 0;
    result.output.plot_time_interval = 0.0;
    result.two_phase.strain_rate = 0.0;
    result.max_time = 0.001;
    return result;
}

struct Measures
{
    Scalar liquid_mass = 0.0, area = 0.0, max_speed = 0.0, phi_error = 0.0;
    int invalid = 0;
};

Measures measure( const solver::CompressibleFlow& solver,
                  const io::SimulationInput& cfg,
                  MPI_Comm comm = MPI_COMM_WORLD )
{
    const auto& mesh = solver.mesh();
    const auto u = Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace{},
                                                        solver.state().view() );
    const auto dx = mesh.blockCellSizes<Kokkos::HostSpace>();
    const auto low = mesh.blockLowCorners<Kokkos::HostSpace>();
    const int ng = mesh.haloWidth();
    Measures local, global;
    for ( int b = 0; b < mesh.numLocalBlocks(); ++b )
        for ( int i = ng; i < ng + mesh.blockCells()[0]; ++i )
            for ( int j = ng; j < ng + mesh.blockCells()[1]; ++j )
            {
                Scalar q[M::ncons()], p[M::nprim()];
                for ( int c = 0; c < M::ncons(); ++c )
                    q[c] = u( b, i, j, c );
                M::consToPrim( q, p, solver.params() );
                const Scalar area = dx( b, 0 ) * dx( b, 1 );
                local.area += p[M::PrimitiveIndex::alpha] * area;
                local.liquid_mass += q[M::ConservedIndex::liquid] *
                                     p[M::PrimitiveIndex::alpha] * area;
                local.max_speed =
                    std::max( local.max_speed, std::hypot( p[1], p[2] ) );
                if ( !amr::isAdmissibleState<M>( q, solver.params() ) )
                    ++local.invalid;
                const Scalar x = low( b, 0 ) + ( i - ng + 0.5 ) * dx( b, 0 ) -
                                 cfg.two_phase.center[0] -
                                 solver.time() * cfg.two_phase.velocity[0];
                const Scalar y = low( b, 1 ) + ( j - ng + 0.5 ) * dx( b, 1 ) -
                                 cfg.two_phase.center[1] -
                                 solver.time() * cfg.two_phase.velocity[1];
                if ( std::abs( q[M::ConservedIndex::phi] ) < 0.1 )
                    local.phi_error +=
                        std::abs( q[M::ConservedIndex::phi] -
                                  cfg.two_phase.radius + std::hypot( x, y ) ) *
                        area;
            }
    MPI_Allreduce( &local.area, &global.area, 1, MPI_DOUBLE, MPI_SUM, comm );
    MPI_Allreduce( &local.liquid_mass, &global.liquid_mass, 1, MPI_DOUBLE,
                   MPI_SUM, comm );
    MPI_Allreduce( &local.max_speed, &global.max_speed, 1, MPI_DOUBLE, MPI_MAX,
                   comm );
    MPI_Allreduce( &local.phi_error, &global.phi_error, 1, MPI_DOUBLE, MPI_SUM,
                   comm );
    MPI_Allreduce( &local.invalid, &global.invalid, 1, MPI_INT, MPI_SUM, comm );
    return global;
}
} // namespace sharp
} // namespace test
} // namespace heliosk

using namespace heliosk;

TEST_CASE( "Two-material sharp Riemann solver preserves Laplace pressure and "
           "common velocity",
           "[sharp_interface][riemann]" )
{
    model::SharpInterfaceModel::Params params;
    params.liquid.gamma = 7.15;
    params.liquid.pressure_offset = 89500;
    Scalar liquid[4] = { 100.0, 0.0, 0.0, 10500.0 };
    Scalar gas[4] = { 5.0, 0.0, 0.0, 10000.0 };
    const auto rest = multiphase::sharp::solveInterface(
        liquid, gas, { 1.0, 0.0 }, 500.0, params );
    REQUIRE( rest.valid );
    CHECK( rest.normal_velocity == Catch::Approx( 0.0 ).margin( 1.0e-12 ) );
    CHECK( rest.liquid_pressure == Catch::Approx( 10500.0 ) );
    CHECK( rest.gas_pressure == Catch::Approx( 10000.0 ) );
    liquid[1] = gas[1] = 0.37;
    const auto moving = multiphase::sharp::solveInterface(
        liquid, gas, { 1.0, 0.0 }, 500.0, params );
    CHECK( moving.normal_velocity == Catch::Approx( 0.37 ) );
    liquid[1] = 1.0;
    gas[1] = -0.2;
    const auto collision = multiphase::sharp::solveInterface(
        liquid, gas, { 1.0, 0.0 }, 500.0, params );
    REQUIRE( collision.valid );
    CHECK( collision.gas_pressure > 10000.0 );
    Scalar derivative;
    const Scalar ul_star = liquid[1] - multiphase::sharp::waveCurve(
                                           collision.liquid_pressure, liquid,
                                           params.liquid, derivative );
    const Scalar ug_star =
        gas[1] + multiphase::sharp::waveCurve( collision.gas_pressure, gas,
                                               params.gas, derivative );
    CHECK( ul_star == Catch::Approx( ug_star ).margin( 1.0e-10 ) );
    CHECK( collision.liquid_pressure - collision.gas_pressure ==
           Catch::Approx( 500.0 ) );
}

TEST_CASE(
    "Sharp geometric volume fraction is a cut area rather than an EOS mixture",
    "[sharp_interface][geometry]" )
{
    using multiphase::sharp::liquidAreaFraction;
    CHECK( liquidAreaFraction( 0.0, 1.0, 0.0, 1.0, 1.0 ) ==
           Catch::Approx( 0.5 ) );
    CHECK( liquidAreaFraction( 0.25, 1.0, 0.0, 1.0, 1.0 ) ==
           Catch::Approx( 0.75 ) );
    CHECK( liquidAreaFraction( 0.0, 1.0, 1.0, 1.0, 1.0 ) ==
           Catch::Approx( 0.5 ) );
    CHECK( liquidAreaFraction( 0.5, 1.0, 1.0, 1.0, 1.0 ) ==
           Catch::Approx( 0.875 ) );
    CHECK( liquidAreaFraction( -0.5, 1.0, 1.0, 1.0, 1.0 ) ==
           Catch::Approx( 0.125 ) );
    CHECK( liquidAreaFraction( 2.0, 1.0, 1.0, 1.0, 1.0 ) == 1.0 );
    CHECK( liquidAreaFraction( -2.0, 1.0, 1.0, 1.0, 1.0 ) == 0.0 );
}

TEST_CASE(
    "Sharp output selects unmixed material states across fractional cells",
    "[sharp_interface][mpi][initialization]" )
{
    auto cfg = test::sharp::input( 32 );
    solver::CompressibleFlow solver( MPI_COMM_WORLD, cfg );
    const auto u = Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace{},
                                                        solver.state().view() );
    const auto& mesh = solver.mesh();
    const int ng = mesh.haloWidth();
    int local_cut = 0, global_cut = 0;
    for ( int b = 0; b < mesh.numLocalBlocks(); ++b )
        for ( int i = ng; i < ng + mesh.blockCells()[0]; ++i )
            for ( int j = ng; j < ng + mesh.blockCells()[1]; ++j )
            {
                Scalar q[ModelType::ncons()], p[ModelType::nprim()];
                for ( int c = 0; c < ModelType::ncons(); ++c )
                    q[c] = u( b, i, j, c );
                ModelType::consToPrim( q, p, solver.params() );
                const bool liquid = q[ModelType::ConservedIndex::phi] >= 0.0;
                CHECK( p[0] == Catch::Approx( liquid ? 100.0 : 5.0 ) );
                CHECK( p[3] == Catch::Approx( liquid ? 10500.0 : 10000.0 ) );
                if ( q[ModelType::ConservedIndex::alpha] > 0.0 &&
                     q[ModelType::ConservedIndex::alpha] < 1.0 )
                    ++local_cut;
            }
    MPI_Allreduce( &local_cut, &global_cut, 1, MPI_INT, MPI_SUM,
                   MPI_COMM_WORLD );
    CHECK( global_cut > 0 );
    const auto measure = test::sharp::measure( solver, cfg );
    CHECK( measure.area ==
           Catch::Approx( physics::pi * 0.4 * 0.4 / 4.0 ).epsilon( 0.005 ) );
}

TEST_CASE( "Sharp resting circle sustains a pressure jump with bounded "
           "parasitic motion",
           "[sharp_interface][mpi][capillary]" )
{
    auto cfg = test::sharp::input();
    solver::CompressibleFlow solver( MPI_COMM_WORLD, cfg );
    solver.run();
    const auto measure = test::sharp::measure( solver, cfg );
    CHECK( measure.invalid == 0 );
    CHECK( measure.max_speed < 0.1 );
    CHECK( solver.time() == Catch::Approx( cfg.max_time ) );
}

TEST_CASE( "Sharp moving interface keeps density discontinuous and transports "
           "its zero set",
           "[sharp_interface][mpi][transport]" )
{
    auto cfg = test::sharp::input( 32 );
    cfg.low_corner.fill( -0.5 );
    cfg.high_corner.fill( 0.5 );
    cfg.periodic.fill( true );
    cfg.two_phase.center.fill( 0.0 );
    cfg.two_phase.radius = 0.2;
    cfg.two_phase.velocity = { 0.3, -0.1 };
    cfg.eos_params.surface_tension = 0.0;
    cfg.max_time = 0.03;
    for ( int d = 0; d < 2; ++d )
        for ( int side = 0; side < 2; ++side )
            cfg.boundaries.setFace( d, side, boundary::Condition::Periodic );
    solver::CompressibleFlow solver( MPI_COMM_WORLD, cfg );
    const auto before = test::sharp::measure( solver, cfg );
    solver.run();
    const auto after = test::sharp::measure( solver, cfg );
    CHECK( after.invalid == 0 );
    CHECK( after.phi_error < 2.0e-3 );
    CHECK( std::abs( after.area / before.area - 1.0 ) < 0.02 );
}

TEST_CASE( "Sharp distance reinitialization anchors zero crossings",
           "[sharp_interface][mpi][reinitialization]" )
{
    auto cfg = test::sharp::input( 32 );
    cfg.eos_params.surface_tension = 0.0;
    solver::CompressibleFlow solver( MPI_COMM_WORLD, cfg );
    auto u = solver.state().view();
    const auto owned = solver.mesh().localGrid()->indexSpace(
        Cabana::Grid::Own(), Cabana::Grid::Cell(), Cabana::Grid::Local() );
    Kokkos::parallel_for(
        "distort_distance",
        Cabana::Grid::createExecutionPolicy( owned,
                                             ConservedField::ExecutionSpace() ),
        KOKKOS_LAMBDA( int b, int i, int j ) {
            u( b, i, j, ModelType::ConservedIndex::phi ) *= 1.7;
        } );
    solver.prepareGhosts( solver.state() );
    const auto before =
        Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace{}, u );
    ConservedField stage( "reinitialization_stage", solver.mesh().localGrid() );
    cfg.eos_params.reinitialization_steps = 10;
    multiphase::sharp::reinitialize( solver.state(), stage, solver.mesh(),
                                     cfg.eos_params, [&]( auto& state )
                                     { solver.prepareGhosts( state ); } );
    const auto after =
        Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace{}, u );
    const int ng = solver.mesh().haloWidth();
    for ( int b = 0; b < solver.mesh().numLocalBlocks(); ++b )
        for ( int i = ng; i < ng + solver.mesh().blockCells()[0]; ++i )
            for ( int j = ng; j < ng + solver.mesh().blockCells()[1]; ++j )
            {
                const Scalar phi =
                    before( b, i, j, ModelType::ConservedIndex::phi );
                bool crossing = false;
                for ( int d = 0; d < 2; ++d )
                    for ( int sign : { -1, 1 } )
                        crossing =
                            crossing ||
                            ( phi >= 0.0 ) !=
                                ( before( b, i + ( d == 0 ? sign : 0 ),
                                          j + ( d == 1 ? sign : 0 ),
                                          ModelType::ConservedIndex::phi ) >=
                                  0.0 );
                if ( crossing )
                    CHECK( after( b, i, j, ModelType::ConservedIndex::phi ) ==
                           phi );
            }
}

TEST_CASE(
    "Sharp input rejects diffuse-interface and unsupported physics options",
    "[sharp_interface][input]" )
{
    const auto path = std::filesystem::path( __FILE__ )
                          .parent_path()
                          .parent_path()
                          .parent_path() /
                      "examples/oscillating_drop_sharp_2d.yaml";
    auto node = YAML::LoadFile( path.string() );
    const auto parse = [&]()
    { return io::parseInputString( YAML::Dump( node ) ); };
    node["amr"]["enable"] = false;
    CHECK( parse().amr.effectiveMaxLevel() == 0 );
    node["amr"]["enable"] = true;
    CHECK( parse().amr.effectiveMaxLevel() == 1 );

    node["multiphase"]["interface_width"] = 0.01;
    CHECK_THROWS( parse() );
    node["multiphase"].remove( "interface_width" );

    // Supply a valid light source so rejection tests the sharp solver's
    // coupling restriction rather than an incomplete laser definition.
    node["units"]["system"] = "SI";
    node["plasma"]["model"] = "ideal_1t";
    node["laser"] = YAML::Load( R"(
enabled: true
pulses: [{type: flat_top, peak_power: 1, end: 1}]
beams:
  - lens_position: [-1, 0]
    target_position: [0, 0]
    lens_semi_axes: [0.1]
    target_semi_axes: [0.1]
)" );
    CHECK_THROWS_WITH( parse(),
                       Catch::Matchers::ContainsSubstring( "without laser" ) );
}

TEST_CASE(
    "Signed-distance circle curvature converges with outward-positive sign",
    "[sharp_interface][geometry][convergence]" )
{
    Scalar errors[2]{};
    int level = 0;
    for ( int n : { 32, 64 } )
    {
        const Scalar h = 1.0 / n, radius = 0.25;
        Kokkos::View<Scalar****, Kokkos::HostSpace> u(
            "circle_distance", 1, n + 4, n + 4, ModelType::ncons() );
        for ( int i = 0; i < n + 4; ++i )
            for ( int j = 0; j < n + 4; ++j )
                u( 0, i, j, ModelType::ConservedIndex::phi ) =
                    radius -
                    std::hypot( ( i - 1.5 ) * h - 0.5, ( j - 1.5 ) * h - 0.5 );
        Scalar sum = 0.0;
        int count = 0;
        for ( int i = 2; i < n + 2; ++i )
            for ( int j = 2; j < n + 2; ++j )
                if ( std::abs( u( 0, i, j, ModelType::ConservedIndex::phi ) ) <
                     h )
                {
                    const Scalar kappa =
                        multiphase::sharp::curvature( u, 0, i, j, h, h );
                    CHECK( kappa > 0.0 );
                    sum += std::abs( radius * kappa - 1.0 );
                    ++count;
                }
        REQUIRE( count > 0 );
        errors[level++] = sum / count;
    }
    CHECK( errors[1] < errors[0] );
    CHECK( errors[1] < 0.01 );
}

TEST_CASE( "Stationary sharp contact retains pure densities during evolution",
           "[sharp_interface][mpi][equilibrium]" )
{
    auto cfg = test::sharp::input( 32 );
    cfg.eos_params.surface_tension = 0.0;
    cfg.max_time = 0.002;
    solver::CompressibleFlow solver( MPI_COMM_WORLD, cfg );
    const auto before = test::sharp::measure( solver, cfg );
    solver.run();
    const auto after = test::sharp::measure( solver, cfg );
    CHECK( after.invalid == 0 );
    CHECK( after.max_speed < 1.0e-10 );
    CHECK( after.area == Catch::Approx( before.area ).epsilon( 1.0e-12 ) );
    CHECK( after.liquid_mass ==
           Catch::Approx( before.liquid_mass ).epsilon( 1.0e-12 ) );
}

TEST_CASE( "Sharp ghost extensions give matching serial and distributed "
           "interface evolution",
           "[sharp_interface][mpi][decomposition]" )
{
    auto cfg = test::sharp::input( 32 );
    cfg.two_phase.center.fill( 0.5 );
    cfg.two_phase.radius = 0.25;
    cfg.two_phase.strain_rate = 2.5;
    cfg.max_time = 0.006;
    for ( int d = 0; d < 2; ++d )
        for ( int side = 0; side < 2; ++side )
            cfg.boundaries.setFace( d, side,
                                    boundary::Condition::ZeroGradient );
    solver::CompressibleFlow distributed( MPI_COMM_WORLD, cfg );
    distributed.run();
    const auto parallel = test::sharp::measure( distributed, cfg );
    solver::CompressibleFlow serial( MPI_COMM_SELF, cfg );
    serial.run();
    const auto reference = test::sharp::measure( serial, cfg, MPI_COMM_SELF );
    CHECK( parallel.area ==
           Catch::Approx( reference.area ).epsilon( 1.0e-10 ) );
    CHECK( parallel.liquid_mass ==
           Catch::Approx( reference.liquid_mass ).epsilon( 1.0e-10 ) );
    CHECK( parallel.max_speed ==
           Catch::Approx( reference.max_speed ).epsilon( 1.0e-10 ) );
    CHECK( parallel.phi_error ==
           Catch::Approx( reference.phi_error ).margin( 1.0e-11 ) );
}

TEST_CASE(
    "Sharp AMR protects interface donors during refinement and coarsening",
    "[sharp_interface][amr][mpi]" )
{
    auto cfg = test::sharp::input( 64 );
    cfg.amr.enabled = true;
    cfg.amr.max_level = 1;
    cfg.amr.safety_zone = 0;
    cfg.amr.regrid_interval = 2;
    cfg.eos_params.surface_tension = 0.0;
    // Isolate AMR transfer from the geometric changes of reinitialization.
    cfg.eos_params.reinitialization_interval = 0;
    cfg.max_time = 0.001;
    solver::CompressibleFlow solver( MPI_COMM_WORLD, cfg );
    const auto before = test::sharp::measure( solver, cfg );
    std::vector<Cabana::Grid::RefineFlag> flags(
        solver.mesh().numLocalBlocks(), Cabana::Grid::RefineFlag::Derefine );
    solver.regridWithFlags( flags );
    int local_levels[2] = { 0, 0 }, levels[2]{};
    const auto u = Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace{},
                                                        solver.state().view() );
    const auto dx = solver.mesh().blockCellSizes<Kokkos::HostSpace>();
    const int ng = solver.mesh().haloWidth();
    int bad = 0, global_bad = 0;
    for ( int b = 0; b < solver.mesh().numLocalBlocks(); ++b )
    {
        const int level = solver.mesh().globalGrid()->localLeaf( b ).level;
        ++local_levels[level];
        for ( int i = ng; i < ng + solver.mesh().blockCells()[0]; ++i )
            for ( int j = ng; j < ng + solver.mesh().blockCells()[1]; ++j )
                if ( std::abs( u( b, i, j, ModelType::ConservedIndex::phi ) ) <=
                         4.0 * dx( b, 0 ) &&
                     level != 1 )
                    ++bad;
    }
    MPI_Allreduce( local_levels, levels, 2, MPI_INT, MPI_SUM, MPI_COMM_WORLD );
    MPI_Allreduce( &bad, &global_bad, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD );
    CHECK( levels[0] > 0 );
    CHECK( levels[1] > 0 );
    CHECK( global_bad == 0 );
    const auto regridded = test::sharp::measure( solver, cfg );
    CHECK( regridded.area == Catch::Approx( before.area ).epsilon( 1.0e-12 ) );
    CHECK( regridded.liquid_mass ==
           Catch::Approx( before.liquid_mass ).epsilon( 1.0e-12 ) );
    solver.run();
    const auto after = test::sharp::measure( solver, cfg );
    CHECK( after.invalid == 0 );
    CHECK( after.max_speed < 1.0e-10 );
    CHECK( after.liquid_mass ==
           Catch::Approx( before.liquid_mass ).epsilon( 1.0e-12 ) );
}

TEST_CASE( "Sharp adaptive oscillation agrees across MPI decompositions",
           "[sharp_interface][amr][mpi][decomposition]" )
{
    auto cfg = test::sharp::input( 64 );
    cfg.amr.enabled = true;
    cfg.amr.max_level = 1;
    cfg.amr.safety_zone = 0;
    cfg.amr.regrid_interval = 3;
    cfg.two_phase.strain_rate = 2.5;
    cfg.max_time = 0.001;
    solver::CompressibleFlow distributed( MPI_COMM_WORLD, cfg );
    distributed.run();
    const auto parallel = test::sharp::measure( distributed, cfg );
    solver::CompressibleFlow serial( MPI_COMM_SELF, cfg );
    serial.run();
    const auto reference = test::sharp::measure( serial, cfg, MPI_COMM_SELF );
    CHECK( parallel.invalid == 0 );
    CHECK( parallel.area ==
           Catch::Approx( reference.area ).epsilon( 1.0e-10 ) );
    CHECK( parallel.liquid_mass ==
           Catch::Approx( reference.liquid_mass ).epsilon( 1.0e-10 ) );
    CHECK( parallel.max_speed ==
           Catch::Approx( reference.max_speed ).epsilon( 1.0e-10 ) );
    CHECK( parallel.phi_error ==
           Catch::Approx( reference.phi_error ).margin( 1.0e-11 ) );
}

TEST_CASE( "Sharp pure-phase AMR synchronizes fluxes conservatively",
           "[sharp_interface][amr][mpi][conservation]" )
{
    auto cfg = test::sharp::input( 32 );
    cfg.amr.enabled = true;
    cfg.amr.max_level = 1;
    cfg.amr.safety_zone = 0;
    cfg.amr.regrid_interval = 0;
    cfg.two_phase.radius = 10.0;
    cfg.eos_params.surface_tension = 0.0;
    cfg.periodic.fill( true );
    cfg.boundaries.types.fill( boundary::Condition::Periodic );
    cfg.max_time = 0.001;
    solver::CompressibleFlow solver( MPI_COMM_WORLD, cfg );
    const auto low = solver.mesh().blockLowCorners<Kokkos::HostSpace>();
    std::vector<Cabana::Grid::RefineFlag> flags(
        solver.mesh().numLocalBlocks(), Cabana::Grid::RefineFlag::Keep );
    for ( int b = 0; b < solver.mesh().numLocalBlocks(); ++b )
        if ( low( b, 0 ) < 0.5 )
            flags[b] = Cabana::Grid::RefineFlag::Refine;
    REQUIRE( solver.regridWithFlags( flags ) );
    auto host = Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace{},
                                                     solver.state().view() );
    const auto corners = solver.mesh().blockLowCorners<Kokkos::HostSpace>();
    const auto dx = solver.mesh().blockCellSizes<Kokkos::HostSpace>();
    const int ng = solver.mesh().haloWidth();
    for ( int b = 0; b < solver.mesh().numLocalBlocks(); ++b )
        for ( int i = ng; i < ng + solver.mesh().blockCells()[0]; ++i )
            for ( int j = ng; j < ng + solver.mesh().blockCells()[1]; ++j )
            {
                const Scalar x =
                    corners( b, 0 ) + ( i - ng + 0.5 ) * dx( b, 0 );
                Scalar liquid[4] = {
                    100.0, 0.1, 0.0,
                    10000.0 + 100.0 * std::sin( 6.283185307179586 * x ) };
                Scalar q[4];
                model::SharpPhaseModel::primToCons( liquid, q,
                                                    solver.params().liquid );
                for ( int c = 0; c < 4; ++c )
                    host( b, i, j, c ) = q[c];
                host( b, i, j, ModelType::ConservedIndex::phi ) = 10.0;
                host( b, i, j, ModelType::ConservedIndex::alpha ) = 1.0;
            }
    Kokkos::deep_copy( solver.state().view(), host );
    solver.prepareGhosts( solver.state() );
    const auto totals = [&]()
    {
        const auto u = Kokkos::create_mirror_view_and_copy(
            Kokkos::HostSpace{}, solver.state().view() );
        std::array<Scalar, 4> local{}, global{};
        for ( int b = 0; b < solver.mesh().numLocalBlocks(); ++b )
            for ( int i = ng; i < ng + solver.mesh().blockCells()[0]; ++i )
                for ( int j = ng; j < ng + solver.mesh().blockCells()[1]; ++j )
                    for ( int c = 0; c < 4; ++c )
                        local[c] += u( b, i, j, c ) * dx( b, 0 ) * dx( b, 1 );
        MPI_Allreduce( local.data(), global.data(), 4, MPI_DOUBLE, MPI_SUM,
                       MPI_COMM_WORLD );
        return global;
    };
    const auto before = totals();
    solver.run();
    const auto after = totals();
    for ( int c = 0; c < 4; ++c )
        CHECK(
            after[c] ==
            Catch::Approx( before[c] ).epsilon( 1.0e-11 ).margin( 1.0e-10 ) );
}

#endif // end HELIOSK_MODEL_SHARP_INTERFACE

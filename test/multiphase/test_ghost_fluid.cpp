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
#include <cmath>
#include <filesystem>
#include <yaml-cpp/yaml.h>

namespace heliosk
{
namespace test
{
namespace sharp
{
using M = model::SharpInterfaceModel;

io::SimulationInput input( int resolution = 32, int max_level = 0 )
{
    const auto example = std::filesystem::path( __FILE__ )
                             .parent_path()
                             .parent_path()
                             .parent_path() /
                         "examples/oscillating_drop_sharp_2d.yaml";
    auto result = io::loadInputFile( example.string() );
    result.amr.enabled = max_level > 0;
    result.amr.max_level = max_level;
    if ( result.amr.enabled )
    {
        // Refinement needs two halo widths per block. Keep x = 0.5 on
        // a block boundary for the half-domain flux conservation test.
        constexpr int block = std::max( 8, 2 * sharp_halo_width );
        constexpr int pair = 2 * block;
        result.amr.block_cells.fill( block );
        result.num_cells.fill( ( resolution + pair - 1 ) / pair * pair );
    }
    else
    {
        result.amr.block_cells.fill( sharp_halo_width > 8 ? 16 : 8 );
        result.num_cells.fill( resolution );
    }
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

TEST_CASE( "Sharp cells and AMR prolongation check each material on both sides",
           "[sharp_interface][positivity][amr]" )
{
    using C = ModelType::ConservedIndex;
    ModelType::Params params;
    params.liquid = { 4.4, 6.0e8 };
    const amr::AdmissibleProlongation<ModelType> admissible{ params };
    // Liquid tension observed during the Mach 2 shock-drop interaction.
    const Scalar liquid[4] = { 999.96153, 0, 0, -235.41374111175537 };
    const Scalar gas[4] = { 1.225, 0, 0, 101325 };
    for ( const Scalar phi : { -1.0, 1.0 } )
    {
        CAPTURE( phi );
        Scalar q[ModelType::ncons()]{};
        q[C::phi] = phi;
        q[C::alpha] = phi > 0 ? 1 : 0;
        model::SharpPhaseModel::primToCons( liquid, q + C::liquid,
                                            params.liquid );
        model::SharpPhaseModel::primToCons( gas, q + C::gas, params.gas );
        CHECK( admissible( q ) );
        const Scalar gas_energy = q[C::gas + C::E];
        q[C::gas + C::E] = 0;
        CHECK_FALSE( admissible( q ) );
        q[C::gas + C::E] = gas_energy;
        for ( const Scalar energy : { 6.0e8, 6.0e8 - 1.0 } )
        {
            q[C::liquid + C::E] = energy;
            CHECK_FALSE( admissible( q ) );
            CHECK( hydro::stateError<ModelType>( q, params ) ==
                   hydro::StateError::Pressure );
        }
    }
}

TEST_CASE( "Sharp Riemann pressures can be negative on either side of a jump",
           "[sharp_interface][riemann][positivity]" )
{
    ModelType::Params params;
    params.liquid = { 2, 8 };
    Scalar liquid[4] = { 1, 0, 0, -2 };
    Scalar gas[4] = { 1, 0, 0, 1 };
    const auto rest =
        multiphase::sharp::solveInterface( liquid, gas, { 1, 0 }, -3, params );
    REQUIRE( rest.valid );
    CHECK( rest.liquid_pressure == Catch::Approx( -2.0 ) );
    CHECK( rest.gas_pressure == Catch::Approx( 1.0 ) );
    CHECK( rest.normal_velocity == Catch::Approx( 0.0 ).margin( 1.0e-12 ) );
    gas[3] = 0;
    CHECK_FALSE(
        multiphase::sharp::solveInterface( liquid, gas, { 1, 0 }, -3, params )
            .valid );

    // Compression raises the star pressure above both negative initial values.
    params.liquid = params.gas = { 1.4, 100 };
    liquid[3] = gas[3] = -90;
    liquid[1] = 1;
    gas[1] = -1;
    const auto shock =
        multiphase::sharp::solveInterface( liquid, gas, { 1, 0 }, 0, params );
    REQUIRE( shock.valid );
    CHECK( shock.gas_pressure > -90 );
    CHECK( shock.gas_pressure < 0 );
    CHECK( shock.liquid_pressure == shock.gas_pressure );
    Scalar derivative;
    CHECK( multiphase::sharp::waveCurve( shock.liquid_pressure, liquid,
                                         params.liquid, derivative ) ==
           Catch::Approx( 1.0 ).margin( 1.0e-10 ) );
    gas[3] = -100;
    CHECK_FALSE(
        multiphase::sharp::solveInterface( liquid, gas, { 1, 0 }, 0, params )
            .valid );
}

TEST_CASE(
    "Sharp equilibrium accepts the first pressure above zero sound speed",
    "[sharp_interface][riemann][positivity]" )
{
    ModelType::Params params;
    params.liquid = params.gas = { 2, 6.0e8 };
    const Scalar pressure = std::nextafter( -6.0e8, 0.0 );
    const Scalar phase[4] = { 1, 0, 0, pressure };
    const auto rest =
        multiphase::sharp::solveInterface( phase, phase, { 1, 0 }, 0, params );
    REQUIRE( rest.valid );
    CHECK( rest.liquid_pressure == pressure );
    CHECK( rest.gas_pressure == pressure );
    CHECK( rest.normal_velocity == 0 );
}

TEST_CASE( "Sharp ghost extension reports a bad inactive phase on every rank",
           "[sharp_interface][positivity][mpi]" )
{
    using C = ModelType::ConservedIndex;
    solver::CompressibleFlow solver( MPI_COMM_WORLD, test::sharp::input() );
    const auto& mesh = solver.mesh();
    if ( mesh.globalGrid()->commRank() == 0 )
    {
        const int ng = mesh.haloWidth();
        const auto u = solver.state().view();
        auto host =
            Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace{}, u );
        // Deep in the liquid, the inactive gas is outside the extension band.
        host( 0, ng + 2, ng + 1, C::phi ) = 1.0;
        host( 0, ng + 2, ng + 1, C::gas ) = -1.0;
        Kokkos::deep_copy( u, host );
    }
    CHECK_THROWS_WITH(
        solver.prepareGhosts( solver.state() ),
        Catch::Matchers::ContainsSubstring( "inadmissible material state" ) &&
            Catch::Matchers::ContainsSubstring(
                "rank=0 block=0 cell=(2,1,0)" ) );
}

TEST_CASE(
    "Sharp MUSCL-MC and HLLC match separate phase flux and limiter passes",
    "[sharp_interface][flux][positivity]" )
{
    using Phase = model::SharpPhaseModel;
    using Wave = riemann::RoeAverage<Phase, hydro::Adiabatic<Phase>>;
    using C = ModelType::ConservedIndex;
    namespace sharp = multiphase::sharp;
    constexpr int ng = sharp_halo_width, n = std::max( 8, ng );
    FlowMesh mesh( MPI_COMM_SELF, { 0, 0 }, { 1, 2 }, { n, n },
                   { false, false }, ng, 0, { n, n } );
    ConservedField state( "two_material_contact", mesh.localGrid() );
    solver::CompressibleFlow::FaceFluxes split( mesh.localGrid() ),
        fused( mesh.localGrid() );
    ModelType::Params params;
    params.liquid.gamma = 2.4;
    params.liquid.pressure_offset = 2.0;

    // The diagonal crosses cell centers and reverses the order of the two
    // materials between x and y faces. Zero signed distance selects liquid.
    auto u = Kokkos::create_mirror_view( state.view() );
    for ( int i = 0; i < n + 2 * ng; ++i )
        for ( int j = 0; j < n + 2 * ng; ++j )
        {
            const int s = i - j;
            u( 0, i, j, C::phi ) = Scalar( s ) / n;
            u( 0, i, j, C::alpha ) = s == 0 ? 0.5 : Scalar( s > 0 );
            for ( int phase : { 0, 1 } )
            {
                const Scalar p[4] = { 3.0 - 2 * phase + 0.01 * i,
                                      0.2 + 0.01 * i, -0.3 + 0.01 * j,
                                      ( s < 0 ? 1.0 : 8.0 ) + 0.02 * s };
                Scalar q[4];
                Phase::primToCons( p, q, phase ? params.gas : params.liquid );
                for ( int c = 0; c < 4; ++c )
                    u( 0, i, j, 4 * phase + c ) = q[c];
            }
        }
    Kokkos::deep_copy( state.view(), u );

    // Compare the MC flux with independent three-point traces even when
    // the flow solver is built with a different reconstruction.
    const auto reference = [&]( int dir, auto flux )
    {
        const int di = dir == 0, dj = dir == 1;
        auto f = Kokkos::create_mirror_view( flux );
        Kokkos::deep_copy( f, 0.0 );
        for ( int i = ng; i < ng + n + di; ++i )
            for ( int j = ng; j < ng + n + dj; ++j )
                for ( int phase : { 0, 1 } )
                {
                    if ( ( u( 0, i - di, j - dj, C::phi ) < 0 ) != phase &&
                         ( u( 0, i, j, C::phi ) < 0 ) != phase )
                        continue;
                    const auto& material = phase ? params.gas : params.liquid;
                    Scalar trace[2][4], numerical[4];
                    for ( int side : { 0, 1 } )
                    {
                        Scalar p[3][4];
                        for ( int k = 0; k < 3; ++k )
                            sharp::phasePrimitive( u, 0,
                                                   i + ( k + side - 2 ) * di,
                                                   j + ( k + side - 2 ) * dj,
                                                   phase, p[k], params );
                        for ( int c = 0; c < 4; ++c )
                        {
                            const Scalar dl = p[1][c] - p[0][c];
                            const Scalar dr = p[2][c] - p[1][c];
                            trace[side][c] =
                                p[1][c] + ( 0.5 - side ) *
                                              math::minmod( 0.5 * ( dl + dr ),
                                                            2 * dl, 2 * dr );
                        }
                        hydro::limitFaceState<Phase>( p[1], trace[side],
                                                      material );
                    }
                    riemann::HLLC<Phase, Wave>::solve(
                        material, trace[0], trace[1], dir, numerical );
                    for ( int c = 0; c < 4; ++c )
                        f( 0, i, j, phase * 4 + c ) = numerical[c];
                }
        Kokkos::deep_copy( flux, f );
    };
    reference( 0, split.flux<0>().view() );
    reference( 1, split.flux<1>().view() );

    // First compare the unmodified HLLC fluxes, then force limiting without
    // taking a physical step. Poison all components to catch missing zeros.
    for ( Scalar dt : { 0.0, 0.25 } )
    {
        CAPTURE( dt );
        finite_volume::limitFaceFluxes<ModelType>( state, split, mesh, params,
                                                   dt );
        Kokkos::deep_copy( fused.flux<0>().view(), -999.0 );
        Kokkos::deep_copy( fused.flux<1>().view(), -999.0 );
        sharp::computeFlux<0, hydro::MusclMC>( state, fused, mesh, params, dt );
        sharp::computeFlux<1, hydro::MusclMC>( state, fused, mesh, params, dt );
        const auto compare = []( const auto& actual, const auto& expected )
        {
            const auto a = Kokkos::create_mirror_view_and_copy(
                Kokkos::HostSpace{}, actual.view() );
            const auto e = Kokkos::create_mirror_view_and_copy(
                Kokkos::HostSpace{}, expected.view() );
            const auto own =
                actual.indexSpace( Cabana::Grid::Own(), Cabana::Grid::Local() );
            for ( int i = own.min( 1 ); i < own.max( 1 ); ++i )
                for ( int j = own.min( 2 ); j < own.max( 2 ); ++j )
                    for ( int c = 0; c < ModelType::ncons(); ++c )
                        if ( e( 0, i, j, c ) == 0 )
                            CHECK( a( 0, i, j, c ) == 0 );
                        else
                            CHECK( a( 0, i, j, c ) ==
                                   Catch::Approx( e( 0, i, j, c ) )
                                       .epsilon( 1.e-10 )
                                       .margin( 1.e-12 ) );
        };
        compare( fused.flux<0>(), split.flux<0>() );
        compare( fused.flux<1>(), split.flux<1>() );
        const auto a = Kokkos::create_mirror_view_and_copy(
            Kokkos::HostSpace{}, fused.limitCounts() );
        const auto e = Kokkos::create_mirror_view_and_copy(
            Kokkos::HostSpace{}, split.limitCounts() );
        for ( int c = 0; c < 3; ++c )
            CHECK( a( c ) == e( c ) );
        CHECK( ( a( 1 ) > 0 ) == ( dt > 0 ) );
        CHECK( ( a( 2 ) > 0 ) == ( dt > 0 ) );
    }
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
    // Across a rectangular cell the cut changes from a trapezoid to a
    // triangle when the line passes through the first corner.
    CHECK( liquidAreaFraction( 0.5, -2.0, 1.0, 2.0, 1.0 ) ==
           Catch::Approx( 0.625 ) );
    CHECK( liquidAreaFraction( 1.5, -2.0, 1.0, 2.0, 1.0 ) ==
           Catch::Approx( 0.875 ) );
    CHECK( liquidAreaFraction( -2.0, 1.0, -2.0, 1.0, 2.0 ) ==
           Catch::Approx( 0.03125 ) );
    CHECK( liquidAreaFraction( 0.0, 0.0, 0.0, 2.0, 1.0 ) == 1.0 );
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
    CHECK( ng == sharp_halo_width );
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
    const auto before = Kokkos::create_mirror( u );
    Kokkos::deep_copy( before, u );
    ConservedField stage( "reinitialization_stage", solver.mesh().localGrid() );
    for ( int steps : { 0, 10 } )
    {
        int exchanges = 0;
        cfg.eos_params.reinitialization_steps = steps;
        multiphase::sharp::reinitialize( solver.state(), stage, solver.mesh(),
                                         cfg.eos_params,
                                         [&]( auto& state )
                                         {
                                             ++exchanges;
                                             solver.prepareGhosts( state );
                                         } );
        CHECK( exchanges == steps + 1 );
    }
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
    if constexpr ( 2 * sharp_halo_width > 16 )
        node["amr"]["block_cells"] = std::array<int, 2>{ 32, 32 };
    CHECK( parse().amr.effectiveMaxLevel() == 1 );

    node["multiphase"]["droplet"]["pressure"] = -1.0;
    CHECK_THROWS_WITH(
        parse(), Catch::Matchers::ContainsSubstring( "positive p + p_inf" ) );
    node["multiphase"]["gas"]["pressure_offset"] = 2.0;
    node["multiphase"]["liquid"]["pressure_offset"] = 0.0;
    CHECK( parse().two_phase.pressure ==
           -1.0 ); // Positive liquid Laplace jump.
    node["multiphase"]["surface_tension"] = 0.0;
    CHECK_THROWS_WITH(
        parse(), Catch::Matchers::ContainsSubstring( "positive p + p_inf" ) );
    node = YAML::LoadFile( path.string() );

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

TEST_CASE( "Sharp AMR preserves a stationary contact under tension",
           "[sharp_interface][mpi][amr][positivity]" )
{
    auto cfg = test::sharp::input( 64, 1 );
    cfg.two_phase.pressure = -1;
    cfg.eos_params.liquid = { 2, 8 };
    cfg.eos_params.gas = { 2, 2 };
    cfg.eos_params.surface_tension = 0;
    cfg.amr.regrid_interval = 2;
    solver::CompressibleFlow flow( MPI_COMM_WORLD, cfg );
    const Scalar stop = 2.5 * flow.computeDt( 0.2 );
    flow.evolve( stop, 0.2, {}, 4 );
    const auto after = test::sharp::measure( flow, cfg );
    CHECK( flow.time() == Catch::Approx( stop ) );
    CHECK( after.invalid == 0 );
    CHECK( after.max_speed < 1.0e-10 );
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
    auto cfg = test::sharp::input( 64, 1 );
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
                         ng * dx( b, 0 ) &&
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
    auto cfg = test::sharp::input( 64, 1 );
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
    auto cfg = test::sharp::input( 32, 1 );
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

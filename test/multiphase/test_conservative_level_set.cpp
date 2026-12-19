/*! \file test_conservative_level_set.cpp
    \brief Coupled two-material Level Set transport, MPI, AMR and laser tests.
*/
#ifdef HELIOSK_MODEL_TWO_PHASE

#include "finite_volume/flux_divergence.hpp"
#include "initial_conditions/two_phase_droplet.hpp"
#include "laser/optics.hpp"
#include "laser/plasma_state.hpp"
#include "solver/compressible_flow.hpp"
#include <array>
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <silo.h>
#include <sstream>
#include <type_traits>
#include <unistd.h>

namespace heliosk
{
namespace test
{

#if HELIOSK_DIM == 2
YAML::Node tinLaserCase()
{
    const auto example = std::filesystem::path( __FILE__ )
                             .parent_path()
                             .parent_path()
                             .parent_path() /
                         "examples/two_phase_laser_2d.yaml";
    auto root = YAML::LoadFile( example.string() );
    // A refinable block must accommodate twice the stencil radius.
    if constexpr ( two_phase_halo_width > 4 )
        root["amr"]["block_cells"] = std::array<int, 2>{ 16, 16 };
    return root;
}

struct MetalSlab
{
    using ModelType = model::TwoPhaseModel;
    KOKKOS_INLINE_FUNCTION void
    operator()( const Kokkos::Array<Scalar, Dim>& x,
                const Kokkos::Array<Scalar, Dim>&, Scalar* u,
                const ModelType::Params& params ) const noexcept
    {
        using M = ModelType;
        const Scalar alpha = multiphase::liquidIndicator( 0.5 - x[0], 0.025 );
        Scalar p[M::nprim()]{};
        p[M::PrimitiveIndex::rho] = 1000.0 * alpha + 1.0 - alpha;
        p[M::PrimitiveIndex::liquid_mass_fraction] =
            1000.0 * alpha / p[M::PrimitiveIndex::rho];
        p[M::PrimitiveIndex::alpha] = alpha;
        p[M::PrimitiveIndex::p] = 2.0;
        M::primToCons( p, u, params );
    }
};
#endif // end HELIOSK_DIM == 2

io::SimulationInput twoPhaseInput( int resolution = 16 )
{
    io::SimulationInput input;
    input.case_name = "two_phase_droplet";
    input.num_cells.fill( resolution );
    input.periodic.fill( true );
    input.amr.block_cells.fill( 8 );
    input.eos_params.liquid.gamma = 4.4;
    input.eos_params.liquid.pressure_offset = 6.0;
    input.eos_params.interface_width = 0.025;
    input.eos_params.compression_speed = 0.1;
    input.two_phase.center.fill( 0.4 );
    input.two_phase.radius = 0.2;
    input.two_phase.liquid_density = 1000.0;
    input.two_phase.gas_density = 1.0;
    input.two_phase.pressure = 2.0;
    input.max_time = 0.03;
    input.max_steps = 1000;
    input.cfl = 0.2;
    input.output.plot_interval = 0;
    return input;
}

//! Equal intrinsic densities give Y=alpha and an exactly linear contact.
struct LinearContact
{
    using ModelType = model::TwoPhaseModel;
    Scalar pressure = 2;
    KOKKOS_INLINE_FUNCTION void
    operator()( const Kokkos::Array<Scalar, Dim>&,
                const Kokkos::Array<Scalar, Dim>& xi, Scalar* u,
                const ModelType::Params& params ) const noexcept
    {
        using M = ModelType;
        Scalar p[M::nprim()]{};
        Scalar alpha = 0.25;
        for ( std::size_t d = 0; d < Dim; ++d )
        {
            alpha += 0.1 * xi[d];
            p[M::PrimitiveIndex::u + d] = 0.5;
        }
        p[M::PrimitiveIndex::rho] = 1;
        p[M::PrimitiveIndex::p] = pressure;
        p[M::PrimitiveIndex::alpha] =
            p[M::PrimitiveIndex::liquid_mass_fraction] = alpha;
        M::primToCons( p, u, params );
    }
};

struct TwoPhaseMeasures
{
    Scalar totals[6]{}; // total mass, liquid mass, energy, alpha, alpha*x,
                        // alpha*(1-alpha)
    Scalar pressure_error = 0.0;
    Scalar velocity_error = 0.0;
    Scalar profile_error = 0.0;
    int invalid = 0;
};

TwoPhaseMeasures measureTwoPhase( const solver::CompressibleFlow& solver,
                                  const io::SimulationInput& input )
{
    using M = ModelType;
    const auto& mesh = solver.mesh();
    const auto u = Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace{},
                                                        solver.state().view() );
    const auto dx = mesh.template blockCellSizes<Kokkos::HostSpace>();
    const auto x0 = mesh.template blockLowCorners<Kokkos::HostSpace>();
    const int ng = mesh.haloWidth();
    TwoPhaseMeasures local, global;
    for ( int b = 0; b < mesh.numLocalBlocks(); ++b )
    {
        Scalar volume = 1.0;
        for ( std::size_t d = 0; d < Dim; ++d )
            volume *= dx( b, d );
        for ( int i = ng; i < ng + mesh.blockCells()[0]; ++i )
            for ( int j = ng; j < ng + mesh.blockCells()[1]; ++j )
                for ( int k = Dim == 3 ? ng : 0;
                      k < ( Dim == 3 ? ng + mesh.blockCells()[Dim - 1] : 1 );
                      ++k )
                {
                    Scalar c[M::ncons()], p[M::nprim()];
                    for ( int n = 0; n < M::ncons(); ++n )
                        c[n] = mesh::component( u, b, i, j, k, n );
                    M::consToPrim( c, p, solver.params() );
                    if ( !hydro::isAdmissibleState<M>( c, solver.params() ) )
                        ++local.invalid;
                    const Scalar alpha = p[M::PrimitiveIndex::alpha];
                    const Scalar x = x0( b, 0 ) + ( i - ng + 0.5 ) * dx( b, 0 );
                    local.totals[0] += c[M::ConservedIndex::rho] * volume;
                    local.totals[1] +=
                        c[M::ConservedIndex::liquid_mass] * volume;
                    local.totals[2] += c[M::ConservedIndex::E] * volume;
                    local.totals[3] += alpha * volume;
                    local.totals[4] += alpha * x * volume;
                    local.totals[5] += alpha * ( 1.0 - alpha ) * volume;
                    local.pressure_error =
                        std::max( local.pressure_error,
                                  std::abs( p[M::PrimitiveIndex::p] -
                                            input.two_phase.pressure ) );
                    Scalar distance2 = 0.0;
                    const int index[3] = { i, j, k };
                    for ( std::size_t d = 0; d < Dim; ++d )
                    {
                        local.velocity_error =
                            std::max( local.velocity_error,
                                      std::abs( p[M::PrimitiveIndex::u + d] -
                                                input.two_phase.velocity[d] ) );
                        const Scalar coordinate =
                            x0( b, d ) + ( index[d] - ng + 0.5 ) * dx( b, d );
                        const Scalar distance =
                            coordinate - input.two_phase.center[d] -
                            solver.time() * input.two_phase.velocity[d];
                        distance2 += distance * distance;
                    }
                    const Scalar exact = multiphase::liquidIndicator(
                        std::sqrt( distance2 ) - input.two_phase.radius,
                        input.eos_params.interface_width );
                    local.profile_error += std::abs( alpha - exact ) * volume;
                }
    }
    MPI_Allreduce( local.totals, global.totals, 6, MPI_DOUBLE, MPI_SUM,
                   MPI_COMM_WORLD );
    MPI_Allreduce( &local.pressure_error, &global.pressure_error, 1, MPI_DOUBLE,
                   MPI_MAX, MPI_COMM_WORLD );
    MPI_Allreduce( &local.velocity_error, &global.velocity_error, 1, MPI_DOUBLE,
                   MPI_MAX, MPI_COMM_WORLD );
    MPI_Allreduce( &local.profile_error, &global.profile_error, 1, MPI_DOUBLE,
                   MPI_SUM, MPI_COMM_WORLD );
    MPI_Allreduce( &local.invalid, &global.invalid, 1, MPI_INT, MPI_SUM,
                   MPI_COMM_WORLD );
    return global;
}

} // namespace test
} // namespace heliosk

using namespace heliosk;

TEST_CASE(
    "Two-phase RHS reconstructs mass and indicator fluxes across block faces",
    "[multiphase][mpi][reconstruction]" )
{
    using M = ModelType;
    // Exercise the high-order path even in the default first-order build.
    using R =
        std::conditional_t<std::is_same_v<ReconstructorType, hydro::Weno1>,
                           hydro::Upwind3, ReconstructorType>;
    auto input = test::twoPhaseInput();
    input.eos_params.compression_speed = 0;
    solver::CompressibleFlow solver( MPI_COMM_WORLD, input );
    const auto& mesh = solver.mesh();
    initial_conditions::initializeCase( mesh, solver.state(), solver.params(),
                                        test::LinearContact{} );
    solver.prepareStateForRhs( solver.state() );
    solver::CompressibleFlow::FaceFluxes flux( mesh.localGrid() );
    ConservedField rhs( "contact_rhs", mesh.localGrid() );
    finite_volume::computeFluxBalance<M, R, RiemannType>(
        rhs, solver.state(), flux, mesh, solver.params() );
    const int ng = mesh.haloWidth();
    const auto x0 = mesh.blockLowCorners<Kokkos::HostSpace>();
    const auto dx = mesh.blockCellSizes<Kokkos::HostSpace>();
    auto check = [&]( const auto& field, int dir )
    {
        const auto f = Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace{},
                                                            field.view() );
        int local = 0, global = 0;
        for ( int b = 0; b < mesh.numLocalBlocks(); ++b )
        {
            // The middle face needs cells on both sides of a block boundary.
            if ( x0( b, dir ) != 0.5 )
                continue;
            Scalar alpha = 0.25;
            for ( int d = 0; d < static_cast<int>( Dim ); ++d )
                alpha +=
                    0.1 * ( x0( b, d ) + ( d == dir ? 0 : 0.5 * dx( b, d ) ) );
            for ( int c :
                  { M::ConservedIndex::alpha, M::ConservedIndex::liquid_mass } )
                CHECK( mesh::component( f, b, ng, ng, ng, c ) ==
                       Catch::Approx( 0.5 * alpha ).margin( 1e-12 ) );
            ++local;
        }
        MPI_Allreduce( &local, &global, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD );
        CHECK( global > 0 );
    };
    check( flux.flux<0>(), 0 );
    check( flux.flux<1>(), 1 );
#if HELIOSK_DIM == 3
    check( flux.flux<2>(), 2 );
#endif
}

TEST_CASE( "Stationary two-material interface preserves pressure and extensive "
           "quantities",
           "[multiphase][mpi][run]" )
{
    const auto input = test::twoPhaseInput();
    solver::CompressibleFlow solver( MPI_COMM_WORLD, input );
    CHECK( solver.mesh().haloWidth() == two_phase_halo_width );
    const auto before = test::measureTwoPhase( solver, input );
    solver.run();
    const auto after = test::measureTwoPhase( solver, input );
    CHECK( after.invalid == 0 );
    CHECK( after.pressure_error < 1.0e-9 );
    CHECK( after.velocity_error < 1.0e-10 );
    for ( int c = 0; c < 4; ++c )
        CHECK( after.totals[c] ==
               Catch::Approx( before.totals[c] ).epsilon( 1.0e-11 ) );
    CHECK( solver.time() == Catch::Approx( input.max_time ) );
}

TEST_CASE( "Frozen SG tension survives SSPRK3 while plasma checks each phase",
           "[multiphase][mpi][run][laser][positivity]" )
{
    auto input = test::twoPhaseInput();
    input.eos_params.compression_speed = 0;
    input.two_phase.pressure = -0.25;
    // Put the entire periodic domain in pure liquid.
    input.two_phase.radius = 3;
    solver::CompressibleFlow solver( MPI_COMM_WORLD, input );
    auto plasma = [&]()
    {
        solver.prepareStateForRhs( solver.state() );
        laser::buildPlasmaField<ModelType>( solver.state(), solver.mesh(),
                                            solver.params(),
                                            input.laser.plasma );
    };
    CHECK_NOTHROW( plasma() );
    solver.run();
    const auto after = test::measureTwoPhase( solver, input );
    CHECK( solver.time() == Catch::Approx( input.max_time ) );
    CHECK( after.invalid == 0 );
    CHECK( after.pressure_error < 1.e-11 );

    // The same pressure supports real frozen waves in this mixture, but
    // would imply a negative temperature for the ideal gas component.
    initial_conditions::initializeCase(
        solver.mesh(), solver.state(), solver.params(),
        test::LinearContact{ input.two_phase.pressure } );
    CHECK( test::measureTwoPhase( solver, input ).invalid == 0 );
    CHECK_THROWS_AS( plasma(), std::runtime_error );
}

TEST_CASE( "Translating two-material droplet moves its interface and converges",
           "[multiphase][mpi][transport]" )
{
    Scalar errors[2];
    int index = 0;
    for ( int resolution : { 16, 32 } )
    {
        auto input = test::twoPhaseInput( resolution );
        input.eos_params.compression_speed = 0.0;
        input.two_phase.velocity[0] = 0.5;
        solver::CompressibleFlow solver( MPI_COMM_WORLD, input );
        const auto before = test::measureTwoPhase( solver, input );
        solver.run();
        const auto after = test::measureTwoPhase( solver, input );
        CHECK( after.invalid == 0 );
        CHECK( after.pressure_error < 1.0e-9 );
        CHECK( after.velocity_error < 1.0e-10 );
        for ( int c = 0; c < 4; ++c )
            CHECK( after.totals[c] ==
                   Catch::Approx( before.totals[c] ).epsilon( 1.0e-11 ) );
        const Scalar displacement = after.totals[4] / after.totals[3] -
                                    before.totals[4] / before.totals[3];
        CHECK( displacement ==
               Catch::Approx( 0.5 * input.max_time ).margin( 2.0e-4 ) );
        errors[index++] = after.profile_error;
    }
    INFO( "coarse L1=" << errors[0] << " fine L1=" << errors[1] );
    CHECK( errors[1] < errors[0] );
}

TEST_CASE( "Conservative Level Set compression sharpens a broad interface",
           "[multiphase][mpi][compression]" )
{
    auto input = test::twoPhaseInput( 32 );
    input.eos_params.interface_width = 0.01;
    input.eos_params.compression_speed = 1.0;
    input.max_time = 0.05;
    solver::CompressibleFlow solver( MPI_COMM_WORLD, input );
    auto wide = input.eos_params;
    wide.interface_width = 0.06;
    initial_conditions::initializeCase(
        solver.mesh(), solver.state(), wide,
        initial_conditions::TwoPhaseDroplet<ModelType>{ input.two_phase } );
    solver.prepareGhosts( solver.state() );
    const auto before = test::measureTwoPhase( solver, input );
    solver.run();
    const auto after = test::measureTwoPhase( solver, input );
    CHECK( after.invalid == 0 );
    CHECK( after.totals[5] < before.totals[5] );
    CHECK( after.pressure_error < 1.0e-9 );
    for ( int c = 0; c < 4; ++c )
        CHECK( after.totals[c] ==
               Catch::Approx( before.totals[c] ).epsilon( 1.0e-11 ) );
}

TEST_CASE( "Two-material AMR transfers conserve mass and energy with pressure "
           "equilibrium",
           "[multiphase][mpi][amr]" )
{
    constexpr int block = two_phase_halo_width > 4 ? 16 : 8;
    auto input = test::twoPhaseInput( 2 * block );
    input.amr.block_cells.fill( block );
    input.amr.enabled = true;
    input.amr.max_level = 1;
    input.amr.regrid_interval = 0;
    input.amr.refine_threshold = 1.0e6;
    input.amr.derefine_threshold = 0.0;
    input.two_phase.velocity[0] = 0.1;
    solver::CompressibleFlow solver( MPI_COMM_WORLD, input );
    const auto before = test::measureTwoPhase( solver, input );
    std::vector<Cabana::Grid::RefineFlag> flags(
        solver.mesh().numLocalBlocks(), Cabana::Grid::RefineFlag::Keep );
    for ( int b = 0; b < solver.mesh().numLocalBlocks(); ++b )
        if ( solver.mesh().globalGrid()->localLeaf( b ).coord[0] == 0 )
            flags[b] = Cabana::Grid::RefineFlag::Refine;
    REQUIRE( solver.regridWithFlags( flags ) );
    const auto refined = test::measureTwoPhase( solver, input );
    CHECK( refined.invalid == 0 );
    CHECK( refined.pressure_error < 1.0e-9 );
    for ( int c = 0; c < 4; ++c )
        CHECK( refined.totals[c] ==
               Catch::Approx( before.totals[c] ).epsilon( 1.0e-11 ) );
    solver.run();
    const auto after = test::measureTwoPhase( solver, input );
    CHECK( after.invalid == 0 );
    CHECK( after.pressure_error < 1.0e-8 );
    for ( int c = 0; c < 3; ++c )
        CHECK( after.totals[c] ==
               Catch::Approx( before.totals[c] ).epsilon( 1.0e-10 ) );
    flags.assign( solver.mesh().numLocalBlocks(),
                  Cabana::Grid::RefineFlag::Derefine );
    REQUIRE( solver.regridWithFlags( flags ) );
    const auto coarsened = test::measureTwoPhase( solver, input );
    CHECK( coarsened.invalid == 0 );
    for ( int c = 0; c < 3; ++c )
        CHECK( coarsened.totals[c] ==
               Catch::Approx( before.totals[c] ).epsilon( 1.0e-10 ) );
}

TEST_CASE( "Two-phase laser deposits audited energy without changing either "
           "material mass",
           "[multiphase][mpi][laser]" )
{
    auto input = test::twoPhaseInput();
    input.high_corner.fill( 16.0e-6 );
    input.two_phase.center.fill( 8.0e-6 );
    input.two_phase.radius = 3.0e-6;
    input.two_phase.liquid_density = 10.0;
    input.two_phase.pressure = 1.0e9;
    input.eos_params.interface_width = 0.5e-6;
    input.eos_params.compression_speed = 0.0;
    input.eos_params.liquid = { 4.4, 6.0e8, 200.0, 118.71, 1.0 };
    input.eos_params.gas = { 1.4, 0.0, 700.0, 28.0, 0.0 };
    solver::CompressibleFlow solver( MPI_COMM_WORLD, input );
    const auto before = test::measureTwoPhase( solver, input );
    laser::LaserConfig config;
    config.enabled = true;
    config.coupling = "strang_midpoint";
    laser::Pulse pulse;
    pulse.type = "flat_top";
    pulse.start = 0.0;
    pulse.end = 1.0;
    pulse.peak_power = 1.0e8;
    config.pulses.push_back( pulse );
    laser::Beam beam;
    beam.num_rays = 16;
    beam.grid_type = Dim == 2 ? "uniform_1d" : "radial";
    beam.lens_position.fill( 8.0e-6 );
    beam.target_position.fill( 8.0e-6 );
    beam.lens_position[0] = -1.0e-6;
    beam.target_position[0] = 17.0e-6;
    beam.lens_semi_axes.fill( 3.0e-6 );
    beam.target_semi_axes.fill( 3.0e-6 );
    config.beams.push_back( beam );
    laser::EnergyDeposition heating( config );
    const auto initial = Kokkos::create_mirror( solver.state().view() );
    Kokkos::deep_copy( initial, solver.state().view() );
    const Scalar dt = 1.0e-13;
    heating.deposit( solver.state(), solver.mesh(), solver.params(), 0.0, dt, 1,
                     [&solver]( auto& state )
                     { solver.prepareGhosts( state ); } );
    const auto after = test::measureTwoPhase( solver, input );
    CHECK( after.invalid == 0 );
    CHECK( heating.lastAudit().deposited > 0.0 );
    CHECK( heating.lastAudit().relative_error < 1.0e-12 );
    CHECK( after.totals[0] == before.totals[0] );
    CHECK( after.totals[1] == before.totals[1] );
    CHECK( after.totals[3] == before.totals[3] );
    const auto current = Kokkos::create_mirror_view_and_copy(
        Kokkos::HostSpace{}, solver.state().view() );
    const auto dx = solver.mesh().template blockCellSizes<Kokkos::HostSpace>();
    const auto shape = solver.mesh().blockCells();
    const int ng = solver.mesh().haloWidth();
    Scalar local_increment = 0.0, increment;
    for ( int b = 0; b < solver.mesh().numLocalBlocks(); ++b )
    {
        Scalar volume = 1.0;
        for ( std::size_t d = 0; d < Dim; ++d )
            volume *= dx( b, d );
        for ( int i = ng; i < ng + shape[0]; ++i )
            for ( int j = ng; j < ng + shape[1]; ++j )
                for ( int k = Dim == 3 ? ng : 0;
                      k < ( Dim == 3 ? ng + shape[Dim - 1] : 1 ); ++k )
                    local_increment +=
                        volume *
                        ( mesh::component( current, b, i, j, k,
                                           ModelType::ConservedIndex::E ) -
                          mesh::component( initial, b, i, j, k,
                                           ModelType::ConservedIndex::E ) );
    }
    MPI_Allreduce( &local_increment, &increment, 1, MPI_DOUBLE, MPI_SUM,
                   MPI_COMM_WORLD );
    CHECK(
        increment ==
        Catch::Approx( heating.lastAudit().deposited * dt ).epsilon( 2.0e-5 ) );
}

TEST_CASE( "Two-phase output contains the material interface and composition",
           "[multiphase][mpi][io]" )
{
    auto input = test::twoPhaseInput( 8 );
    solver::CompressibleFlow solver( MPI_COMM_WORLD, input );
    int pid = static_cast<int>( getpid() );
    MPI_Bcast( &pid, 1, MPI_INT, 0, MPI_COMM_WORLD );
    io::SiloConfig output;
    output.output_dir = "/tmp/heliosk_two_phase_" + std::to_string( pid );
    output.prefix = "phase";
    const auto path = solver.writePlotFile( output );
    if ( solver.mesh().globalGrid()->commRank() == 0 )
    {
        DBfile* db = DBOpen( path.c_str(), DB_PDB, DB_READ );
        REQUIRE( db != nullptr );
        for ( const auto name : { "level_set", "liquid_mass_fraction", "p" } )
        {
            auto* variable = DBGetMultivar( db, name );
            REQUIRE( variable != nullptr );
            CHECK( variable->nvars == solver.mesh().numGlobalBlocks() );
            DBFreeMultivar( variable );
        }
        DBClose( db );
    }
}

TEST_CASE( "Two-phase input validates independent materials and rejects "
           "unsupported physics",
           "[multiphase][input]" )
{
    std::ostringstream yaml;
    yaml << "case: two_phase_droplet\ntime: {max_time: 0.01}\nmultiphase:\n  "
            "method: conservative_level_set\n"
         << "  interface_width: 0.01\n  liquid: {gamma: 4.4, pressure_offset: "
            "6.0}\n"
         << "  gas: {gamma: 1.4}\n  droplet:\n    center: [0.5, 0.5";
    if constexpr ( Dim == 3 )
        yaml << ", 0.5";
    yaml << "]\n    radius: 0.2\n    liquid_density: 1000\n    gas_density: "
            "1\n    pressure: 2\n";
    const auto text = yaml.str();
    const auto input = io::parseInputString( text );
    CHECK( input.eos_params.liquid.gamma == 4.4 );
    CHECK( input.eos_params.gas.gamma == 1.4 );
    auto fixed = YAML::Load( text );
    std::array<Scalar, ModelType::nprim()> prim{};
    using P = ModelType::PrimitiveIndex;
    prim[P::rho] = 1000;
    prim[P::alpha] = prim[P::liquid_mass_fraction] = 1;
    prim[P::p] = -0.25;
    fixed["boundary"]["x_lo"] = "fixed_value";
    fixed["boundary"]["x_lo_prim"] = prim;
    CHECK_NOTHROW( io::parseInputString( YAML::Dump( fixed ) ) );
    fixed["multiphase"]["compressible_volume_fraction"] = true;
    CHECK_THROWS( io::parseInputString( YAML::Dump( fixed ) ) );
    fixed["multiphase"]["compressible_volume_fraction"] = false;
    prim[P::alpha] = prim[P::liquid_mass_fraction] = 0;
    fixed["boundary"]["x_lo_prim"] = prim;
    CHECK_THROWS( io::parseInputString( YAML::Dump( fixed ) ) );
    // At this velocity roundoff in E - rho*u^2/2 can hide zero gas pressure.
    prim[P::rho] = 1.225;
    prim[P::u] = 105;
    prim[P::p] = 0;
    fixed["boundary"]["x_lo_prim"] = prim;
    CHECK_THROWS( io::parseInputString( YAML::Dump( fixed ) ) );
    prim[P::alpha] = prim[P::liquid_mass_fraction] = 1;
    prim[P::rho] = 1000;
    prim[P::u] = 974;
    prim[P::p] = -6.e8;
    fixed["multiphase"]["liquid"]["pressure_offset"] = 6.e8;
    fixed["boundary"]["x_lo_prim"] = prim;
    CHECK_THROWS( io::parseInputString( YAML::Dump( fixed ) ) );
    CHECK_THROWS( io::parseInputString( text + "  phase_change: true\n" ) );
    if constexpr ( Dim == 2 )
    {
        const auto capillary = io::parseInputString(
            text + "  surface_tension: 0.55\n  capillary_cfl: 0.25\n" );
        CHECK( capillary.eos_params.surface_tension == 0.55 );
        CHECK( capillary.eos_params.capillary_cfl == 0.25 );
        CHECK_NOTHROW( io::parseInputString(
            text +
            "  surface_tension: 0.55\namr: {enable: true, max_level: 1}\n" ) );
    }
    else
        CHECK_THROWS(
            io::parseInputString( text + "  surface_tension: 0.55\n" ) );
    CHECK_THROWS( io::parseInputString( text + "  surface_tension: -0.55\n" ) );
    CHECK_THROWS( io::parseInputString( text + "  surface_tension: .nan\n" ) );
    CHECK_THROWS( io::parseInputString( text + "  capillary_cfl: 0.0\n" ) );
    CHECK_THROWS( io::parseInputString( text + "  capillary_cfl: 1.1\n" ) );
    CHECK_THROWS( io::parseInputString( text + "eos: {gamma: 1.4}\n" ) );
    auto incompatible = test::twoPhaseInput();
    incompatible.ibm.enable = true;
    CHECK_THROWS( solver::CompressibleFlow( MPI_COMM_WORLD, incompatible ) );
    incompatible.ibm.enable = false;
    incompatible.laser.hydro_scheme = "pcm_hlle";
    CHECK_THROWS( solver::CompressibleFlow( MPI_COMM_WORLD, incompatible ) );
}

#if HELIOSK_DIM == 2

TEST_CASE( "Level Set interface curvature converges for a circle and vanishes "
           "for a plane",
           "[multiphase][surface_tension][geometry]" )
{
    using M = ModelType;
    Scalar errors[2]{};
    int level = 0;
    for ( int n : { 32, 64 } )
    {
        const Scalar h = 1.0 / n, radius = 0.2;
        M::Params params;
        params.interface_width = h;
        params.surface_tension = 0.55;
        Kokkos::View<Scalar****, Kokkos::HostSpace> circle( "circle", 1, n + 4,
                                                            n + 4, M::ncons() );
        auto plane = Kokkos::create_mirror( circle );
        for ( int i = 0; i < n + 4; ++i )
            for ( int j = 0; j < n + 4; ++j )
            {
                const Scalar x = ( i - 2 + 0.5 ) * h - 0.5;
                const Scalar y = ( j - 2 + 0.5 ) * h - 0.5;
                circle( 0, i, j, M::ConservedIndex::alpha ) =
                    multiphase::liquidIndicator( std::hypot( x, y ) - radius,
                                                 h );
                plane( 0, i, j, M::ConservedIndex::alpha ) =
                    multiphase::liquidIndicator( x, h );
            }
        Scalar error = 0.0, count = 0.0;
        Scalar net_force[2]{}, total_force = 0.0;
        for ( int i = 2; i < n + 2; ++i )
            for ( int j = 2; j < n + 2; ++j )
            {
                const Scalar x = ( i - 2 + 0.5 ) * h - 0.5;
                const Scalar y = ( j - 2 + 0.5 ) * h - 0.5;
                const Scalar distance = std::hypot( x, y ) - radius;
                const Scalar kappa =
                    multiphase::curvature2D( circle, 0, i, j, h, h, h );
                const auto force = multiphase::capillaryForce2D(
                    circle, 0, i, j, h, h, params );
                if ( std::abs( distance ) < h )
                {
                    error += std::abs( radius * kappa - 1.0 );
                    count += 1.0;
                    CHECK( force[0] * x + force[1] * y < 0.0 );
                }
                for ( int d = 0; d < 2; ++d )
                {
                    net_force[d] += force[d];
                    total_force += std::abs( force[d] );
                }
                CHECK( multiphase::curvature2D( plane, 0, i, j, h, h, h ) ==
                       Catch::Approx( 0.0 ).margin( 1.0e-10 ) );
            }
        REQUIRE( count > 0.0 );
        errors[level++] = error / count;
        CHECK( std::abs( net_force[0] ) < 1.0e-10 * total_force );
        CHECK( std::abs( net_force[1] ) < 1.0e-10 * total_force );
    }
    INFO( "coarse relative curvature error=" << errors[0]
                                             << " fine=" << errors[1] );
    CHECK( errors[1] < errors[0] );
    CHECK( errors[1] < 0.02 );
    CHECK( std::isfinite( multiphase::levelSetDistance( 0.0, 1.0 ) ) );
    CHECK( std::isfinite( multiphase::levelSetDistance( 1.0, 1.0 ) ) );
}

TEST_CASE( "Surface tension adds momentum and mechanical work without phase "
           "mass sources",
           "[multiphase][surface_tension][mpi]" )
{
    using M = ModelType;
    auto input = test::twoPhaseInput( 32 );
    input.eos_params.surface_tension = 0.01;
    input.two_phase.center.fill( 0.5 );
    input.two_phase.velocity = { 0.3, -0.2 };
    solver::CompressibleFlow solver( MPI_COMM_WORLD, input );
    ConservedField rhs( "capillary_rhs", solver.mesh().localGrid() );
    solver::CompressibleFlow::FaceFluxes flux( solver.mesh().localGrid() );
    multiphase::computeLevelSetFlux<0, ReconstructorType>(
        solver.state(), flux.flux<0>(), solver.mesh(), solver.params() );
    multiphase::computeLevelSetFlux<1, ReconstructorType>(
        solver.state(), flux.flux<1>(), solver.mesh(), solver.params() );
    flux.synchronize();
    Kokkos::deep_copy( rhs.view(), 0.0 );
    multiphase::addSurfaceTensionRhs( solver.state(), rhs, flux, solver.mesh(),
                                      solver.params() );
    const auto r =
        Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace{}, rhs.view() );
    const auto u = Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace{},
                                                        solver.state().view() );
    const int ng = solver.mesh().haloWidth();
    Scalar local_force = 0.0, global_force;
    for ( int b = 0; b < solver.mesh().numLocalBlocks(); ++b )
        for ( int i = ng; i < ng + solver.mesh().blockCells()[0]; ++i )
            for ( int j = ng; j < ng + solver.mesh().blockCells()[1]; ++j )
            {
                CHECK( r( b, i, j, M::ConservedIndex::rho ) == 0.0 );
                CHECK( r( b, i, j, M::ConservedIndex::liquid_mass ) == 0.0 );
                CHECK( r( b, i, j, M::ConservedIndex::alpha ) == 0.0 );
                Scalar work = 0.0;
                for ( int d = 0; d < 2; ++d )
                {
                    local_force +=
                        std::abs( r( b, i, j, M::ConservedIndex::rhou + d ) );
                    work += u( b, i, j, M::ConservedIndex::rhou + d ) /
                            u( b, i, j, M::ConservedIndex::rho ) *
                            r( b, i, j, M::ConservedIndex::rhou + d );
                }
                CHECK( r( b, i, j, M::ConservedIndex::E ) ==
                       Catch::Approx( work ).margin( 1.0e-12 ) );
                Scalar cons[M::ncons()], prim[M::nprim()];
                for ( int c = 0; c < M::ncons(); ++c )
                    cons[c] = u( b, i, j, c );
                M::consToPrim( cons, prim, solver.params() );
                CHECK( prim[M::PrimitiveIndex::p] ==
                       Catch::Approx( input.two_phase.pressure +
                                      input.eos_params.surface_tension /
                                          input.two_phase.radius *
                                          cons[M::ConservedIndex::alpha] ) );
            }
    MPI_Allreduce( &local_force, &global_force, 1, MPI_DOUBLE, MPI_SUM,
                   MPI_COMM_WORLD );
    CHECK( global_force > 0.0 );
}

TEST_CASE( "Matched capillary flux and force reduce a resting droplet residual",
           "[multiphase][surface_tension][mpi][equilibrium]" )
{
    using M = ModelType;
    auto input = test::twoPhaseInput( 64 );
    input.eos_params.surface_tension = 0.01;
    input.eos_params.compression_speed = 0.0;
    input.eos_params.interface_width = 1.0 / 64.0;
    input.two_phase.center.fill( 0.5 );
    solver::CompressibleFlow solver( MPI_COMM_WORLD, input );
    solver::CompressibleFlow::FaceFluxes flux( solver.mesh().localGrid() );
    ConservedField rhs( "laplace_rhs", solver.mesh().localGrid() );
    auto without_tension = solver.params();
    without_tension.surface_tension = 0.0;
    Scalar norms[2]{};
    for ( int balanced = 0; balanced < 2; ++balanced )
    {
        finite_volume::computeFluxBalance<M, ReconstructorType, RiemannType>(
            rhs, solver.state(), flux, solver.mesh(),
            balanced ? solver.params() : without_tension );
        const auto r = Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace{},
                                                            rhs.view() );
        const auto u = Kokkos::create_mirror_view_and_copy(
            Kokkos::HostSpace{}, solver.state().view() );
        const int ng = solver.mesh().haloWidth();
        Scalar local_norm = 0.0;
        for ( int b = 0; b < solver.mesh().numLocalBlocks(); ++b )
            for ( int i = ng; i < ng + solver.mesh().blockCells()[0]; ++i )
                for ( int j = ng; j < ng + solver.mesh().blockCells()[1]; ++j )
                {
                    const Scalar alpha = u( b, i, j, M::ConservedIndex::alpha );
                    if ( alpha > 0.1 && alpha < 0.9 )
                        for ( int d = 0; d < 2; ++d )
                            local_norm += std::abs(
                                r( b, i, j, M::ConservedIndex::rhou + d ) );
                }
        MPI_Allreduce( &local_norm, &norms[balanced], 1, MPI_DOUBLE, MPI_SUM,
                       MPI_COMM_WORLD );
    }
    REQUIRE( norms[0] > 0.0 );
    INFO( "unbalanced momentum residual=" << norms[0]
                                          << " balanced=" << norms[1] );
    CHECK( norms[1] < 0.1 * norms[0] );
}

TEST_CASE( "Reference laser parameters and a 5 ps two-phase coupling check",
           "[multiphase][surface_tension][laser][mpi][run]" )
{
    auto input = io::parseInputString( YAML::Dump( test::tinLaserCase() ) );
    CHECK( input.eos_params.surface_tension == 0.55 );
    CHECK( input.eos_params.liquid.ionization_model ==
           physics::IonizationModel::ThomasFermi );
    CHECK( input.eos_params.liquid.atomic_number == 50 );
    CHECK( input.eos_params.gas.ionization_model ==
           physics::IonizationModel::Neutral );
    CHECK( input.laser.metal_optics.enabled );
    CHECK( input.two_phase.liquid_density == 6980.0 );
    const auto& tin = input.eos_params.liquid;
    CHECK( ( input.two_phase.pressure + tin.pressure_offset ) /
               ( ( tin.gamma - 1.0 ) * input.two_phase.liquid_density *
                 tin.heat_capacity ) ==
           Catch::Approx( 593.0 ) );
    CHECK( std::sqrt(
               tin.gamma * ( input.two_phase.pressure + tin.pressure_offset ) /
               input.two_phase.liquid_density ) == Catch::Approx( 2471.0 ) );
    REQUIRE( input.laser.pulses.size() == 1 );
    REQUIRE( input.laser.beams.size() == 1 );
    const auto& pulse = input.laser.pulses[0];
    const auto& beam = input.laser.beams[0];
    CHECK( pulse.type == "gaussian" );
    CHECK( beam.profile == "gaussian" );
    CHECK( beam.wavelength == Catch::Approx( 1.064e-6 ) );
    CHECK( 2.0 * std::sqrt( 2.0 * std::log( 2.0 ) ) * pulse.sigma ==
           Catch::Approx( 10.0e-9 ) );
    CHECK( 2.0 * std::sqrt( std::log( 2.0 ) ) * beam.decay_radii[0] ==
           Catch::Approx( 115.0e-6 ) );
    CHECK( pulse.start == 0.0 );
    CHECK( pulse.center == Catch::Approx( 4.0 * pulse.sigma ) );
    CHECK( pulse.end == Catch::Approx( 8.0 * pulse.sigma ) );
    CHECK( beam.target_position[1] == input.two_phase.center[1] );
    CHECK(
        beam.target_semi_axes[0] ==
        Catch::Approx( 0.5 * ( input.high_corner[1] - input.low_corner[1] ) ) );
    // Match the center-plane fluence of a circular 7 mJ Gaussian beam.
    // The finite y window receives only its corresponding line-energy share.
    const Scalar decay = beam.decay_radii[0];
    const Scalar window_energy = 7.0e-3 / ( std::sqrt( physics::pi ) * decay ) *
                                 std::erf( beam.target_semi_axes[0] / decay );
    CHECK( pulse.integral( pulse.start, pulse.end ) ==
           Catch::Approx( window_energy ).epsilon( 1.0e-11 ) );
    // Exercise the actual pulse's early tail without making this regression
    // run through the entire nanosecond pulse or shifting its peak.
    input.max_time = 5.0e-12;
    input.max_steps = 100;
    input.output.plot_interval = 0;
    input.laser.summary_csv.clear();
    solver::CompressibleFlow solver( MPI_COMM_WORLD, input );
    const auto before = test::measureTwoPhase( solver, input );
    solver.run();
    const auto after = test::measureTwoPhase( solver, input );
    CHECK( after.invalid == 0 );
    CHECK( solver.time() == Catch::Approx( 5.0e-12 ).epsilon( 1.0e-12 ) );
    CHECK( solver.stepCount() >= 1 );
    CHECK( solver.stepCount() < input.max_steps );
    CHECK( after.totals[2] > before.totals[2] );
}

TEST_CASE( "An opaque planar interface absorbs Fresnel power in surface cells",
           "[multiphase][metal_optics][mpi][laser]" )
{
    auto input = test::twoPhaseInput( 16 );
    solver::CompressibleFlow solver( MPI_COMM_WORLD, input );
    initial_conditions::initializeCase( solver.mesh(), solver.state(),
                                        solver.params(), test::MetalSlab{} );
    solver.prepareGhosts( solver.state() );
    laser::LaserConfig cfg;
    cfg.enabled = true;
    cfg.metal_optics = { true, 3.92, 8.65, 1.064e-6 };
    laser::Pulse pulse;
    pulse.type = "flat_top";
    pulse.start = 0.0;
    pulse.end = 1.0;
    pulse.peak_power = 1000.0;
    cfg.pulses.push_back( pulse );
    laser::Beam beam;
    beam.wavelength = 1.064e-6;
    beam.num_rays = 16;
    beam.lens_position = { -0.1, 0.5 };
    beam.target_position = { 0.5, 0.5 };
    beam.lens_semi_axes = { 0.2 };
    beam.target_semi_axes = { 0.2 };
    cfg.beams.push_back( beam );
    laser::EnergyDeposition heating( cfg );
    const auto audit = heating.trace( solver.state(), solver.mesh(),
                                      solver.params(), 0.0, 1.0e-6 );
    const Scalar reflectance = laser::metalReflectance( 1.0, 3.92, 8.65 );
    CHECK( audit.deposited == Catch::Approx( 1000.0 * ( 1.0 - reflectance ) ) );
    CHECK( audit.escaped == Catch::Approx( 1000.0 * reflectance ) );
    CHECK( audit.relative_error < 1.0e-12 );
    const auto q = Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace{},
                                                        heating.diagnostics() );
    const auto x0 = solver.mesh().template blockLowCorners<Kokkos::HostSpace>();
    const auto dx = solver.mesh().template blockCellSizes<Kokkos::HostSpace>();
    const auto shape = solver.mesh().blockCells();
    Scalar local_total = 0.0, local_deep = 0.0;
    for ( int b = 0; b < solver.mesh().numLocalBlocks(); ++b )
        for ( int j = 0; j < shape[1]; ++j )
            for ( int i = 0; i < shape[0]; ++i )
            {
                const Scalar power =
                    q( b, i + shape[0] * j, 0 ) * dx( b, 0 ) * dx( b, 1 );
                local_total += power;
                const Scalar x = x0( b, 0 ) + ( i + 0.5 ) * dx( b, 0 );
                if ( x < 0.5 || x > 0.5 + dx( b, 0 ) )
                    local_deep += power;
            }
    Scalar total, deep;
    MPI_Allreduce( &local_total, &total, 1, MPI_DOUBLE, MPI_SUM,
                   MPI_COMM_WORLD );
    MPI_Allreduce( &local_deep, &deep, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD );
    CHECK( total == Catch::Approx( audit.deposited ) );
    CHECK( deep == Catch::Approx( 0.0 ).margin( 1.0e-12 ) );
    const auto before = test::measureTwoPhase( solver, input );
    heating.deposit( solver.state(), solver.mesh(), solver.params(), 0.0,
                     1.0e-8, 1, [&solver]( auto& state )
                     { solver.prepareGhosts( state ); } );
    const auto after = test::measureTwoPhase( solver, input );
    CHECK( after.totals[0] == before.totals[0] );
    CHECK( after.totals[1] == before.totals[1] );
    CHECK( after.totals[2] - before.totals[2] ==
           Catch::Approx( heating.lastAudit().deposited * 1.0e-8 )
               .epsilon( 1.0e-7 ) );
}

TEST_CASE( "Reference tin droplet receives laser power on its illuminated side",
           "[multiphase][metal_optics][mpi][laser]" )
{
    auto input = io::parseInputString( YAML::Dump( test::tinLaserCase() ) );
    input.laser.enabled = false;
    solver::CompressibleFlow solver( MPI_COMM_WORLD, input );
    input.laser.enabled = true;
    laser::EnergyDeposition heating( input.laser );
    const Scalar time = input.laser.pulses[0].center;
    const auto audit = heating.trace( solver.state(), solver.mesh(),
                                      solver.params(), time, 1.0e-12 );
    CHECK( audit.deposited > 0.0 );
    CHECK( audit.relative_error < 1.0e-12 );
    const auto q = Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace{},
                                                        heating.diagnostics() );
    const auto x0 = solver.mesh().template blockLowCorners<Kokkos::HostSpace>();
    const auto dx = solver.mesh().template blockCellSizes<Kokkos::HostSpace>();
    const auto shape = solver.mesh().blockCells();
    Scalar local[2]{}, global[2];
    for ( int b = 0; b < solver.mesh().numLocalBlocks(); ++b )
        for ( int j = 0; j < shape[1]; ++j )
            for ( int i = 0; i < shape[0]; ++i )
            {
                const Scalar power =
                    q( b, i + shape[0] * j, 0 ) * dx( b, 0 ) * dx( b, 1 );
                local[0] += power;
                if ( x0( b, 0 ) + ( i + 0.5 ) * dx( b, 0 ) <
                     input.two_phase.center[0] )
                    local[1] += power;
            }
    MPI_Allreduce( local, global, 2, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD );
    CHECK( global[0] == Catch::Approx( audit.deposited ) );
    CHECK( global[1] / global[0] > 0.99 );
    const auto root = test::tinLaserCase();
    auto invalid = YAML::Clone( root );
    invalid["multiphase"]["liquid"]["atomic_number"] = 0;
    CHECK_THROWS( io::parseInputString( YAML::Dump( invalid ) ) );
    invalid = YAML::Clone( root );
    invalid["multiphase"]["liquid"]["ionization_Z"] = 1.0;
    CHECK_THROWS( io::parseInputString( YAML::Dump( invalid ) ) );
    invalid = YAML::Clone( root );
    invalid["laser"]["metal_optics"]["wavelength"] = 351.0e-9;
    CHECK_THROWS( io::parseInputString( YAML::Dump( invalid ) ) );
}

TEST_CASE( "Liquid tin remains admissible through strong surface heating",
           "[multiphase][metal_optics][mpi][laser][run]" )
{
    auto input = io::parseInputString( YAML::Dump( test::tinLaserCase() ) );
    // A short flat peak-intensity exposure exercises the stiff liquid's
    // response, rather than only the weak leading tail of the full pulse.
    input.max_time = 1.0e-10;
    input.max_steps = 10000;
    input.output.plot_interval = 0;
    input.laser.summary_csv.clear();
    input.laser.pulses[0].type = "flat_top";
    input.laser.pulses[0].start = 0.0;
    input.laser.pulses[0].end = input.max_time;
    solver::CompressibleFlow solver( MPI_COMM_WORLD, input );
    const auto before = test::measureTwoPhase( solver, input );
    solver.run();
    const auto after = test::measureTwoPhase( solver, input );
    CHECK( after.invalid == 0 );
    CHECK( after.totals[2] > before.totals[2] );
    CHECK( after.velocity_error > 1.0 );
    CHECK( solver.time() ==
           Catch::Approx( input.max_time ).epsilon( 1.0e-12 ) );
    CHECK( solver.stepCount() > 1 );
}

TEST_CASE( "Tin laser pulse completes 40 ns without the 6.7 ns negative "
           "pressure regression",
           "[multiphase][metal_optics][mpi][laser][run][regression]" )
{
    auto input = io::parseInputString( YAML::Dump( test::tinLaserCase() ) );
    REQUIRE( input.eos_params.compressible_volume_fraction );
    REQUIRE( input.max_time == Catch::Approx( 4.0e-8 ) );
    // Retain the original compact uniform-grid negative-pressure regression.
    // AMR geometry/flux tests and the full example run cover adaptive meshes.
    input.num_cells.fill( 32 );
    input.amr.enabled = false;
    input.output.plot_interval = 0;
    input.laser.summary_csv.clear();
    solver::CompressibleFlow solver( MPI_COMM_WORLD, input );
    solver.run();
    const auto after = test::measureTwoPhase( solver, input );
    CHECK( solver.time() ==
           Catch::Approx( input.max_time ).epsilon( 1.0e-12 ) );
    CHECK( solver.stepCount() < input.max_steps );
    CHECK( after.invalid == 0 );
    // Open boundaries carry fluid energy out during this full-pulse run.
    // Source-energy conservation is checked separately in the slab test.
    CHECK( after.velocity_error > 1.0 );
}

TEST_CASE( "Oscillating drop matches the ALPACA quarter-domain initial state",
           "[multiphase][oscillating_drop][input]" )
{
    const auto example = std::filesystem::path( __FILE__ )
                             .parent_path()
                             .parent_path()
                             .parent_path() /
                         "examples/oscillating_drop_2d.yaml";
    const auto input = io::loadInputFile( example.string() );
    REQUIRE( ( input.two_phase.center == std::array<Scalar, 2>{ 0.0, 0.0 } ) );
    REQUIRE( input.output.plot_time_interval == 0.01 );
    CHECK( input.output.plot_interval == 0 );
    CHECK_FALSE( input.amr.enabled );
    CHECK_FALSE( input.laser.enabled );
    CHECK( input.two_phase.strain_rate == 2.5 );
    CHECK( input.boundaries.types[0] == boundary::Condition::Symmetry );
    CHECK( input.boundaries.types[2] == boundary::Condition::Symmetry );

    initial_conditions::TwoPhaseDroplet<ModelType> initial{ input.two_phase };
    Scalar u[ModelType::ncons()], p[ModelType::nprim()];
    initial( { 0.2, 0.1 }, {}, u, input.eos_params );
    ModelType::consToPrim( u, p, input.eos_params );
    CHECK( p[ModelType::PrimitiveIndex::rho] == Catch::Approx( 100.0 ) );
    CHECK( p[ModelType::PrimitiveIndex::u] == Catch::Approx( -0.5 ) );
    CHECK( p[ModelType::PrimitiveIndex::u + 1] == Catch::Approx( 0.25 ) );
    CHECK( p[ModelType::PrimitiveIndex::p] == Catch::Approx( 10500.0 ) );
    CHECK( ModelType::soundSpeedSquared( p, input.eos_params ) ==
           Catch::Approx( 7150.0 ) );
    initial( { 0.8, 0.8 }, {}, u, input.eos_params );
    ModelType::consToPrim( u, p, input.eos_params );
    CHECK( p[ModelType::PrimitiveIndex::rho] == Catch::Approx( 5.0 ) );
    CHECK( p[ModelType::PrimitiveIndex::u] == 0.0 );
    CHECK( p[ModelType::PrimitiveIndex::u + 1] == 0.0 );
    CHECK( p[ModelType::PrimitiveIndex::p] == Catch::Approx( 10000.0 ) );

    std::ifstream file( example );
    const std::string yaml( ( std::istreambuf_iterator<char>( file ) ), {} );
    auto replace = [&]( const std::string& from, const std::string& to )
    {
        std::string changed = yaml;
        changed.replace( changed.find( from ), from.size(), to );
        return changed;
    };
    CHECK_THROWS( io::parseInputString(
        replace( "[symmetry, symmetry]", "[zero_gradient, symmetry]" ) ) );
    CHECK_THROWS( io::parseInputString(
        replace( "center: [0.0, 0.0]", "center: [0.1, 0.0]" ) ) );
    CHECK_THROWS( io::parseInputString(
        replace( "strain_rate: 2.5", "strain_rate: .nan" ) ) );
    CHECK_THROWS( io::parseInputString(
        replace( "plot_time_interval: 0.01", "plot_time_interval: -0.01" ) ) );
    CHECK_THROWS( io::parseInputString( replace(
        "strain_rate: 2.5", "strain_rate: 2.5\n    velocity: [0.1, 0.0]" ) ) );
}

TEST_CASE( "Quarter-drop symmetry and physical-time output work under MPI",
           "[multiphase][oscillating_drop][mpi][run][io]" )
{
    const auto example = std::filesystem::path( __FILE__ )
                             .parent_path()
                             .parent_path()
                             .parent_path() /
                         "examples/oscillating_drop_2d.yaml";
    auto input = io::loadInputFile( example.string() );
    input.num_cells.fill( 32 );
    input.eos_params.interface_width = 1.0 / 64.0;
    input.max_time = 0.012;
    input.output.plot_time_interval = 0.005;
    int rank = 0, pid = getpid();
    MPI_Comm_rank( MPI_COMM_WORLD, &rank );
    MPI_Bcast( &pid, 1, MPI_INT, 0, MPI_COMM_WORLD );
    input.output.output_dir =
        "/tmp/heliosk_oscillating_" + std::to_string( pid );
    solver::CompressibleFlow solver( MPI_COMM_WORLD, input );
    solver.prepareGhosts( solver.state() );
    const auto state = Kokkos::create_mirror_view_and_copy(
        Kokkos::HostSpace{}, solver.state().view() );
    const auto masks = solver.mesh().physicalBoundaryMasks<Kokkos::HostSpace>();
    const int ng = solver.mesh().haloWidth();
    // At a west symmetry face the normal momentum is odd and alpha even.
    for ( int b = 0; b < solver.mesh().numLocalBlocks(); ++b )
        if ( masks( b, 0 ) )
            for ( int j = ng; j < ng + solver.mesh().blockCells()[1]; ++j )
            {
                CHECK( state( b, ng - 1, j, ModelType::ConservedIndex::rhou ) ==
                       Catch::Approx( -state(
                           b, ng, j, ModelType::ConservedIndex::rhou ) ) );
                CHECK(
                    state( b, ng - 1, j, ModelType::ConservedIndex::alpha ) ==
                    state( b, ng, j, ModelType::ConservedIndex::alpha ) );
            }
    const auto before = test::measureTwoPhase( solver, input );
    solver.run();
    const auto after = test::measureTwoPhase( solver, input );
    CHECK( after.invalid == 0 );
    CHECK( solver.time() == Catch::Approx( 0.012 ) );
    CHECK( after.totals[1] ==
           Catch::Approx( before.totals[1] ).epsilon( 1.0e-8 ) );
    if ( rank == 0 )
    {
        std::ifstream visit( input.output.output_dir + "/phase.visit" );
        std::string name;
        std::vector<double> times;
        while ( std::getline( visit, name ) )
        {
            DBfile* db =
                DBOpen( ( input.output.output_dir + "/" + name ).c_str(),
                        DB_PDB, DB_READ );
            REQUIRE( db != nullptr );
            DBmultimesh* mesh = DBGetMultimesh( db, "mesh" );
            REQUIRE( mesh != nullptr );
            DBquadmesh* block = DBGetQuadmesh( db, mesh->meshnames[0] );
            REQUIRE( block != nullptr );
            times.push_back( block->dtime );
            DBFreeQuadmesh( block );
            DBFreeMultimesh( mesh );
            DBClose( db );
        }
        REQUIRE( times.size() == 4 );
        CHECK( times[0] == 0.0 );
        CHECK( times[1] == Catch::Approx( 0.005 ) );
        CHECK( times[2] == Catch::Approx( 0.01 ) );
        CHECK( times[3] == Catch::Approx( 0.012 ) );
        std::filesystem::remove_all( input.output.output_dir );
    }
}

#endif // end HELIOSK_DIM == 2

#endif // end HELIOSK_MODEL_TWO_PHASE

#include "initial_conditions/laser_droplet.hpp"
#include "solver/compressible_flow.hpp"
#include <algorithm>
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <cmath>

/*! \file test_droplet.cpp
    \brief Circular target geometry, stationary equilibrium and laser heating.
 */
namespace heliosk
{
namespace test
{
YAML::Node dropletInput()
{
    auto root = YAML::Load( R"(
case: laser_droplet
units: {system: SI}
eos: {gamma: 1.6666666666666667}
droplet:
  radius: 1.5e-5
  interface_width: 2.5e-6
  density: 7000.0
  ambient_density: 17.85
  temperature: 3000.0
time: {max_time: 1.0e-12, max_steps: 10, cfl: 0.25}
output: {plot_interval: 0}
plasma: {model: ideal_1t, atomic_mass_A: 118.71, ionization_Z: 1.0, T_floor: 300.0}
laser:
  enabled: true
  pulses: [{id: 0, type: flat_top, start: 0.0, end: 1.0e-10, peak_power: 1.0e8}]
  beams:
    - id: 0
      wavelength: 0.351e-6
      num_rays: 16
)" );
    for ( std::size_t d = 0; d < Dim; ++d )
    {
        root["mesh"]["low"].push_back( d == 0 ? 0.0 : -4.0e-5 );
        root["mesh"]["high"].push_back( d == 0 ? 1.2e-4 : 4.0e-5 );
        root["mesh"]["ncells"].push_back( d == 0 ? 32 : ( d == 1 ? 24 : 8 ) );
        root["droplet"]["center"].push_back( d == 0 ? 7.0e-5 : 0.0 );
        root["laser"]["beams"][0]["lens_position"].push_back( d == 0 ? -1.0e-5
                                                                     : 0.0 );
        root["laser"]["beams"][0]["target_position"].push_back( d == 0 ? 7.0e-5
                                                                       : 0.0 );
        if ( d + 1 < Dim )
        {
            root["laser"]["beams"][0]["lens_semi_axes"].push_back( 1.0e-5 );
            root["laser"]["beams"][0]["target_semi_axes"].push_back( 1.0e-5 );
        }
    }
    root["laser"]["beams"][0]["grid_type"] = Dim == 2 ? "uniform_1d" : "radial";
    return root;
}
} // namespace test
} // namespace heliosk

using namespace heliosk;

TEST_CASE( "Droplet inputs reject invalid or missing target parameters",
           "[laser][droplet][input]" )
{
    auto root = test::dropletInput();
    CHECK_NOTHROW( io::parseInputString( YAML::Dump( root ) ) );
    SECTION( "negative radius" ) { root["droplet"]["radius"] = -1.0; }
    SECTION( "unresolved target definition" )
    {
        root["droplet"]["interface_width"] = 2.0e-5;
    }
    SECTION( "background denser than target" )
    {
        root["droplet"]["ambient_density"] = 8000.0;
    }
    SECTION( "subfloor core temperature" )
    {
        root["droplet"]["temperature"] = 1.0;
    }
    SECTION( "target crosses boundary" ) { root["droplet"]["center"][0] = 0.0; }
    SECTION( "missing droplet" ) { root.remove( "droplet" ); }
    SECTION( "laser disabled" ) { root["laser"]["enabled"] = false; }
    CHECK_THROWS( io::parseInputString( YAML::Dump( root ) ) );
}

TEST_CASE( "Droplet geometry is radial with uniform pressure and zero velocity",
           "[laser][droplet][case]" )
{
    const auto input =
        io::parseInputString( YAML::Dump( test::dropletInput() ) );
    initial_conditions::LaserDroplet<ModelType> profile{ input.laser.plasma,
                                                         input.laser.droplet };
    Kokkos::Array<Scalar, Dim> x{}, xi{};
    for ( std::size_t d = 0; d < Dim; ++d )
        x[d] = input.laser.droplet.center[d];
    Scalar U[ModelType::ConservedIndex::ncons],
        P[ModelType::PrimitiveIndex::nprim];
    profile( x, xi, U, input.eos_params );
    ModelType::consToPrim( U, P, input.eos_params );
    CHECK( P[ModelType::PrimitiveIndex::rho] ==
           Catch::Approx( 7000.0 ).epsilon( 2.0e-5 ) );
    const Scalar pressure = P[ModelType::PrimitiveIndex::p];
    const Scalar energy = U[ModelType::ConservedIndex::E];
    for ( std::size_t d = 0; d < Dim; ++d )
    {
        auto surface = x;
        surface[d] += input.laser.droplet.radius;
        profile( surface, xi, U, input.eos_params );
        ModelType::consToPrim( U, P, input.eos_params );
        CHECK( P[ModelType::PrimitiveIndex::rho] ==
               Catch::Approx( 0.5 * ( 7000.0 + 17.85 ) ) );
        CHECK( P[ModelType::PrimitiveIndex::p] == Catch::Approx( pressure ) );
        CHECK( U[ModelType::ConservedIndex::E] == Catch::Approx( energy ) );
        CHECK( P[ModelType::PrimitiveIndex::u + d] == 0.0 );
    }
    x[0] += 4.0 * input.laser.droplet.radius;
    profile( x, xi, U, input.eos_params );
    ModelType::consToPrim( U, P, input.eos_params );
    CHECK( P[ModelType::PrimitiveIndex::rho] == Catch::Approx( 17.85 ) );
    CHECK( P[ModelType::PrimitiveIndex::p] == Catch::Approx( pressure ) );
}

TEST_CASE(
    "Unilluminated droplet stays stationary and illuminated face absorbs",
    "[laser][droplet][mpi][run]" )
{
    auto root = test::dropletInput();
    root["laser"]["pulses"][0]["peak_power"] = 0.0;
    const auto input = io::parseInputString( YAML::Dump( root ) );
    solver::CompressibleFlow solver( MPI_COMM_WORLD, input );
    auto before = Kokkos::create_mirror( solver.state().view() );
    Kokkos::deep_copy( before, solver.state().view() );
    solver.run();
    const auto after = Kokkos::create_mirror_view_and_copy(
        Kokkos::HostSpace{}, solver.state().view() );
    const auto& mesh = solver.mesh();
    const int ng = mesh.haloWidth();
    Scalar local_error = 0.0;
    for ( int b = 0; b < mesh.numLocalBlocks(); ++b )
        for ( int i = ng; i < ng + mesh.blockCells()[0]; ++i )
            for ( int j = ng; j < ng + mesh.blockCells()[1]; ++j )
                for ( int k = Dim == 3 ? ng : 0;
                      k < ( Dim == 3 ? ng + mesh.blockCells()[Dim - 1] : 1 );
                      ++k )
                    for ( int c = 0; c < ModelType::ConservedIndex::ncons; ++c )
                    {
                        const Scalar old =
                            mesh::component( before, b, i, j, k, c );
                        const Scalar now =
                            mesh::component( after, b, i, j, k, c );
                        local_error = std::max(
                            local_error, std::abs( now - old ) /
                                             std::max( 1.0, std::abs( old ) ) );
                    }
    Scalar error = 0.0;
    MPI_Allreduce( &local_error, &error, 1, MPI_DOUBLE, MPI_MAX,
                   MPI_COMM_WORLD );
    CHECK( error < 1.0e-9 );
    auto config = input.laser;
    config.pulses[0].peak_power = 1.0e8;
    laser::EnergyDeposition heating( config );
    solver.prepareGhosts( solver.state() );
    const auto audit =
        heating.trace( solver.state(), mesh, solver.params(), 0.0, 1.0e-13 );
    CHECK( audit.deposited > 0.0 );
    CHECK( audit.relative_error < 1.0e-12 );
    const auto diagnostics = Kokkos::create_mirror_view_and_copy(
        Kokkos::HostSpace{}, heating.diagnostics() );
    const auto low = mesh.template blockLowCorners<Kokkos::HostSpace>();
    const auto dx = mesh.template blockCellSizes<Kokkos::HostSpace>();
    Scalar local_power[2] = { 0.0, 0.0 };
    for ( int b = 0; b < mesh.numLocalBlocks(); ++b )
        for ( int i = 0; i < mesh.blockCells()[0]; ++i )
            for ( int j = 0; j < mesh.blockCells()[1]; ++j )
                for ( int k = 0;
                      k < ( Dim == 3 ? mesh.blockCells()[Dim - 1] : 1 ); ++k )
                {
                    const int cell = i + mesh.blockCells()[0] *
                                             ( j + mesh.blockCells()[1] * k );
                    const int side = low( b, 0 ) + ( i + 0.5 ) * dx( b, 0 ) <
                                             input.laser.droplet.center[0]
                                         ? 0
                                         : 1;
                    Scalar volume = 1.0;
                    for ( std::size_t d = 0; d < Dim; ++d )
                        volume *= dx( b, d );
                    local_power[side] += diagnostics( b, cell, 0 ) * volume;
                }
    Scalar power[2];
    MPI_Allreduce( local_power, power, 2, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD );
    CHECK( power[0] > 10.0 * power[1] );
    CHECK( power[0] + power[1] ==
           Catch::Approx( audit.deposited ).epsilon( 1.0e-10 ) );
}

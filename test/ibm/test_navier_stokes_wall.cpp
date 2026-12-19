/*!
  \file test_navier_stokes_wall.cpp
  \brief Viscous drag and conservation in a periodic cut-cell channel.
*/
#ifdef HELIOSK_MODEL_NAVIER_STOKES

#include <array>
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <mpi.h>
#include <yaml-cpp/yaml.h>

#include "../mesh/conserved_integral.hpp"
#include "ibm/conservative_mixing.hpp"
#include "solver/compressible_flow.hpp"

namespace heliosk
{
namespace test
{
namespace ibm_channel
{

// Every 8-cell block intersects one wall. The outer fluid regions join
// periodically in y. Both cut rows have alpha = 1/4 to exercise mixing.
io::SimulationInput channelInput( bool moving, bool viscous )
{
    auto root = YAML::Load( R"(
viscosity: {shear: 0.01, bulk: 0.002, prandtl: 0.71}
time: {cfl: 0.2, max_time: 1.0, max_steps: 3}
output: {plot_interval: 0}
ibm: {enable: true, mix_threshold: 0.5}
)" );
    root["case"] = moving ? "mach3_flow" : "lid_driven_cavity";
    root["viscosity"]["enable"] = viscous;
    YAML::Node slab;
    for ( std::size_t d = 0; d < Dim; ++d )
    {
        root["mesh"]["ncells"].push_back( 16 );
        root["mesh"]["periodic"].push_back( true );
        root["amr"]["block_cells"].push_back( 8 );
        slab["low"].push_back( d == 1 ? 4.25 / 16 : -1.0 );
        slab["high"].push_back( d == 1 ? 11.75 / 16 : 2.0 );
    }
    root["ibm"]["boxes"].push_back( slab );
    return io::parseInputString( YAML::Dump( root ) );
}

enum Integral
{
    mass,
    momentum_x,
    total_energy,
    kinetic_energy,
    count
};

//! Integrate over the fluid only, excluding solid extrapolation layers.
std::array<Scalar, count> integrals( const solver::CompressibleFlow& solver )
{
    using C = ModelType::ConservedIndex;
    const auto& cut = *solver.cutCellMesh();
    const auto ids = Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(),
                                                          cut.cutBlockIds() );
    const auto alpha = Kokkos::create_mirror_view_and_copy(
        Kokkos::HostSpace(), cut.volumeFraction() );
    const auto u = Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(),
                                                        solver.state().view() );
    const auto own =
        solver.state().indexSpace( Cabana::Grid::Own(), Cabana::Grid::Local() );
    const auto dx = solver.mesh().blockCellSizes<Kokkos::HostSpace>();
    std::array<Scalar, count> local{}, global{};
    for ( int cb = 0; cb < cut.numCutBlocks(); ++cb )
    {
        const int b = ids( cb );
        Scalar volume = 1;
        for ( std::size_t d = 0; d < Dim; ++d )
            volume *= dx( b, d );
        for ( int i = own.min( 1 ); i < own.max( 1 ); ++i )
            for ( int j = own.min( 2 ); j < own.max( 2 ); ++j )
                for ( int k = firstK( own ); k < pastLastK( own ); ++k )
                {
                    const Scalar dv =
                        volume * ibm::fluidVolume( alpha, cb, i, j, k );
                    if ( dv <= 0 )
                        continue;
                    const Scalar rho = mesh::component( u, b, i, j, k, C::rho );
                    local[mass] += dv * rho;
                    local[momentum_x] +=
                        dv * mesh::component( u, b, i, j, k, C::rhou );
                    local[total_energy] +=
                        dv * mesh::component( u, b, i, j, k, C::E );
                    for ( std::size_t d = 0; d < Dim; ++d )
                    {
                        const Scalar m =
                            mesh::component( u, b, i, j, k, C::rhou + d );
                        local[kinetic_energy] += 0.5 * dv * m * m / rho;
                    }
                }
    }
    MPI_Allreduce( local.data(), global.data(), count, MPI_DOUBLE, MPI_SUM,
                   MPI_COMM_WORLD );
    return global;
}

TEST_CASE( "Stationary adiabatic immersed walls dissipate tangential motion "
           "and conserve fluid mass and total energy",
           "[ibm][viscosity][solver][mpi]" )
{
    bool moving = true, viscous = true, zero_transport = false;
    SECTION( "quiescent fluid" ) { moving = false; }
    SECTION( "viscous parallel flow" ) {}
    SECTION( "inviscid slip limit" ) { viscous = false; }
    SECTION( "zero transport coefficients" ) { zero_transport = true; }

    auto input = channelInput( moving, viscous );
    if ( zero_transport )
    {
        input.eos_params.shear_viscosity = 0;
        input.eos_params.bulk_viscosity = 0;
    }
    solver::CompressibleFlow solver( MPI_COMM_WORLD, input );
    REQUIRE( solver.hasIbm() );
    REQUIRE( solver.params().enabled == viscous );
    if ( moving )
    {
        // A tangential freestream is reflected only for a no-slip wall.
        const auto& cut = *solver.cutCellMesh();
        const auto ids = Kokkos::create_mirror_view_and_copy(
            Kokkos::HostSpace(), cut.cutBlockIds() );
        const auto ghosts = Kokkos::create_mirror_view_and_copy(
            Kokkos::HostSpace(), cut.solidGhostCellCoords() );
        const auto u = Kokkos::create_mirror_view_and_copy(
            Kokkos::HostSpace(), solver.state().view() );
        const Scalar sign = viscous && !zero_transport ? -1 : 1;
        if ( cut.totalSolidGhostCells() > 0 )
        {
            const int b = ids( ghosts( 0, 0 ) ), i = ghosts( 0, 1 ),
                      j = ghosts( 0, 2 ), k = Dim == 3 ? ghosts( 0, 3 ) : 0;
            using C = ModelType::ConservedIndex;
            CHECK( mesh::component( u, b, i, j, k, C::rho ) ==
                   Catch::Approx( 1.4 ) );
            CHECK( mesh::component( u, b, i, j, k, C::rhou ) ==
                   Catch::Approx( sign * 4.2 ) );
            CHECK( mesh::component( u, b, i, j, k, C::E ) ==
                   Catch::Approx( 8.8 ) );
        }
    }
    const auto initial = integrals( solver );
    CHECK( initial[mass] ==
           Catch::Approx( ( moving ? 1.4 : 1.0 ) * 8.5 / 16 ) );
    solver.run();
    REQUIRE( solver.stepCount() == input.max_steps );
    const auto final = integrals( solver );
    CHECK( final[mass] == Catch::Approx( initial[mass] ).epsilon( 1.e-11 ) );
    CHECK( final[total_energy] ==
           Catch::Approx( initial[total_energy] ).epsilon( 1.e-11 ) );
    if ( !moving )
        CHECK( final[kinetic_energy] < 1.e-20 );
    else if ( viscous && !zero_transport )
    {
        CHECK( final[momentum_x] > 0 );
        CHECK( final[momentum_x] < 0.99999 * initial[momentum_x] );
        CHECK( final[kinetic_energy] < 0.99999 * initial[kinetic_energy] );
    }
    else
        CHECK( final[momentum_x] ==
               Catch::Approx( initial[momentum_x] ).epsilon( 1.e-11 ) );
}

TEST_CASE(
    "Planar cut walls give the expected initial shear and diffusive step",
    "[ibm][viscosity][cfl][mpi]" )
{
    auto input = channelInput( true, true );
    auto& params = input.eos_params;
    params.shear_viscosity = 0.5;
    params.bulk_viscosity = 0;
    params.prandtl = 0;
    constexpr Scalar dx = 1.0 / 16;
    Scalar distance = 0.625 * dx, fraction = input.ibm.mix_threshold;
    SECTION( "each quarter cell shares its state with a full neighbor" ) {}
    SECTION( "a quarter cell against a physical boundary has no recipient" )
    {
        input.periodic[1] = false;
        for ( int side = 0; side < 2; ++side )
            input.boundaries.setFace( 1, side,
                                      boundary::Condition::ZeroGradient );
        input.ibm.boxes[0].low[1] = 0.25 * dx;
        input.ibm.boxes[0].high[1] = 2;
        fraction = 0.25;
        distance = 0.125 * dx;
    }
    solver::CompressibleFlow solver( MPI_COMM_WORLD, input );
    const Scalar nu = ( 4.0 / 3 ) * params.shear_viscosity / 1.4;
    const Scalar rate =
        nu * ( 2 * Dim / ( dx * dx ) + 1 / ( dx * distance ) ) / fraction;
    CHECK( solver.computeDt( input.cfl ) ==
           Catch::Approx( input.cfl / rate ).epsilon( 1.e-12 ) );

    if ( !input.periodic[1] )
        return;
    // The two immersed walls each have unit area.
    const auto before = integrals( solver );
    constexpr Scalar dt = 1.e-7;
    solver.evolve( dt, input.cfl, {}, 1 );
    const auto after = integrals( solver );
    const Scalar drag = ( before[momentum_x] - after[momentum_x] ) / dt;
    CHECK( drag == Catch::Approx( 2 * params.shear_viscosity * 3 / distance )
                       .epsilon( 5.e-5 ) );
}

TEST_CASE( "Heat crosses open faces in a block containing an immersed wall",
           "[ibm][viscosity][heat][mpi]" )
{
    const auto input = channelInput( false, true );
    solver::CompressibleFlow solver( MPI_COMM_WORLD, input );
    auto own =
        solver.state().indexSpace( Cabana::Grid::Own(), Cabana::Grid::Local() );
    auto u = Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(),
                                                  solver.state().view() );
    // Alternating T = 1 and 0.8 at p = 1, with no advective energy flux.
    using C = ModelType::ConservedIndex;
    const Scalar e = 1 / ( input.eos_params.gamma - 1 );
    for ( int b = 0; b < solver.mesh().numLocalBlocks(); ++b )
        for ( int i = own.min( 1 ); i < own.max( 1 ); ++i )
            for ( int j = own.min( 2 ); j < own.max( 2 ); ++j )
                for ( int k = firstK( own ); k < pastLastK( own ); ++k )
                {
                    mesh::component( u, b, i, j, k, C::rho ) = i % 2 ? 1.25 : 1;
                    mesh::component( u, b, i, j, k, C::E ) = e;
                }
    Kokkos::deep_copy( solver.state().view(), u );
    constexpr Scalar dt = 1.e-7;
    solver.evolve( dt, input.cfl, {}, 1 );
    Kokkos::deep_copy( u, solver.state().view() );
    const Scalar cooling =
        0.4 * ModelType::thermalConductivity( input.eos_params ) * 16 * 16;
    for ( int b = 0; b < solver.mesh().numLocalBlocks(); ++b )
    {
        const bool lower =
            solver.mesh().globalGrid()->localLeaf( b ).coord[1] == 0;
        const int j = lower ? own.min( 2 ) : own.max( 2 ) - 1;
        const int i = own.min( 1 ) + own.min( 1 ) % 2;
        CHECK( ( e - mesh::component( u, b, i, j, firstK( own ), C::E ) ) /
                   dt ==
               Catch::Approx( cooling ).epsilon( 5.e-5 ) );
    }
}

} // namespace ibm_channel
} // namespace test
} // namespace heliosk

#endif // end HELIOSK_MODEL_NAVIER_STOKES

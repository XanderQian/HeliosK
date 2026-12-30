//---------------------------------------------------------------------------//
/*!
  \file test_transport.cpp
  \brief Photon advection, pressure work and multigroup exchange on FEOS leaves.
*/
#include "radiation/transport.hpp"

#include "../mesh/conserved_integral.hpp"
#include "finite_volume/face_flux.hpp"
#include "math/compensated_sum.hpp"
#include "radiation/advection.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <tuple>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <yaml-cpp/yaml.h>

namespace heliosk
{
namespace test
{
//---------------------------------------------------------------------------//
//! Constant gas state on both sides of every face, including hydro ghosts.
void fillTransportTin( ConservedField& state, const EOSParams& eos, Scalar rho,
                       Scalar temperature, Scalar vx, Scalar vy )
{
    using C = ModelType::ConservedIndex;
    const Scalar energy =
        rho * ( EOSType::specificEnergy( rho, temperature, eos ) +
                0.5 * ( vx * vx + vy * vy ) );
    Scalar value[C::ncons]{};
    value[C::rho] = rho;
    value[C::rhou] = rho * vx;
    value[C::rhou + 1] = rho * vy;
    value[C::E] = energy;
    for ( int c = 0; c < C::ncons; ++c )
        Kokkos::deep_copy( Kokkos::subview( state.view(), Kokkos::ALL,
                                            Kokkos::ALL, Kokkos::ALL, c ),
                           value[c] );
}

//---------------------------------------------------------------------------//
TEST_CASE( "The Planck bands and their slopes sum to the blackbody limit",
           "[radiation][planck]" )
{
    using namespace radiation;
    for ( int count : { 1, 8, 20 } )
    {
        CAPTURE( count );
        const auto opacity =
            count == 1 ? OpacityTable( 50. )
                       : OpacityTable( HELIOSK_SOURCE_DIR "/data/opacity/sn" +
                                       std::to_string( count ) + ".bin" );
        REQUIRE( opacity.groups() == count );
        const Kokkos::Array<Scalar, 6> temperatures{
            505., 3.5 * kelvin_per_ev, 1.e4, 1.e5, 5.e5, 1.e7 };
        Kokkos::View<Scalar* [4]> sums( "planck_moments", temperatures.size() );
        Kokkos::parallel_for(
            "planck_groups", temperatures.size(), KOKKOS_LAMBDA( int i ) {
                const Scalar t = temperatures[i];
                Scalar e = 0, d = 0, invalid = 0;
                for ( int g = 0; g < count; ++g )
                {
                    const auto p = opacity.planck( g, t );
                    const auto k = opacity.at( g, 6900., t );
                    if ( !( p.energy >= 0 && p.derivative >= 0 &&
                            k.absorption > 0 && k.absorption == k.emission &&
                            k.rosseland > 0 ) )
                        ++invalid;
                    e += p.energy;
                    d += p.derivative;
                }
                sums( i, 0 ) = e;
                sums( i, 1 ) = d;
                sums( i, 2 ) = invalid;
                sums( i, 3 ) = opacity.planck( 0, t ).energy / e;
            } );
        const auto h =
            Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(), sums );
        for ( int i = 0; i < h.extent_int( 0 ); ++i )
        {
            const Scalar t = temperatures[i];
            CAPTURE( t );
            REQUIRE( h( i, 2 ) == 0 );
            const Scalar total = radiation_constant * t * t * t * t;
            REQUIRE( h( i, 0 ) == Catch::Approx( total ).epsilon( 1.e-13 ) );
            REQUIRE( h( i, 1 ) ==
                     Catch::Approx( 4 * total / t ).epsilon( 1.e-13 ) );
        }
        // SN8's first band ends at 3.5 eV, giving x = 1 here.
        if ( count == 8 )
            REQUIRE( h( 1, 3 ) ==
                     Catch::Approx( 0.03461769106553 ).epsilon( 1.e-12 ) );
    }
}

//---------------------------------------------------------------------------//
TEST_CASE( "One and three band tables use separate opacity means",
           "[radiation][planck]" )
{
    using namespace radiation;
    int rank;
    MPI_Comm_rank( MPI_COMM_WORLD, &rank );
    const auto stamp =
        std::chrono::steady_clock::now().time_since_epoch().count();
    const auto path = std::filesystem::temp_directory_path() /
                      ( "test_heliosk_feos_bands_" + std::to_string( rank ) +
                        "_" + std::to_string( stamp ) );
    for ( std::uint32_t count : { 1u, 3u } )
    {
        CAPTURE( count );
        // Two temperatures, two densities and three different mass means.
        const std::uint32_t shape[] = { 2, 2, count, 3 };
        const Scalar limits[] = { 0.1, 10., 0.01, 100. };
        const Scalar edges[] = { 0., 1., 2., 4. };
        std::ofstream out( path, std::ios::binary );
        out.write( "SNMGFLD1", 8 );
        out.write( reinterpret_cast<const char*>( shape ), sizeof( shape ) );
        out.write( reinterpret_cast<const char*>( limits ), sizeof( limits ) );
        out.write( reinterpret_cast<const char*>( edges ),
                   ( count + 1 ) * sizeof( Scalar ) );
        for ( int cell = 0; cell < 4; ++cell )
            for ( int m = 0; m < 3; ++m )
                for ( unsigned g = 0; g < count; ++g )
                {
                    const Scalar value = std::log( ( 1. + m ) * ( 1. + g ) );
                    out.write( reinterpret_cast<const char*>( &value ),
                               sizeof( value ) );
                }
        out.close();
        REQUIRE( out.good() );
        const OpacityTable opacity( path.string() );
        std::filesystem::remove( path );
        REQUIRE( opacity.groups() == int( count ) );
        constexpr Scalar t = kelvin_per_ev;
        Scalar energy;
        int wrong;
        Kokkos::parallel_reduce(
            "tabulated_bands", count,
            KOKKOS_LAMBDA( int g, Scalar& e, int& invalid ) {
                const auto k = opacity.at( g, 1., t );
                if ( Kokkos::abs( k.absorption - ( g + 1 ) ) > 1.e-12 ||
                     Kokkos::abs( k.emission - 2 * ( g + 1 ) ) > 1.e-12 ||
                     Kokkos::abs( k.rosseland - 3 * ( g + 1 ) ) > 1.e-12 )
                    ++invalid;
                e += opacity.planck( g, t ).energy;
            },
            Kokkos::Sum<Scalar>( energy ), Kokkos::Sum<int>( wrong ) );
        CHECK( wrong == 0 );
        CHECK( energy == Catch::Approx( radiation_constant * t * t * t * t )
                             .epsilon( 1.e-13 ) );
    }
}

//---------------------------------------------------------------------------//
TEST_CASE( "Flux limiting recovers diffusion and bounds free streaming",
           "[radiation][fld]" )
{
    using namespace radiation;
    REQUIRE( fluxLimiter( 0 ) == Catch::Approx( 1. / 3 ) );
    REQUIRE( fluxLimiter( 1 ) == Catch::Approx( 0.3 ) );
    for ( Scalar r : { 1.e-8, 0.1, 10., 1.e8, 1.e300 } )
    {
        CAPTURE( r );
        REQUIRE( fluxLimiter( r ) > 0 );
        REQUIRE( fluxLimiter( r ) * r <= 1. );
    }
    REQUIRE( fluxLimiter( 1.e12 ) * 1.e12 == Catch::Approx( 1. ) );
    REQUIRE( participation( 1.e-5, 1.e-5 ) == 0 );
    REQUIRE( participation( 1.e-4, 1.e-5 ) == 1 );
    CHECK_FALSE( parseInput( YAML::Load( "radiation: {cuda_graph: false}" ) )
                     .cuda_graph );
    REQUIRE_THROWS_AS( parseInput( YAML::Load( "radiation: {groups: 0}" ) ),
                       std::invalid_argument );
    REQUIRE_THROWS_AS(
        Transport( parseInput( YAML::Load( "radiation: {groups: 2}" ) ) ),
        std::invalid_argument );
}

//---------------------------------------------------------------------------//
TEST_CASE(
    "Gray and spectral radiation start in local equilibrium with moving tin",
    "[radiation][lte]" )
{
    using C = ModelType::ConservedIndex;
    const auto eos =
        EOSType::load( HELIOSK_SOURCE_DIR "/data/feos/sn_pte.bin" );
    constexpr Scalar h = 1.25e-6;
    FlowMesh mesh( MPI_COMM_SELF, { 0., 0. }, { 4 * h, 4 * h }, { 4, 4 },
                   { true, true }, 1, 0, { 4, 4 } );
    ConservedField state( "moving_tin", mesh.localGrid() );
    auto u = Kokkos::create_mirror_view( state.view() );
    Kokkos::deep_copy( u, 0. );
    Scalar initial = 0.;
    for ( int i = 1; i <= 4; ++i )
        for ( int j = 1; j <= 4; ++j )
        {
            // The rarefied background also starts at the matter temperature.
            const Scalar rho = i <= 2 ? 1.e-5 : 100.;
            const Scalar t = 1.e4 * ( 4 * i + j );
            const Scalar vx = 3000. * i, vy = -4000. * j;
            u( 0, i, j, C::rho ) = rho;
            u( 0, i, j, C::rhou ) = rho * vx;
            u( 0, i, j, C::rhou + 1 ) = rho * vy;
            u( 0, i, j, C::E ) =
                rho * ( EOSType::specificEnergy( rho, t, eos ) +
                        0.5 * ( vx * vx + vy * vy ) );
            initial += radiation::radiation_constant * t * t * t * t * h * h;
        }
    Kokkos::deep_copy( state.view(), u );
    for ( int count : { 1, 8 } )
    {
        CAPTURE( count );
        radiation::Config cfg;
        cfg.enabled = true;
        cfg.groups = count;
        cfg.vacuum_density = 1.e-4;
        if ( count > 1 )
            cfg.opacity_table = HELIOSK_SOURCE_DIR "/data/opacity/sn8.bin";
        radiation::Transport transport( cfg );
        transport.regrid( mesh, state, eos );
        REQUIRE( transport.groups().size() ==
                 static_cast<std::size_t>( count ) );
        CHECK( transport.storedEnergy() ==
               Catch::Approx( initial ).epsilon( 1.e-10 ) );
        CHECK( transport.escapedEnergy() == 0. );
        const auto opacity = count == 1
                                 ? radiation::OpacityTable( cfg.gray_opacity )
                                 : radiation::OpacityTable( cfg.opacity_table );
        for ( int g = 0; g < count; ++g )
        {
            CAPTURE( g );
            const auto band = transport.groups()[g].view();
            int wrong;
            Kokkos::parallel_reduce(
                "equilibrium_spectrum", 16,
                KOKKOS_LAMBDA( int n, int& invalid ) {
                    const int i = 1 + n / 4, j = 1 + n % 4;
                    const Scalar t = 1.e4 * ( 4 * i + j );
                    const Scalar expected = opacity.planck( g, t ).energy;
                    if ( !( Kokkos::abs( band( 0, i, j, 0 ) - expected ) <=
                            1.e-9 * expected ) )
                        ++invalid;
                },
                wrong );
            CHECK( wrong == 0 );
        }
    }
}

//---------------------------------------------------------------------------//
TEST_CASE( "Radiation acoustics use all bands and the innermost annulus",
           "[radiation][cfl][axisymmetric]" )
{
    constexpr Scalar h = 1.e-6, rho = 100., t = 1.e5;
    constexpr Scalar vx = -1500., vy = 750., cfl = 0.3;
    FlowMesh mesh( MPI_COMM_SELF, { 0., 0. }, { 8 * h, 4 * h }, { 4, 4 },
                   { true, false }, 1, 0, { 4, 4 }, { true, true },
                   Cabana::Grid::AdaptiveBlockOrder::Morton, true );
    const auto eos =
        EOSType::load( HELIOSK_SOURCE_DIR "/data/feos/sn_pte.bin" );
    ConservedField state( "moving_tin", mesh.localGrid() );
    fillTransportTin( state, eos, rho, t, vx, vy );
    const Scalar cs2 = EOSType::soundSpeedSquaredAtTemperature( rho, t, eos );
    REQUIRE( cs2 > 0. );
    for ( Scalar active : { 0., 0.5, 1. } )
    {
        CAPTURE( active );
        radiation::Config cfg;
        cfg.enabled = true;
        cfg.opacity_table = HELIOSK_SOURCE_DIR "/data/opacity/sn8.bin";
        cfg.vacuum_density = rho / ( 1 + active );
        radiation::Transport light( cfg );
        light.regrid( mesh, state, eos );
        for ( int g = 0; g < 8; ++g )
            Kokkos::deep_copy( light.groups()[g].view(),
                               ( g + 1 ) * rho * cs2 / 36 );
        const Scalar c = std::sqrt( cs2 * ( 1 + 4 * active / 9 ) );
        const Scalar rate =
            ( std::abs( vx ) + c ) / ( 2 * h ) + 2 * ( std::abs( vy ) + c ) / h;
        CHECK( light.computeDt( state, mesh, eos, cfl ) ==
               Catch::Approx( cfl / rate ).epsilon( 1.e-10 ) );
    }
}

//---------------------------------------------------------------------------//
TEST_CASE( "SSPRK3 applies the radiation impulse and opposite photon work",
           "[radiation][pressure][ssprk3][positivity]" )
{
    using C = ModelType::ConservedIndex;
    constexpr Scalar h = 1.e-6, rho = 100., speed = 1000., center = 64.;
    FlowMesh mesh( MPI_COMM_SELF, { 0., 0. }, { 6 * h, 6 * h }, { 6, 6 },
                   { true, true }, 1, 0, { 6, 6 } );
    const auto eos =
        EOSType::load( HELIOSK_SOURCE_DIR "/data/feos/sn_pte.bin" );
    ConservedField state( "tin", mesh.localGrid() );
    ConservedField rhs( "matter_rates", mesh.localGrid() );
    finite_volume::FaceFlux<ConservedField> mass( mesh.localGrid() );
    Kokkos::deep_copy( mass.flux<0>().view(), 0. );
    Kokkos::deep_copy( mass.flux<1>().view(), 0. );
    radiation::Config cfg;
    cfg.enabled = true;
    // At (3,3) the gradient is (3,-4)/h, hence R=1 and lambda=3/10.
    cfg.gray_opacity = 5 / ( h * rho * center );
    bool advection = false, exhaust = false;
    Scalar active = 1;
    SECTION( "Oblique pressure force and work without face transport" ) {}
    SECTION( "Dilute material attenuates extinction and momentum exchange" )
    {
        cfg.vacuum_density = rho / 1.5;
        active = 0.5;
    }
    SECTION( "Work cannot exhaust a band or leave an unscaled impulse" )
    {
        exhaust = true;
    }
    SECTION( "The upwind enthalpy includes the local Eddington factor" )
    {
        advection = true;
    }
    SECTION( "A single outflow face cannot overdraw its donor" )
    {
        advection = exhaust = true;
    }
    // Isolate pressure work with closed faces, or enthalpy transport
    // with one prescribed mass flux and no material work.
    const Scalar vx = advection ? 0. : -speed, vy = -0.5 * vx;
    fillTransportTin( state, eos, rho, 1.e5, vx, vy );
    if ( advection )
        Kokkos::deep_copy( Kokkos::subview( mass.flux<0>().view(), 0, 4, 3,
                                            static_cast<int>( C::rho ) ),
                           rho * speed );
    radiation::Transport light( cfg );
    light.regrid( mesh, state, eos );
    const auto band = light.groups().front().view();
    auto e = Kokkos::create_mirror_view( band );
    for ( int i = 1; i <= 6; ++i )
        for ( int j = 1; j <= 6; ++j )
            e( 0, i, j, 0 ) = center + 3 * ( i - 3 ) - 4 * ( j - 3 );
    Kokkos::deep_copy( band, e );
    const Scalar dt = ( exhaust ? 64. : 0.125 ) * h / speed;
    Scalar work = 0., transferred = 0.;
    for ( int stage = 1; stage <= 3; ++stage )
    {
        CAPTURE( stage );
        // A nonzero hydro rate must survive the additive radiation source.
        Kokkos::deep_copy( rhs.view(), 1. );
        light.stage( state, rhs, mass, mesh, eos, stage, dt );
        const auto r = Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(),
                                                            rhs.view() );
        const Scalar fx = r( 0, 3, 3, C::rhou ) - 1;
        const Scalar fy = r( 0, 3, 3, C::rhou + 1 ) - 1;
        const Scalar power = r( 0, 3, 3, C::E ) - 1;
        CHECK( r( 0, 3, 3, C::rho ) == 1. );
        CHECK( power == Catch::Approx( vx * fx + vy * fy )
                            .epsilon( 1.e-11 )
                            .margin( 1.e-11 * speed / h ) );
        if ( stage == 1 )
        {
            // The same participation multiplies the Rosseland extinction
            // (R changes from 1 to 2) and the force applied to matter.
            const Scalar lambda = active == 1 ? 0.3 : 0.25;
            const Scalar coefficient = exhaust && !advection
                                           ? center * h / ( dt * 5 * speed )
                                           : active * lambda;
            CHECK( fx ==
                   Catch::Approx( -3 * coefficient / h ).epsilon( 1.e-12 ) );
            CHECK( fy ==
                   Catch::Approx( 4 * coefficient / h ).epsilon( 1.e-12 ) );
            CHECK( dt * power <= center );
        }
        work += dt * power * ( stage == 3 ? 2. / 3 : 1. / 6 );
        if ( advection )
        {
            // Only two cells change. The right neighbour gains exactly
            // what the donor loses, changing the next stage's gradient.
            const Scalar donor = center - transferred;
            Scalar loss = donor;
            if ( !exhaust )
            {
                const Scalar ratio = std::hypot( 3 + transferred / 2, 4. ) /
                                     ( h * rho * cfg.gray_opacity * donor );
                const Scalar lambda =
                    ( 2 + ratio ) / ( 6 + 3 * ratio + ratio * ratio );
                const Scalar beta =
                    0.5 * ( 3 - lambda - std::pow( lambda * ratio, 2 ) );
                loss = dt * speed * beta * donor / h;
            }
            const Scalar weight = stage == 1 ? 1. : stage == 2 ? 0.25 : 2. / 3;
            transferred = weight * ( transferred + loss );
        }
        Kokkos::deep_copy( e, band );
        if ( stage < 3 )
            CHECK( e( 0, 3, 3, 0 ) == center );
    }
    CHECK( e( 0, 3, 3, 0 ) + work + transferred ==
           Catch::Approx( center ).epsilon( 1.e-12 ) );
    if ( advection )
        CHECK( e( 0, 4, 3, 0 ) ==
               Catch::Approx( center + 3 + transferred ).epsilon( 1.e-12 ) );
    for ( int i = 1; i <= 6; ++i )
        for ( int j = 1; j <= 6; ++j )
            CHECK( e( 0, i, j, 0 ) >= 0. );
    CHECK( light.escapedEnergy() == 0. );
}

//---------------------------------------------------------------------------//
TEST_CASE( "Radiation enthalpy crosses coarse-fine faces and open ends",
           "[radiation][ssprk3][amr][mpi][axisymmetric]" )
{
    using C = ModelType::ConservedIndex;
    using Flag = Cabana::Grid::RefineFlag;
    constexpr Scalar h = 1.e-6, rho = 100., speed = 1000., energy = 12.;
    const auto eos =
        EOSType::load( HELIOSK_SOURCE_DIR "/data/feos/sn_pte.bin" );
    bool open = false;
    SECTION( "Opposing fine streams with zero net coarse mass flux" ) {}
    SECTION( "Axial escape from a cylinder without incident photons" )
    {
        open = true;
    }
    FlowMesh mesh( MPI_COMM_WORLD, { 0., 0. }, { 8 * h, 8 * h }, { 8, 8 },
                   { !open, !open }, 1, 1, { 4, 4 }, { true, true },
                   Cabana::Grid::AdaptiveBlockOrder::Morton, open );
    std::vector<Flag> flags( mesh.numLocalBlocks(), Flag::Keep );
    for ( int b = 0; b < mesh.numLocalBlocks(); ++b )
        if ( mesh.globalGrid()->localLeaf( b ).coord[0] == 1 )
            flags[b] = Flag::Refine;
    REQUIRE( mesh.adapt( flags, 0 ) );
    ConservedField state( "tin", mesh.localGrid() );
    ConservedField rhs( "matter_rates", mesh.localGrid() );
    fillTransportTin( state, eos, rho, 1.e5, open ? speed : 0., 0. );
    finite_volume::FaceFlux<ConservedField> mass( mesh.localGrid() );
    Kokkos::deep_copy( mass.flux<1>().view(), 0. );
    auto f = Kokkos::create_mirror_view( mass.flux<0>().view() );
    Kokkos::deep_copy( f, 0. );
    radiation::Config cfg;
    cfg.enabled = true;
    cfg.gray_opacity = 0.;
    radiation::Transport light( cfg );
    light.regrid( mesh, state, eos );
    const auto band = light.groups().front().view();
    auto e = Kokkos::create_mirror_view( band );
    for ( int b = 0; b < mesh.numLocalBlocks(); ++b )
    {
        const auto leaf = mesh.globalGrid()->localLeaf( b );
        for ( int j = 1; j <= 4; ++j )
        {
            for ( int i = 1; i <= 4; ++i )
                e( b, i, j, 0 ) = open || !leaf.level ? energy : 0.;
            if ( open )
                for ( int i = 1; i <= 5; ++i )
                    f( b, i, j, C::rho ) = rho * speed;
            else if ( leaf.level == 1 && leaf.coord[0] == 2 )
                f( b, 1, j, C::rho ) = ( j % 2 ? 1 : -1 ) * rho * speed;
        }
    }
    Kokkos::deep_copy( band, e );
    Kokkos::deep_copy( mass.flux<0>().view(), f );
    mass.synchronize();
    const Scalar dt = ( open ? 0.125 : 4. ) * h / speed;
    const Scalar area = physics::pi * 8 * h * 8 * h;
    const Scalar initial = energy * ( open ? area * 8 * h : 32 * h * h );
    const Scalar escape = open ? dt * area * speed * ( 4. / 3 ) * energy : 0.;
    for ( int stage = 1; stage <= 3; ++stage )
    {
        Kokkos::deep_copy( rhs.view(), 0. );
        light.stage( state, rhs, mass, mesh, eos, stage, dt );
        // The outflow plateau remains uniform through all three stages.
        const Scalar weight = stage < 3 ? stage / 6. : 1.;
        CHECK( light.advectedEnergy() ==
               Catch::Approx( weight * escape ).epsilon( 1.e-12 ) );
    }
    CHECK( light.escapedEnergy() == light.advectedEnergy() );
    CHECK( light.storedEnergy() + light.escapedEnergy() ==
           Catch::Approx( initial ).epsilon( 1.e-12 ) );
    if ( !open )
    {
        Kokkos::deep_copy( e, band );
        Scalar received = 0.;
        for ( int b = 0; b < mesh.numLocalBlocks(); ++b )
            if ( mesh.globalGrid()->localLeaf( b ).level == 1 )
                for ( int i = 1; i <= 4; ++i )
                    for ( int j = 1; j <= 4; ++j )
                    {
                        CHECK( e( b, i, j, 0 ) >= 0. );
                        received += e( b, i, j, 0 ) * h * h / 4;
                    }
        MPI_Allreduce( MPI_IN_PLACE, &received, 1, MPI_DOUBLE, MPI_SUM,
                       MPI_COMM_WORLD );
        // Each forward Euler stage empties the last coarse column.
        // Reverse subfaces have dark donors. The final SSPRK3 blend
        // transfers two thirds of that column despite zero net mass flux.
        CHECK( received ==
               Catch::Approx( ( 2. / 3 ) * initial / 4 ).epsilon( 1.e-12 ) );
    }
}

//---------------------------------------------------------------------------//
TEST_CASE( "All tin bands exchange energy at one final FEOS temperature",
           "[radiation][multigroup][lte]" )
{
    using C = ModelType::ConservedIndex;
    constexpr int count = 8;
    constexpr Scalar rho = 0.01, cold = 2.e5, hot = 2.6e5;
    const auto eos =
        EOSType::load( HELIOSK_SOURCE_DIR "/data/feos/sn_pte.bin" );
    radiation::Config cfg;
    cfg.enabled = true;
    cfg.opacity_table = HELIOSK_SOURCE_DIR "/data/opacity/sn8.bin";
    const radiation::OpacityTable opacity( cfg.opacity_table );
    Kokkos::View<Scalar* [2]> bands( "band_equilibrium", count );
    Kokkos::parallel_for(
        "tin_band_equilibrium", count, KOKKOS_LAMBDA( int g ) {
            bands( g, 0 ) = opacity.at( g, rho, cold ).absorption;
            bands( g, 1 ) = opacity.planck( g, hot ).energy;
        } );
    const auto group =
        Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(), bands );
    Scalar sum = 0., minimum = group( 0, 0 );
    for ( int g = 0; g < count; ++g )
    {
        REQUIRE( group( g, 0 ) > 0. );
        sum += group( g, 0 );
        minimum = std::min( minimum, group( g, 0 ) );
    }
    const Scalar dt = count / ( physics::light_speed * rho * sum );
    const Scalar h = 1 / ( rho * minimum );
    FlowMesh mesh( MPI_COMM_SELF, { 0., 0. }, { 4 * h, 4 * h }, { 4, 4 },
                   { true, true }, 1, 0, { 4, 4 } );
    ConservedField state( "closed_tin", mesh.localGrid() );
    fillTransportTin( state, eos, rho, cold, 0., 0. );
    radiation::Transport light( cfg );
    light.regrid( mesh, state, eos );
    const Scalar initial = light.storedEnergy();
    const Scalar internal = rho * EOSType::specificEnergy( rho, cold, eos );
    const Scalar gain =
        rho * EOSType::specificEnergy( rho, hot, eos ) - internal;
    REQUIRE( gain > 0. );

    // A spatially uniform LTE spectrum is stationary under the full solve.
    light.advance( state, mesh, eos, dt );
    auto matter = Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(),
                                                       state.view() );
    CHECK( std::abs( matter( 0, 1, 1, C::E ) - internal ) < 1.e-10 * gain );
    CHECK( light.storedEnergy() == Catch::Approx( initial ).epsilon( 1.e-10 ) );

    // The LTE sweep ended at the high-frequency end. A fresh transport
    // starts at the low-frequency end. Give both the same matter state
    // and spectrum to expose any sequential heating of the next band.
    ConservedField replica( "ascending_tin", mesh.localGrid() );
    Kokkos::deep_copy( replica.view(), state.view() );
    radiation::Transport ascending( cfg );
    ascending.regrid( mesh, replica, eos );

    // Manufacture the exact nonlinear endpoint with no spatial flux.
    // E_g* = B_g(T_hot) + gain/N leaves each band out of equilibrium.
    // Its backward Euler loss dt c rho k_g (E_g* - B_g(T_hot)) is
    // gain k_g/sum(k). All eight losses together heat the tin to T_hot.
    for ( int g = 0; g < count; ++g )
    {
        Kokkos::deep_copy( light.groups()[g].view(),
                           group( g, 1 ) + gain / count +
                               gain * group( g, 0 ) / sum );
        Kokkos::deep_copy( ascending.groups()[g].view(),
                           light.groups()[g].view() );
    }
    light.advance( state, mesh, eos, dt );
    ascending.advance( replica, mesh, eos, dt );
    Kokkos::deep_copy( matter, state.view() );
    const auto other = Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(),
                                                            replica.view() );
    CHECK( matter( 0, 1, 1, C::E ) ==
           Catch::Approx( other( 0, 1, 1, C::E ) ).epsilon( 1.e-12 ) );
    const Scalar received = matter( 0, 1, 1, C::E ) - internal;
    // An additive offset of the material energy datum must not enter
    // either the caloric convergence scale or the exchange balance.
    const Scalar caloric = rho * hot * EOSType::heatCapacity( rho, hot, eos );
    CHECK( std::abs( received - gain ) <= 1.e-7 * caloric );
    CHECK( EOSType::temperature( rho, matter( 0, 1, 1, C::E ), eos ) ==
           Catch::Approx( hot ).epsilon( 1.e-7 ) );
    Scalar lost = 0.;
    for ( int g = 0; g < count; ++g )
    {
        CAPTURE( g );
        const auto e = Kokkos::create_mirror_view_and_copy(
            Kokkos::HostSpace(), light.groups()[g].view() );
        const auto alternate = Kokkos::create_mirror_view_and_copy(
            Kokkos::HostSpace(), ascending.groups()[g].view() );
        CHECK( e( 0, 1, 1, 0 ) ==
               Catch::Approx( alternate( 0, 1, 1, 0 ) ).epsilon( 1.e-12 ) );
        const Scalar expected = group( g, 1 ) + gain / count;
        CHECK( e( 0, 1, 1, 0 ) == Catch::Approx( expected ).epsilon( 1.e-6 ) );
        lost += expected + gain * group( g, 0 ) / sum - e( 0, 1, 1, 0 );
    }
    CHECK( lost == Catch::Approx( received ).epsilon( 1.e-11 ) );
    CHECK( light.escapedEnergy() == 0. );
}

//---------------------------------------------------------------------------//
TEST_CASE(
    "A failed spectral solve cannot commit earlier bands or heat the tin",
    "[radiation][multigroup][positivity]" )
{
    using C = ModelType::ConservedIndex;
    const auto eos =
        EOSType::load( HELIOSK_SOURCE_DIR "/data/feos/sn_pte.bin" );
    FlowMesh mesh( MPI_COMM_WORLD, { 0., 0. }, { 1.6e-5, 1.6e-5 }, { 16, 16 },
                   { false, false }, 1, 0, { 4, 4 } );
    ConservedField state( "tin", mesh.localGrid() );
    fillTransportTin( state, eos, 100., 1.e5, 0., 0. );
    radiation::Config cfg;
    cfg.enabled = true;
    cfg.opacity_table = HELIOSK_SOURCE_DIR "/data/opacity/sn8.bin";
    radiation::Transport transport( cfg );
    transport.regrid( mesh, state, eos );
    const Scalar stored = transport.storedEnergy();
    auto host = Kokkos::create_mirror( state.view() );
    Kokkos::deep_copy( host, state.view() );
    const Scalar initial = mesh.numLocalBlocks() ? host( 0, 1, 1, C::E ) : 0.;
    // The first group has a nonzero source. The final group must abort
    // the entire exchange before the new spectrum becomes observable.
    const auto first = transport.groups().front().view();
    Kokkos::deep_copy( first, 0. );
    Kokkos::deep_copy( transport.groups().back().view(), -1. );
    REQUIRE_THROWS_AS( transport.advance( state, mesh, eos, 1.e-12 ),
                       std::runtime_error );
    Kokkos::deep_copy( host, state.view() );
    const auto photons =
        Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(), first );
    if ( mesh.numLocalBlocks() )
    {
        CHECK( host( 0, 1, 1, C::E ) == initial );
        CHECK( photons( 0, 1, 1, 0 ) == 0. );
    }
    CHECK( transport.storedEnergy() == stored );
    CHECK( transport.escapedEnergy() == 0. );
}

//---------------------------------------------------------------------------//
TEST_CASE( "Cold transparent bands escape continuously at zero opacity",
           "[radiation][fld][lte]" )
{
    using C = ModelType::ConservedIndex;
    const auto eos =
        EOSType::load( HELIOSK_SOURCE_DIR "/data/feos/sn_pte.bin" );
    constexpr Scalar h = 1.25e-6, rho = 6900.;
    FlowMesh mesh( MPI_COMM_SELF, { 0., 0. }, { 16 * h, 16 * h }, { 16, 16 },
                   { false, false }, 1, 0, { 8, 8 } );
    ConservedField state( "liquid_tin", mesh.localGrid() );
    auto u = Kokkos::create_mirror_view( state.view() );
    Kokkos::deep_copy( u, 0. );
    const Scalar thermal = rho * EOSType::specificEnergy( rho, 505., eos );
    for ( int b = 0; b < mesh.numLocalBlocks(); ++b )
        for ( int i = 1; i <= 8; ++i )
            for ( int j = 1; j <= 8; ++j )
            {
                u( b, i, j, C::rho ) = rho;
                u( b, i, j, C::E ) = thermal;
            }
    Scalar escaped = 0;
    for ( Scalar opacity : { 0., 1.e-45 } )
    {
        CAPTURE( opacity );
        Kokkos::deep_copy( state.view(), u );
        radiation::Config cfg;
        cfg.enabled = true;
        cfg.gray_opacity = opacity;
        radiation::Transport transport( cfg );
        transport.regrid( mesh, state, eos );
        const Scalar initial = transport.storedEnergy();
        transport.advance( state, mesh, eos, 5.e-11 );
        REQUIRE( transport.escapedEnergy() > 0 );
        REQUIRE( transport.storedEnergy() > 0 );
        CHECK( transport.storedEnergy() + transport.escapedEnergy() ==
               Catch::Approx( initial ).epsilon( 1.e-9 ) );
        if ( opacity == 0 )
            escaped = transport.escapedEnergy();
        else
            CHECK( transport.escapedEnergy() ==
                   Catch::Approx( escaped ).epsilon( 1.e-10 ) );
    }
}

//---------------------------------------------------------------------------//
TEST_CASE( "A subnormal Wien tail escapes through two vacuum faces per cell",
           "[radiation][fld][vacuum]" )
{
    const auto eos =
        EOSType::load( HELIOSK_SOURCE_DIR "/data/feos/sn_pte.bin" );
    constexpr Scalar h = 1.25e-6;
    FlowMesh mesh( MPI_COMM_SELF, { 0., 0. }, { 2 * h, 2 * h }, { 2, 2 },
                   { false, false }, 1, 0, { 2, 2 } );
    ConservedField state( "transparent_tin", mesh.localGrid() );
    fillTransportTin( state, eos, 1.e-5, 2000., 0., 0. );
    radiation::Config cfg;
    cfg.enabled = true;
    cfg.vacuum_density = 1.e-4;
    radiation::Transport radiation( cfg );
    radiation.regrid( mesh, state, eos );
    const auto photons = radiation.groups().front().view();
    constexpr Scalar quantum = std::numeric_limits<Scalar>::denorm_min();
    Kokkos::deep_copy( photons, 65536 * quantum );

    // Each cell loses c E/2 at two walls. With c dt/h = 2 the uniform
    // backward Euler solution retains one third of the incident field.
    // Only the final stored energy rounds to an integer number of quanta.
    radiation.advance( state, mesh, eos, 2 * h / physics::light_speed );
    const auto e =
        Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(), photons );
    for ( int i = 1; i <= 2; ++i )
        for ( int j = 1; j <= 2; ++j )
            CHECK( e( 0, i, j, 0 ) == 21845 * quantum );
}

//---------------------------------------------------------------------------//
TEST_CASE( "A transparent cylinder preserves a Wien tail across fine subfaces",
           "[radiation][amr][axisymmetric][vacuum][mpi]" )
{
    constexpr Scalar h = 2.5e-6;
    FlowMesh mesh( MPI_COMM_WORLD, { 0., 0. }, { 16 * h, 8 * h }, { 16, 8 },
                   { true, false }, 1, 1, { 4, 4 }, { true, true },
                   Cabana::Grid::AdaptiveBlockOrder::Morton, true );
    using Flag = Cabana::Grid::RefineFlag;
    std::vector<Flag> flags( mesh.numLocalBlocks(), Flag::Keep );
    for ( int b = 0; b < mesh.numLocalBlocks(); ++b )
    {
        const auto& leaf = mesh.globalGrid()->localLeaf( b );
        if ( leaf.coord[0] == 0 && leaf.coord[1] == 0 )
            flags[b] = Flag::Refine;
    }
    REQUIRE( mesh.adapt( flags, 0 ) );
    const auto eos =
        EOSType::load( HELIOSK_SOURCE_DIR "/data/feos/sn_pte.bin" );
    ConservedField state( "transparent_tin", mesh.localGrid() );
    fillTransportTin( state, eos, 1.e-5, 2000., 0., 0. );
    radiation::Config cfg;
    cfg.enabled = true;
    cfg.vacuum_density = 1.e-4;
    cfg.opacity_table = HELIOSK_SOURCE_DIR "/data/opacity/sn8.bin";
    radiation::Transport radiation( cfg );
    radiation.regrid( mesh, state, eos );
    for ( const auto& band : radiation.groups() )
        Kokkos::deep_copy( band.view(), 0. );
    // A bright band keeps the current iteration active in the dim band.
    // Multiplying its physical current by a subface area before scaling
    // can round the entire exchange to zero on just one side of the face.
    constexpr Scalar incident = 1.e-308;
    const auto photons = radiation.groups().back().view();
    Kokkos::deep_copy( radiation.groups().front().view(), 1. );
    Kokkos::deep_copy( photons, incident );
    radiation.advance( state, mesh, eos, 8 * h / physics::light_speed );

    // In a flat vacuum the converged energy is spatially uniform. The
    // cylindrical surface loses c E/2. With c dt = R this consumes half
    // of the initial energy. Divide by the incident field before integrating.
    const auto e =
        Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(), photons );
    Scalar balance = 0, error = 0;
    for ( int b = 0; b < mesh.numLocalBlocks(); ++b )
    {
        const auto& leaf = mesh.globalGrid()->localLeaf( b );
        const Scalar dx = std::ldexp( 1., -leaf.level );
        for ( int i = 1; i <= 4; ++i )
            for ( int j = 1; j <= 4; ++j )
            {
                const Scalar value = e( b, i, j, 0 ) / incident;
                const Scalar outer = ( 4 * leaf.coord[1] + j ) * dx;
                const Scalar volume = dx * dx * ( 2 * outer - dx );
                const Scalar escape = outer == 8 ? 64 * dx : 0;
                balance += ( volume + escape ) * value;
                error = std::max( error, std::abs( value - 0.5 ) );
            }
    }
    MPI_Allreduce( MPI_IN_PLACE, &balance, 1, MPI_DOUBLE, MPI_SUM,
                   MPI_COMM_WORLD );
    CHECK( balance == Catch::Approx( 16 * 8 * 8 ).epsilon( 1.e-11 ) );
    CHECK( error < 1.e-7 );
}

//---------------------------------------------------------------------------//
TEST_CASE( "Photon ramps and fronts respect free streaming in vacuum",
           "[radiation][fld][vacuum]" )
{
    using C = ModelType::ConservedIndex;
    const auto eos =
        EOSType::load( HELIOSK_SOURCE_DIR "/data/feos/sn_pte.bin" );
    constexpr Scalar h = 1.25e-6, rho = 1.e-5;
    FlowMesh mesh( MPI_COMM_SELF, { 0., 0. }, { 18 * h, 18 * h }, { 18, 18 },
                   { true, true }, 1, 0, { 6, 6 } );
    ConservedField state( "transparent_tin", mesh.localGrid() );
    auto u = Kokkos::create_mirror_view( state.view() );
    Kokkos::deep_copy( u, 0. );
    const Scalar thermal = rho * EOSType::specificEnergy( rho, 2000., eos );
    for ( int b = 0; b < mesh.numLocalBlocks(); ++b )
        for ( int i = 1; i <= 6; ++i )
            for ( int j = 1; j <= 6; ++j )
            {
                u( b, i, j, C::rho ) = rho;
                u( b, i, j, C::E ) = thermal;
            }
    Kokkos::deep_copy( state.view(), u );
    radiation::Config cfg;
    cfg.enabled = true;
    cfg.vacuum_density = 1.e-4;
    radiation::Transport radiation( cfg );
    radiation.regrid( mesh, state, eos );
    const auto photons = radiation.groups().front().view();
    auto e = Kokkos::create_mirror_view( photons );
    for ( Scalar slope : { 0.01, 0.005 } )
    {
        CAPTURE( slope );
        constexpr Scalar dt = 1.e-6 * h / physics::light_speed;
        // Periodic mirror ramps cross block seams. The middle face and its
        // mirror carry equal and opposite power. Infer that flux from the
        // three brighter cells of each period.
        for ( int b = 0; b < mesh.numLocalBlocks(); ++b )
            for ( int i = 1; i <= 6; ++i )
                for ( int j = 1; j <= 6; ++j )
                    e( b, i, j, 0 ) =
                        1 + slope * ( 1 - std::min( i - 1, 7 - i ) );
        Kokkos::deep_copy( photons, e );
        radiation.advance( state, mesh, eos, dt );
        Kokkos::deep_copy( e, photons );
        const Scalar loss =
            3 + slope - e( 0, 1, 1, 0 ) - e( 0, 2, 1, 0 ) - e( 0, 6, 1, 0 );
        const Scalar flux = loss * h / ( 2 * dt );
        CHECK( flux == Catch::Approx( physics::light_speed * ( 1 - slope / 2 ) )
                           .epsilon( 2.e-5 ) );
        CHECK( radiation.storedEnergy() ==
               Catch::Approx( 18 * 18 * h * h * ( 1 - slope / 2 ) )
                   .epsilon( 1.e-11 ) );
        CHECK( radiation.escapedEnergy() == 0 );
    }

    // Scaling all photon energies must not change the angular LP limiter.
    // In a Wien tail the sum of squared derivatives underflows even when
    // the transverse gradient is well resolved.
    std::array<Scalar, 36> reference{};
    for ( Scalar amplitude : { 1., 1.e-193 } )
    {
        for ( int b = 0; b < mesh.numLocalBlocks(); ++b )
            for ( int i = 1; i <= 6; ++i )
                for ( int j = 1; j <= 6; ++j )
                    e( b, i, j, 0 ) = amplitude * ( 1 + 0.01 * i + 0.03 * j );
        Kokkos::deep_copy( photons, e );
        radiation.advance( state, mesh, eos, 0.1 * h / physics::light_speed );
        Kokkos::deep_copy( e, photons );
        for ( int i = 1; i <= 6; ++i )
            for ( int j = 1; j <= 6; ++j )
            {
                auto& value = reference[( i - 1 ) * 6 + j - 1];
                if ( amplitude == 1 )
                    value = e( 0, i, j, 0 );
                else
                    CHECK( e( 0, i, j, 0 ) / amplitude ==
                           Catch::Approx( value ).epsilon( 1.e-10 ) );
            }
    }

    // A finite step carries energy into a dark plateau. Use symmetry
    // about cell 1, then integrate the photon balance outwards to recover
    // all three independent face fluxes normalized by c.
    for ( int b = 0; b < mesh.numLocalBlocks(); ++b )
        for ( int i = 1; i <= 6; ++i )
            for ( int j = 1; j <= 6; ++j )
                e( b, i, j, 0 ) = i <= 2 || i == 6 ? 1. : 0.;
    Kokkos::deep_copy( photons, e );
    radiation.advance( state, mesh, eos, h / physics::light_speed );
    Kokkos::deep_copy( e, photons );
    Scalar flux = 0.;
    for ( int i = 1; i <= 3; ++i )
    {
        CAPTURE( i );
        const Scalar left = e( 0, i, 1, 0 ), right = e( 0, i + 1, 1, 0 );
        flux += ( ( i <= 2 ? 1. : 0. ) - left ) * ( i == 1 ? 0.5 : 1. );
        CHECK( right > 0. );
        CHECK( flux > 0. );
        CHECK( flux <= 0.5 * ( left + right ) + 1.e-10 );
    }
    CHECK( radiation.storedEnergy() ==
           Catch::Approx( 18 * 18 * h * h / 2 ).epsilon( 1.e-10 ) );
    CHECK( radiation.escapedEnergy() == 0 );
}

//---------------------------------------------------------------------------//
TEST_CASE( "Alternating vacuum rows exchange photons at fixed total energy",
           "[radiation][fld][vacuum]" )
{
    const auto eos =
        EOSType::load( HELIOSK_SOURCE_DIR "/data/feos/sn_pte.bin" );
    constexpr Scalar h = 1.25e-6;
    Scalar courant = 1.e-6, amplitude = 0.125;
    SECTION( "Resolved energy difference" ) {}
    SECTION( "A finite face current survives a sub-ulp energy difference" )
    {
        courant = 2000;
        amplitude = 0x1p-22;
        // The backward-Euler jump is below an ulp of the mean. Dropping
        // it would leave a resolved local imbalance across every row.
        const Scalar final_amplitude =
            amplitude / ( 1 + 2 * courant / amplitude );
        const auto left = math::twoSum( 1, final_amplitude );
        const auto right = math::twoSum( 1, -final_amplitude );
        REQUIRE( left.first == right.first );
        CHECK( amplitude / ( 1 + 4 * courant ) > 2.e-13 );
        const Scalar current =
            courant * ( left.second - right.second ) / ( 2 * amplitude );
        CHECK( 2 * current ==
               Catch::Approx( amplitude - final_amplitude ).epsilon( 1.e-14 ) );
    }
    FlowMesh mesh( MPI_COMM_SELF, { 0., 0. }, { 8 * h, 8 * h }, { 8, 8 },
                   { true, true }, 1, 0, { 4, 4 } );
    ConservedField state( "transparent_tin", mesh.localGrid() );
    fillTransportTin( state, eos, 1.e-5, 2000., 0., 0. );
    radiation::Config cfg;
    cfg.enabled = true;
    cfg.vacuum_density = 1.e-4;
    cfg.cuda_graph = false;
    radiation::Transport transport( cfg );
    transport.regrid( mesh, state, eos );
    const auto photons = transport.groups().front().view();
    auto e = Kokkos::create_mirror_view( photons );
    for ( int b = 0; b < mesh.numLocalBlocks(); ++b )
        for ( int i = 1; i <= 4; ++i )
            for ( int j = 1; j <= 4; ++j )
                e( b, i, j, 0 ) = 1 + ( j % 2 ? amplitude : -amplitude );
    Kokkos::deep_copy( photons, e );
    transport.advance( state, mesh, eos, courant * h / physics::light_speed );
    Kokkos::deep_copy( e, photons );

    // The two y faces each have frozen resistance 2 A. Backward Euler
    // gives A - A' = 2 (c dt / h) A' / A, while the x faces carry no flux.
    const Scalar exchanged = 2 * courant / ( 1 + 2 * courant / amplitude );
    CHECK( 1 + amplitude - e( 0, 1, 1, 0 ) ==
           Catch::Approx( exchanged ).epsilon( 2.e-5 ) );
    CHECK( e( 0, 1, 2, 0 ) - ( 1 - amplitude ) ==
           Catch::Approx( exchanged ).epsilon( 2.e-5 ) );
    if ( courant > 1 )
        for ( int b = 0; b < mesh.numLocalBlocks(); ++b )
            for ( int i = 1; i <= 4; ++i )
                for ( int j = 1; j <= 4; ++j )
                    CHECK( e( b, i, j, 0 ) ==
                           Catch::Approx( 1 ).epsilon( 2.e-12 ) );
    CHECK( transport.storedEnergy() ==
           Catch::Approx( 64 * h * h ).epsilon( 1.e-11 ) );
}

//---------------------------------------------------------------------------//
TEST_CASE(
    "Implicit heat fronts respect saturation across initially cold faces",
    "[radiation][conduction][saturation][amr]" )
{
    using C = ModelType::ConservedIndex;
    constexpr Scalar h = 1.25e-6, rho = 1.e-3, dt = 1.e-11;
    const auto eos =
        EOSType::load( HELIOSK_SOURCE_DIR "/data/feos/sn_pte.bin" );
    const Scalar hot = rho * EOSType::specificEnergy( rho, 1.e5, eos );
    const Scalar cold = rho * EOSType::specificEnergy( rho, 1.e4, eos );
    radiation::Config cfg;
    cfg.conduction = true;
    cfg.flux_limit = 0.1;
    radiation::Transport heat( cfg );
    auto saturation = [&]( Scalar t )
    {
        const Scalar kt = physics::boltzmann * t;
        const Scalar ne = rho * EOSType::meanCharge( rho, t, eos ) /
                          ( physics::tin_atomic_weight * physics::atomic_mass );
        return cfg.flux_limit * ne * kt *
               std::sqrt( kt / physics::electron_mass );
    };
    SECTION( "Periodic mirror symmetry" )
    {
        FlowMesh mesh( MPI_COMM_SELF, { 0., 0. }, { 6 * h, 6 * h }, { 6, 6 },
                       { true, true }, 1, 0, { 6, 6 } );
        ConservedField state( "thermal_front", mesh.localGrid() );
        auto u = Kokkos::create_mirror_view( state.view() );
        Kokkos::deep_copy( u, 0. );
        for ( int i = 1; i <= 6; ++i )
            for ( int j = 1; j <= 6; ++j )
            {
                u( 0, i, j, C::rho ) = rho;
                u( 0, i, j, C::E ) = i == 1 || i == 6 ? hot : cold;
            }
        Kokkos::deep_copy( state.view(), u );
        heat.advance( state, mesh, eos, dt );
        Kokkos::deep_copy( u, state.view() );
        const auto energy = [&]( int i ) { return u( 0, i, 1, C::E ); };
        const auto sat = [&]( int i )
        { return saturation( EOSType::temperature( rho, energy( i ), eos ) ); };
        // The center plane carries zero heat by symmetry. The energy gained by
        // cell 3 measures the flux on its initially isothermal left face.
        const Scalar flux = ( energy( 3 ) - cold ) * h / dt;
        REQUIRE( flux > 0 );
        CHECK( flux <= saturation( 1.e4 ) * ( 1 + 1.e-10 ) );
        CHECK( flux <= 0.5 * ( sat( 2 ) + sat( 3 ) ) * ( 1 + 1.e-10 ) );
        CHECK( ( hot - energy( 1 ) ) * h / dt <=
               0.5 * ( sat( 1 ) + sat( 2 ) ) * ( 1 + 1.e-10 ) );
        CHECK( energy( 1 ) + energy( 2 ) + energy( 3 ) ==
               Catch::Approx( hot + 2 * cold ).epsilon( 1.e-12 ) );
    }

    SECTION( "Adiabatic slab across a coarse-fine interface" )
    {
        using Flag = Cabana::Grid::RefineFlag;
        FlowMesh mesh( MPI_COMM_WORLD, { 0., 0. }, { 8 * h, 8 * h }, { 8, 8 },
                       { false, false }, 1, 1, { 4, 4 } );
        std::vector<Flag> flags( mesh.numLocalBlocks(), Flag::Keep );
        for ( int b = 0; b < mesh.numLocalBlocks(); ++b )
            if ( mesh.globalGrid()->localLeaf( b ).coord[0] == 1 )
                flags[b] = Flag::Refine;
        REQUIRE( mesh.adapt( flags, 0 ) );
        ConservedField state( "thermal_front", mesh.localGrid() );
        auto u = Kokkos::create_mirror_view( state.view() );
        Kokkos::deep_copy( u, 0. );
        // Keep both cells touching the refinement boundary initially cold.
        for ( int b = 0; b < mesh.numLocalBlocks(); ++b )
            for ( int i = 1; i <= 4; ++i )
                for ( int j = 1; j <= 4; ++j )
                {
                    u( b, i, j, C::rho ) = rho;
                    u( b, i, j, C::E ) =
                        mesh.globalGrid()->localLeaf( b ).level == 0 && i < 4
                            ? hot
                            : cold;
                }
        Kokkos::deep_copy( state.view(), u );
        const auto before = conservedVolumeIntegral<ModelType>( mesh, state );
        heat.advance( state, mesh, eos, dt );
        const auto after = conservedVolumeIntegral<ModelType>( mesh, state );
        CHECK( after[C::E] == Catch::Approx( before[C::E] ).epsilon( 1.e-12 ) );

        // The total energy gained on the fine side crosses this one face.
        Kokkos::deep_copy( u, state.view() );
        Scalar gain = 0.;
        for ( int b = 0; b < mesh.numLocalBlocks(); ++b )
            if ( mesh.globalGrid()->localLeaf( b ).level == 1 )
                for ( int i = 1; i <= 4; ++i )
                    for ( int j = 1; j <= 4; ++j )
                        gain += ( u( b, i, j, C::E ) - cold ) * h * h / 4;
        MPI_Allreduce( MPI_IN_PLACE, &gain, 1, MPI_DOUBLE, MPI_SUM,
                       MPI_COMM_WORLD );
        const Scalar flux = gain / ( dt * 8 * h );
        REQUIRE( flux > 0 );
        CHECK( flux <= saturation( 1.e4 ) * ( 1 + 1.e-10 ) );
    }
}

//---------------------------------------------------------------------------//
TEST_CASE(
    "Implicit diffusion, Marshak escape and regrid conserve annular energy",
    "[radiation][amr][axisymmetric]" )
{
    using Index = ModelType::ConservedIndex;
    using Flag = Cabana::Grid::RefineFlag;
    constexpr Scalar length = 1.6e-5, radius = 8.e-6;
    radiation::Config config;
    config.enabled = true;
    config.vacuum_density = 1.e-4;
    int depth = 1;
    SECTION( "Gray radiation" ) {}
    SECTION( "Twenty groups through two levels of refinement" )
    {
        config.opacity_table = HELIOSK_SOURCE_DIR "/data/opacity/sn20.bin";
        depth = 2;
    }
    FlowMesh mesh( MPI_COMM_WORLD, { 0, 0 }, { length, radius }, { 16, 8 },
                   { true, false }, 1, depth, { 4, 4 }, { true, true },
                   Cabana::Grid::AdaptiveBlockOrder::Morton, true );
    const auto eos =
        EOSType::load( HELIOSK_SOURCE_DIR "/data/feos/sn_pte.bin" );
    radiation::Transport radiation( config );
    const Scalar volume = physics::pi * radius * radius * length;
    Scalar initial = 0;
    for ( int step = 0; step <= 2 * depth; ++step )
    {
        CAPTURE( step );
        ConservedField state( "background", mesh.localGrid() );
        fillTransportTin( state, eos, 1.e-5, 505., 0., 0. );
        radiation.regrid( mesh, state, eos );
        const auto& groups = radiation.groups();
        if ( step == 0 )
        {
            const Scalar lte =
                radiation::radiation_constant * std::pow( 505., 4 ) * volume;
            REQUIRE( radiation.storedEnergy() ==
                     Catch::Approx( lte ).epsilon( 1.e-10 ) );
            // The vacuum leaves every group independent. Starting with
            // powers of two gives the same normalized equation in each band.
            for ( int g = 0; g < static_cast<int>( groups.size() ); ++g )
            {
                const Scalar energy = std::ldexp( 2., -g );
                Kokkos::deep_copy( groups[g].view(), energy );
                initial += volume * energy;
            }
        }
        else
        {
            const auto before =
                conservedVolumeIntegral<ModelType>( mesh, state );
            const Scalar escaped = radiation.escapedEnergy();
            radiation.advance( state, mesh, eos, 2.e-14 );
            const auto after =
                conservedVolumeIntegral<ModelType>( mesh, state );
            REQUIRE( after[Index::E] == before[Index::E] );
            REQUIRE( radiation.escapedEnergy() > escaped );
            REQUIRE( radiation.storedEnergy() > 0 );
            REQUIRE( radiation.storedEnergy() + radiation.escapedEnergy() ==
                     Catch::Approx( initial ).epsilon( 1.e-10 ) );

            // Total energy alone would not detect a permutation of the
            // frequency owners during refinement or coarsening.
            const auto first = Kokkos::create_mirror_view_and_copy(
                Kokkos::HostSpace(), groups.front().view() );
            Scalar error = 0;
            for ( int g = 1; g < static_cast<int>( groups.size() ); ++g )
            {
                const auto band = Kokkos::create_mirror_view_and_copy(
                    Kokkos::HostSpace(), groups[g].view() );
                for ( int b = 0; b < mesh.numLocalBlocks(); ++b )
                    for ( int i = 1; i <= 4; ++i )
                        for ( int j = 1; j <= 4; ++j )
                            error = std::max(
                                error,
                                std::abs( std::ldexp( band( b, i, j, 0 ), g ) -
                                          first( b, i, j, 0 ) ) );
            }
            CHECK( error < 1.e-10 );
        }
        if ( step == 2 * depth )
            break;
        std::vector<Flag> flags( mesh.numLocalBlocks(), Flag::Keep );
        for ( int b = 0; b < mesh.numLocalBlocks(); ++b )
        {
            const auto& leaf = mesh.globalGrid()->localLeaf( b );
            if ( step < depth && leaf.level == step && leaf.coord[0] == 0 )
                flags[b] = Flag::Refine;
            if ( step >= depth && leaf.level == 2 * depth - step )
                flags[b] = Flag::Derefine;
        }
        REQUIRE( mesh.adapt( flags, 0 ) );
    }
    CHECK( mesh.numGlobalBlocks() == 8 );
}

//---------------------------------------------------------------------------//
TEST_CASE( "Tin cylinder conserves heat and radiates through open boundaries",
           "[radiation][conduction][axisymmetric][amr][mpi]" )
{
    using C = ModelType::ConservedIndex;
    const auto eos =
        EOSType::load( HELIOSK_SOURCE_DIR "/data/feos/sn_pte.bin" );
    constexpr Scalar rho = 100., dt = 2.e-12;
    radiation::Config cfg;
    cfg.enabled = true;
    cfg.conduction = true;
    bool periodic = true;
    bool refine = false;
    auto axes = FlowMesh::defaultRefineDim();
    auto order = Cabana::Grid::AdaptiveBlockOrder::Morton;
    SECTION( "Gray radiation with an axial periodic seam" ) {}
    SECTION( "Multigroup radiation with open ends" )
    {
        periodic = false;
        cfg.opacity_table = HELIOSK_SOURCE_DIR "/data/opacity/sn8.bin";
    }
    SECTION( "Distributed spectra across refined Hilbert blocks" )
    {
        periodic = false;
        refine = true;
        order = Cabana::Grid::AdaptiveBlockOrder::Hilbert;
        cfg.opacity_table = HELIOSK_SOURCE_DIR "/data/opacity/sn8.bin";
    }
    SECTION( "Axial refinement with a periodic coarse-fine seam" )
    {
        refine = true;
        axes[1] = false;
        cfg.opacity_table = HELIOSK_SOURCE_DIR "/data/opacity/sn8.bin";
    }
    SECTION( "Radial refinement without axial refinement" )
    {
        refine = true;
        axes[0] = false;
        cfg.opacity_table = HELIOSK_SOURCE_DIR "/data/opacity/sn8.bin";
    }

    // Both distributions must represent the same leaf forest, including
    // periodic seams, subfaces and single-axis refinement.
    auto evolve = [&]( MPI_Comm comm, int max_level )
    {
        FlowMesh mesh( comm, { 0., 0. }, { 2.7e-5, 1.6e-5 }, { 18, 16 },
                       { periodic, false }, 1, max_level, { 6, 4 }, axes, order,
                       true );
        if ( refine )
        {
            using Flag = Cabana::Grid::RefineFlag;
            std::vector<Flag> flags( mesh.numLocalBlocks(), Flag::Keep );
            for ( int b = 0; b < mesh.numLocalBlocks(); ++b )
            {
                const auto coord = mesh.globalGrid()->localLeaf( b ).coord;
                if ( coord[0] == 0 && coord[1] == 1 )
                    flags[b] = Flag::Refine;
            }
            REQUIRE( mesh.adapt( flags, 0 ) );
            REQUIRE( mesh.numGlobalBlocks() ==
                     ( axes[0] && axes[1] ? 15 : 13 ) );
        }
        ConservedField state( "tin_cylinder", mesh.localGrid() );
        auto u = Kokkos::create_mirror_view( state.view() );
        Kokkos::deep_copy( u, 0. );
        for ( int b = 0; b < mesh.numLocalBlocks(); ++b )
        {
            const auto coord = mesh.globalGrid()->localLeaf( b ).coord;
            for ( int i = 1; i <= 6; ++i )
                for ( int j = 1; j <= 4; ++j )
                {
                    const Scalar t = 1.e5 + 3000 * ( 6 * coord[0] + i ) -
                                     2000 * ( 4 * coord[1] + j );
                    u( b, i, j, C::rho ) = rho;
                    u( b, i, j, C::E ) =
                        rho * EOSType::specificEnergy( rho, t, eos );
                }
        }
        Kokkos::deep_copy( state.view(), u );
        radiation::Transport transport( cfg );
        transport.regrid( mesh, state, eos );
        const auto before = conservedVolumeIntegral<ModelType>( mesh, state );
        const Scalar initial = before[C::E] + transport.storedEnergy();
        transport.advance( state, mesh, eos, dt );
        // Change the coefficients of the same hierarchy between solves.
        transport.advance( state, mesh, eos, 0.75 * dt );
        const auto after = conservedVolumeIntegral<ModelType>( mesh, state );
        CHECK( transport.escapedEnergy() > 0 );
        CHECK( after[C::E] + transport.storedEnergy() +
                   transport.escapedEnergy() ==
               Catch::Approx( initial ).epsilon( 1.e-12 ) );

        Kokkos::deep_copy( u, state.view() );
        using Spectrum = radiation::Transport::Band::FieldValues;
        std::vector<Spectrum::host_mirror_type> e;
        for ( const auto& band : transport.groups() )
            e.push_back( Kokkos::create_mirror_view_and_copy(
                Kokkos::HostSpace(), band.view() ) );
        return std::tuple{ u, e, mesh.globalGrid()->localBeginGid() };
    };
    const auto [u, e, offset] = evolve( MPI_COMM_WORLD, 1 );
    for ( const bool graph : { false, true } )
    {
        CAPTURE( graph );
        cfg.cuda_graph = graph;
        const auto [matter, photons, first] =
            evolve( MPI_COMM_SELF, refine ? 1 : 0 );
        Scalar error = 0;
        for ( int b = 0; b < u.extent_int( 0 ); ++b )
            for ( int i = 1; i <= 6; ++i )
                for ( int j = 1; j <= 4; ++j )
                {
                    const int block = b + offset - first;
                    error = std::max(
                        error, std::abs( u( b, i, j, C::E ) /
                                             matter( block, i, j, C::E ) -
                                         1 ) );
                    for ( std::size_t g = 0; g < e.size(); ++g )
                    {
                        const Scalar actual = e[g]( b, i, j, 0 );
                        const Scalar expected = photons[g]( block, i, j, 0 );
                        if ( !( actual >= 0 && expected > 0 ) )
                            error = std::numeric_limits<Scalar>::infinity();
                        else
                            error = std::max(
                                error, std::abs( actual / expected - 1 ) );
                    }
                }
        CHECK( error < 1.e-9 );
    }
}

//---------------------------------------------------------------------------//
TEST_CASE(
    "Thermal conduction and multigroup LTE exchange conserve closed energy",
    "[radiation][conduction]" )
{
    using Index = ModelType::ConservedIndex;
    FlowMesh mesh( MPI_COMM_WORLD, { 0, 0 }, { 1.6e-5, 8.e-6 }, { 16, 8 },
                   { true, true }, 1, 0, { 4, 4 } );
    const auto eos =
        EOSType::load( HELIOSK_SOURCE_DIR "/data/feos/sn_pte.bin" );
    ConservedField state( "hot_slab", mesh.localGrid() );
    auto u = Kokkos::create_mirror_view( state.view() );
    Kokkos::deep_copy( u, 0. );
    constexpr Scalar rho = 100;
    const Scalar hot = rho * EOSType::specificEnergy( rho, 2.e5, eos );
    const Scalar cold = rho * EOSType::specificEnergy( rho, 1.e5, eos );
    for ( int b = 0; b < mesh.numLocalBlocks(); ++b )
        for ( int i = 1; i <= 4; ++i )
            for ( int j = 1; j <= 4; ++j )
            {
                u( b, i, j, Index::rho ) = rho;
                u( b, i, j, Index::E ) = i <= 2 ? cold : hot;
            }
    Kokkos::deep_copy( state.view(), u );
    const auto initial = conservedVolumeIntegral<ModelType>( mesh, state );
    radiation::Config config;
    config.conduction = true;
    radiation::Transport heat( config );
    heat.advance( state, mesh, eos, 1.e-10 );
    const auto warmed = conservedVolumeIntegral<ModelType>( mesh, state );
    REQUIRE( warmed[Index::E] ==
             Catch::Approx( initial[Index::E] ).epsilon( 1.e-12 ) );
    Kokkos::deep_copy( u, state.view() );
    if ( mesh.numLocalBlocks() > 0 )
    {
        REQUIRE( u( 0, 2, 2, Index::E ) > cold );
        REQUIRE( u( 0, 3, 2, Index::E ) < hot );
    }
    config.enabled = true;
    config.opacity_table = HELIOSK_SOURCE_DIR "/data/opacity/sn8.bin";
    radiation::Transport coupled( config );
    coupled.regrid( mesh, state, eos );
    const Scalar initial_total = warmed[Index::E] + coupled.storedEnergy();
    coupled.advance( state, mesh, eos, 1.e-11 );
    const auto final = conservedVolumeIntegral<ModelType>( mesh, state );
    REQUIRE( coupled.groups().size() == 8 );
    REQUIRE( coupled.escapedEnergy() == 0 );
    REQUIRE( coupled.storedEnergy() > 0 );
    REQUIRE( final[Index::E] + coupled.storedEnergy() ==
             Catch::Approx( initial_total ).epsilon( 1.e-12 ) );
}

//---------------------------------------------------------------------------//
TEST_CASE( "Weak photon ripples in vacuum conserve energy at a tin slab",
           "[radiation][fld][vacuum][multigrid]" )
{
    using C = ModelType::ConservedIndex;
    const auto eos =
        EOSType::load( HELIOSK_SOURCE_DIR "/data/feos/sn_pte.bin" );
    constexpr Scalar h = 6.25e-7;
    FlowMesh mesh( MPI_COMM_SELF, { 0., 0. }, { 24 * h, 16 * h }, { 24, 16 },
                   { false, false }, 1, 0, { 8, 8 } );
    ConservedField state( "tin_slab", mesh.localGrid() );
    auto u = Kokkos::create_mirror_view( state.view() );
    Kokkos::deep_copy( u, 0. );
    for ( int b = 0; b < mesh.numLocalBlocks(); ++b )
    {
        const bool tin = mesh.globalGrid()->localLeaf( b ).coord[0] == 2;
        const Scalar rho = tin ? 6900. : 1.e-5;
        const Scalar energy =
            rho * EOSType::specificEnergy( rho, tin ? 505. : 2000., eos );
        for ( int i = 1; i <= 8; ++i )
            for ( int j = 1; j <= 8; ++j )
            {
                u( b, i, j, C::rho ) = rho;
                u( b, i, j, C::E ) = energy;
            }
    }
    Kokkos::deep_copy( state.view(), u );
    radiation::Config cfg;
    cfg.enabled = true;
    cfg.vacuum_density = 1.e-4;
    radiation::Transport transport( cfg );
    transport.regrid( mesh, state, eos );
    const auto band = transport.groups().front().view();
    auto e = Kokkos::create_mirror_view( band );
    Scalar incident = 0;
    for ( int b = 0; b < mesh.numLocalBlocks(); ++b )
    {
        const auto coord = mesh.globalGrid()->localLeaf( b ).coord;
        for ( int i = 1; i <= 8; ++i )
            for ( int j = 1; j <= 8; ++j )
            {
                const int x = 8 * coord[0] + i, y = 8 * coord[1] + j;
                // A four-ulp ripple inside a flat patch produces a few
                // face conductances large enough to hide the reaction
                // term in a double-precision multigrid diagonal.
                const bool patch = x >= 6 && x <= 9 && y >= 6 && y <= 9;
                e( b, i, j, 0 ) = x > 16 ? 1. : patch ? 1.e6 : 2.e6;
                if ( x == 7 && y == 7 )
                    e( b, i, j, 0 ) += 5.e-10;
                incident += e( b, i, j, 0 ) * h * h;
            }
    }
    Kokkos::deep_copy( band, e );
    const auto before = conservedVolumeIntegral<ModelType>( mesh, state );
    transport.advance( state, mesh, eos, 1.e4 * h / physics::light_speed );
    const auto after = conservedVolumeIntegral<ModelType>( mesh, state );
    const Scalar absorbed = after[C::E] - before[C::E];
    CHECK( absorbed > 0 );
    CHECK( transport.escapedEnergy() > 0 );
    CHECK( absorbed + transport.storedEnergy() + transport.escapedEnergy() ==
           Catch::Approx( incident ).epsilon( 1.e-9 ) );
    Kokkos::deep_copy( e, band );
    for ( int b = 0; b < mesh.numLocalBlocks(); ++b )
        for ( int i = 1; i <= 8; ++i )
            for ( int j = 1; j <= 8; ++j )
            {
                const Scalar energy = e( b, i, j, 0 );
                REQUIRE( ( energy >= 0 && energy <= 2.e6 ) );
            }
}

//---------------------------------------------------------------------------//
TEST_CASE( "An axial photon pulse balances every annulus after projection",
           "[radiation][fld][axisymmetric][vacuum][multigrid]" )
{
    // A narrow spot on the axis has little integrated energy. Projecting
    // an otherwise converged iterate onto the global energy balance can
    // leave a resolvable error in the source cell.
    constexpr int side = 8;
    constexpr Scalar h = 1.25e-6, courant = 2000;
    FlowMesh mesh( MPI_COMM_SELF, { 0., 0. }, { 2 * side * h, side * h },
                   { 2 * side, side }, { false, false }, 1, 0, { side, side },
                   { true, true }, Cabana::Grid::AdaptiveBlockOrder::Morton,
                   true );
    const auto eos =
        EOSType::load( HELIOSK_SOURCE_DIR "/data/feos/sn_pte.bin" );
    ConservedField state( "transparent_tin", mesh.localGrid() );
    fillTransportTin( state, eos, 1.e-5, 2000., 0., 0. );
    radiation::Config cfg;
    cfg.enabled = true;
    cfg.vacuum_density = 1.e-4;
    radiation::Transport transport( cfg );
    transport.regrid( mesh, state, eos );
    const auto band = transport.groups().front().view();
    auto e = Kokkos::create_mirror_view( band );
    const auto incident = []( int x, int y )
    {
        const int dx = x - side;
        return std::exp( -2. * ( dx * dx + y * y ) );
    };
    Scalar total = 0;
    for ( int b = 0; b < mesh.numLocalBlocks(); ++b )
        for ( int i = 0; i < side; ++i )
            for ( int j = 0; j < side; ++j )
            {
                const int x =
                    mesh.globalGrid()->localLeaf( b ).coord[0] * side + i;
                e( b, 1 + i, 1 + j, 0 ) = incident( x, j );
                total += ( j + 0.5 ) * incident( x, j );
            }
    Kokkos::deep_copy( band, e );
    transport.advance( state, mesh, eos, courant * h / physics::light_speed );
    CHECK( transport.escapedEnergy() > 0 );
    CHECK( transport.storedEnergy() + transport.escapedEnergy() ==
           Catch::Approx( 2 * physics::pi * h * h * h * total )
               .epsilon( 2.e-13 ) );
    Kokkos::deep_copy( e, band );
    Scalar energy[2 * side][side]{};
    for ( int b = 0; b < mesh.numLocalBlocks(); ++b )
        for ( int i = 0; i < side; ++i )
            for ( int j = 0; j < side; ++j )
            {
                const int x =
                    mesh.globalGrid()->localLeaf( b ).coord[0] * side + i;
                energy[x][j] = e( b, 1 + i, 1 + j, 0 );
                REQUIRE( energy[x][j] >= 0 );
            }

    // Reconstruct the physical currents from the accepted photon field.
    // Areas and volumes are in units of 2 pi h^2 and 2 pi h^3 respectively.
    Scalar peak = 0;
    for ( int i = 0; i < 2 * side; ++i )
        for ( int j = 0; j < side; ++j )
        {
            const Scalar r = j + 0.5, before = incident( i, j );
            const Scalar value = energy[i][j];
            Scalar residual = r * ( before - value ), diagonal = r;
            for ( int d : { 0, 1 } )
                for ( int s : { -1, 1 } )
                {
                    const int x = i + ( d == 0 ? s : 0 );
                    const int y = j + ( d == 1 ? s : 0 );
                    const Scalar area = d == 0 ? r : r + s * 0.5;
                    const bool open =
                        x < 0 || x >= 2 * side || y < 0 || y >= side;
                    const Scalar neighbor = open ? 0 : incident( x, y );
                    const Scalar weight = courant * area *
                                          ( before + neighbor ) /
                                          ( 2 * std::abs( before - neighbor ) );
                    diagonal += weight;
                    residual -=
                        weight * ( value - ( open ? 0 : energy[x][y] ) );
                }
            const Scalar streaming = r * ( 1 + 4 * courant );
            peak = std::max( peak, std::abs( residual ) /
                                       std::min( diagonal, streaming ) );
        }
    CHECK( peak <= 2.e-13 );
}

//---------------------------------------------------------------------------//
TEST_CASE( "A common energy projection preserves transparent face currents",
           "[radiation][fld][vacuum]" )
{
    // A band correction lands on opposite sides of the rounding midpoint
    // in adjacent cells. A large conductance amplifies this one-ulp error.
    constexpr Scalar mean = 0.625;
    constexpr Scalar left = mean + 0x1p-24, right = mean - 0x1p-24;
    constexpr Scalar change =
        20.5 * ( 0.5 * std::numeric_limits<Scalar>::epsilon() ) / mean;
    constexpr Scalar weight = 0x1p21;
    constexpr Scalar current = weight * ( left - right );
    const Scalar expected = std::fma( change, current, current );
    const Scalar rounded = weight * ( std::fma( change, left, left ) -
                                      std::fma( change, right, right ) );
    REQUIRE( std::abs( rounded - expected ) > 1.e-10 );

    FlowMesh mesh( MPI_COMM_SELF, { 0., 0. }, { 4., 4. }, { 4, 4 },
                   { false, false }, 1, 0, { 4, 4 } );
    const radiation::Geometry cells{ 4,
                                     4,
                                     1,
                                     mesh.blockCellSizes(),
                                     mesh.physicalBoundaryMasks(),
                                     mesh.radialIndices() };
    finite_volume::FaceFlux<radiation::Transport::Band> flux(
        mesh.localGrid() );
    const radiation::Faces faces( flux );
    Kokkos::deep_copy( faces.axial, current );
    Kokkos::deep_copy( faces.lateral, -current );
    Kokkos::parallel_for(
        "project_photon_currents", 16, KOKKOS_LAMBDA( int n ) {
            faces.rescale( cells, cells.cell( n ), change );
        } );
    const auto axial =
        Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace{}, faces.axial );
    const auto lateral = Kokkos::create_mirror_view_and_copy(
        Kokkos::HostSpace{}, faces.lateral );
    for ( int i = 1; i <= 5; ++i )
        for ( int j = 1; j <= 4; ++j )
        {
            CHECK( axial( 0, i, j, 0 ) == expected );
            CHECK( lateral( 0, j, i, 0 ) == -expected );
        }
}

//---------------------------------------------------------------------------//
TEST_CASE( "A nearly flat vacuum field cannot lose more photons than it holds",
           "[radiation][fld][vacuum][multigrid][mpi]" )
{
    using C = ModelType::ConservedIndex;
    const auto eos =
        EOSType::load( HELIOSK_SOURCE_DIR "/data/feos/sn_pte.bin" );
    constexpr Scalar h = 6.25e-7, rho = 1.e-5;
    MPI_Comm comm = MPI_COMM_SELF;
    bool periodic_y = false;
    int levels = 0;
    radiation::Config cfg;
    cfg.enabled = true;
    cfg.vacuum_density = 1.e-4;
    SECTION( "Escape through all four walls" ) {}
    SECTION( "Escape through the axial walls alone" ) { periodic_y = true; }
    SECTION( "Composite grid spanning ranks" )
    {
        comm = MPI_COMM_WORLD;
        levels = 1;
    }
    SECTION( "A distributed gray spectrum" ) { comm = MPI_COMM_WORLD; }
    SECTION( "A single bright band in a distributed tin spectrum" )
    {
        comm = MPI_COMM_WORLD;
        cfg.opacity_table = HELIOSK_SOURCE_DIR "/data/opacity/sn20.bin";
    }
    FlowMesh mesh( comm, { 0., 0. }, { 16 * h, 16 * h }, { 16, 16 },
                   { false, periodic_y }, 1, levels, { 8, 8 } );
    ConservedField state( "vacuum", mesh.localGrid() );
    auto u = Kokkos::create_mirror_view( state.view() );
    Kokkos::deep_copy( u, 0. );
    const Scalar thermal = rho * EOSType::specificEnergy( rho, 2000., eos );
    for ( int b = 0; b < mesh.numLocalBlocks(); ++b )
        for ( int i = 1; i <= 8; ++i )
            for ( int j = 1; j <= 8; ++j )
            {
                u( b, i, j, C::rho ) = rho;
                u( b, i, j, C::E ) = thermal;
            }
    Kokkos::deep_copy( state.view(), u );
    radiation::Transport transport( cfg );
    transport.regrid( mesh, state, eos );
    for ( const auto& photons : transport.groups() )
        Kokkos::deep_copy( photons.view(), 0. );
    const auto band = transport.groups().front().view();
    auto e = Kokkos::create_mirror_view( band );
    Scalar incident = 0;
    for ( int b = 0; b < mesh.numLocalBlocks(); ++b )
        for ( int i = 1; i <= 8; ++i )
            for ( int j = 1; j <= 8; ++j )
            {
                e( b, i, j, 0 ) =
                    1 +
                    1.e-14 *
                        ( 8 * mesh.globalGrid()->localLeaf( b ).coord[0] + i );
                incident += h * h * e( b, i, j, 0 );
            }
    MPI_Allreduce( MPI_IN_PLACE, &incident, 1, MPI_DOUBLE, MPI_SUM, comm );
    Kokkos::deep_copy( band, e );
    transport.advance( state, mesh, eos, 1.e4 * h / physics::light_speed );
    CHECK( transport.escapedEnergy() > 0 );
    CHECK( transport.storedEnergy() > 0 );
    CHECK( transport.storedEnergy() + transport.escapedEnergy() ==
           Catch::Approx( incident ).epsilon( 1.e-12 ) );
}

} // namespace test
} // namespace heliosk

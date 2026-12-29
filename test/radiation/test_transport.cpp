//---------------------------------------------------------------------------//
/*!
  \file test_transport.cpp
  \brief Planck bands, flux limiting and implicit energy balances on FEOS
  leaves.
*/
#include "radiation/transport.hpp"

#include "../mesh/conserved_integral.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <tuple>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <yaml-cpp/yaml.h>

namespace heliosk
{
namespace test
{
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
    FlowMesh mesh( MPI_COMM_WORLD, { 0, 0 }, { length, radius }, { 16, 8 },
                   { true, false }, 1, 1, { 4, 4 }, { true, true },
                   Cabana::Grid::AdaptiveBlockOrder::Morton, true );
    const auto eos =
        EOSType::load( HELIOSK_SOURCE_DIR "/data/feos/sn_pte.bin" );
    radiation::Config config;
    config.enabled = true;
    config.vacuum_density = 1.e-4;
    radiation::Transport radiation( config );
    const Scalar initial = 2 * physics::pi * radius * radius * length;

    for ( int step = 0; step < 3; ++step )
    {
        ConservedField state( "background", mesh.localGrid() );
        auto u = Kokkos::create_mirror_view( state.view() );
        constexpr Scalar rho = 1.e-5;
        const Scalar energy = rho * EOSType::specificEnergy( rho, 505., eos );
        Kokkos::deep_copy( u, 0. );
        for ( int b = 0; b < mesh.numLocalBlocks(); ++b )
            for ( int i = 1; i <= 4; ++i )
                for ( int j = 1; j <= 4; ++j )
                {
                    u( b, i, j, Index::rho ) = rho;
                    u( b, i, j, Index::E ) = energy;
                }
        Kokkos::deep_copy( state.view(), u );
        if ( step == 0 )
        {
            radiation.regrid( mesh, state, eos );
            const Scalar lte = radiation::radiation_constant *
                               std::pow( 505., 4 ) * physics::pi * radius *
                               radius * length;
            REQUIRE( radiation.storedEnergy() ==
                     Catch::Approx( lte ).epsilon( 1.e-10 ) );
            // Overwrite LTE and require the non-equilibrium photons to
            // survive refinement and coarsening. Only the outer cylindrical
            // surface allows this transparent background to lose energy.
            Kokkos::deep_copy( radiation.groups().front().view(), 2. );
            std::vector<Flag> flags( mesh.numLocalBlocks(), Flag::Keep );
            for ( int b = 0; b < mesh.numLocalBlocks(); ++b )
                if ( mesh.globalGrid()->localLeaf( b ).coord[0] == 0 )
                    flags[b] = Flag::Refine;
            REQUIRE( mesh.adapt( flags, 0 ) );
            continue;
        }
        const auto before = conservedVolumeIntegral<ModelType>( mesh, state );
        const Scalar escaped = radiation.escapedEnergy();
        radiation.advance( state, mesh, eos, 2.e-14 );
        const auto after = conservedVolumeIntegral<ModelType>( mesh, state );
        REQUIRE( after[Index::E] == before[Index::E] );
        REQUIRE( radiation.escapedEnergy() > escaped );
        REQUIRE( radiation.storedEnergy() > 0 );
        REQUIRE( radiation.storedEnergy() + radiation.escapedEnergy() ==
                 Catch::Approx( initial ).epsilon( 1.e-10 ) );
        if ( step == 1 )
        {
            std::vector<Flag> flags( mesh.numLocalBlocks(), Flag::Derefine );
            REQUIRE( mesh.adapt( flags, 0 ) );
        }
    }
}

//---------------------------------------------------------------------------//
TEST_CASE(
    "Periodic tin cylinder conserves heat and radiates at its outer wall",
    "[radiation][conduction][axisymmetric][mpi]" )
{
    using C = ModelType::ConservedIndex;
    const auto eos =
        EOSType::load( HELIOSK_SOURCE_DIR "/data/feos/sn_pte.bin" );
    constexpr Scalar rho = 100., dt = 2.e-12;
    radiation::Config cfg;
    cfg.enabled = true;
    cfg.conduction = true;

    // Compare the single-rank uniform operator with the composite operator
    // on identical leaves. The axial temperature jump crosses a periodic
    // seam, while the radial gradient reaches both the axis and the wall.
    auto evolve = [&]( MPI_Comm comm, int levels )
    {
        FlowMesh mesh( comm, { 0., 0. }, { 2.7e-5, 1.6e-5 }, { 18, 16 },
                       { true, false }, 1, levels, { 6, 4 }, { true, true },
                       Cabana::Grid::AdaptiveBlockOrder::Morton, true );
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
        const auto e = Kokkos::create_mirror_view_and_copy(
            Kokkos::HostSpace(), transport.groups().front().view() );
        return std::tuple{ u, e, mesh.globalGrid()->localBeginGid() };
    };
    const auto [u, e, offset] = evolve( MPI_COMM_WORLD, 1 );
    for ( const bool graph : { false, true } )
    {
        CAPTURE( graph );
        cfg.cuda_graph = graph;
        const auto [matter, photons, first] = evolve( MPI_COMM_SELF, 0 );
        Scalar error = 0;
        for ( int b = 0; b < u.extent_int( 0 ); ++b )
            for ( int i = 1; i <= 6; ++i )
                for ( int j = 1; j <= 4; ++j )
                {
                    const int g = b + offset - first;
                    error = std::max(
                        { error,
                          std::abs( u( b, i, j, C::E ) /
                                        matter( g, i, j, C::E ) -
                                    1 ),
                          std::abs( e( b, i, j, 0 ) / photons( g, i, j, 0 ) -
                                    1 ) } );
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
TEST_CASE( "A nearly flat vacuum field cannot lose more photons than it holds",
           "[radiation][fld][vacuum][multigrid]" )
{
    using C = ModelType::ConservedIndex;
    const auto eos =
        EOSType::load( HELIOSK_SOURCE_DIR "/data/feos/sn_pte.bin" );
    constexpr Scalar h = 6.25e-7, rho = 1.e-5;
    FlowMesh mesh( MPI_COMM_SELF, { 0., 0. }, { 16 * h, 16 * h }, { 16, 16 },
                   { false, false }, 1, 0, { 8, 8 } );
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
    radiation::Config cfg;
    cfg.enabled = true;
    cfg.vacuum_density = 1.e-4;
    radiation::Transport transport( cfg );
    transport.regrid( mesh, state, eos );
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
    Kokkos::deep_copy( band, e );
    transport.advance( state, mesh, eos, 1.e4 * h / physics::light_speed );
    CHECK( transport.escapedEnergy() > 0 );
    CHECK( transport.storedEnergy() > 0 );
    CHECK( transport.storedEnergy() + transport.escapedEnergy() ==
           Catch::Approx( incident ).epsilon( 1.e-12 ) );
}

} // namespace test
} // namespace heliosk

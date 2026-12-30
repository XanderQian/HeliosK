//---------------------------------------------------------------------------//
/*!
  \file test_helmholtz.cpp
  \brief Fresnel limits, layer fluxes and returning ray absorption.
*/

#include "laser/helmholtz.hpp"
#include "laser/optics.hpp"
#ifdef HELIOSK_MODEL_FEOS
#include "laser/energy_deposition.hpp"
#endif

#include <array>
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace heliosk
{
namespace test
{
//---------------------------------------------------------------------------//
struct OpticalStack
{
    const laser::OpticalLayer* layers = nullptr;
    Scalar* absorption = nullptr;

    KOKKOS_INLINE_FUNCTION laser::OpticalLayer previous( int k ) const
    {
        return layers[k];
    }

    KOKKOS_INLINE_FUNCTION void absorb( int k, Scalar fraction ) const
    {
        absorption[k] = fraction;
    }
};

//---------------------------------------------------------------------------//
TEST_CASE( "Plane waves match s and p Fresnel powers and Brewster incidence",
           "[laser][helmholtz]" )
{
    const Scalar n = 1.5;
    for ( Scalar theta : { 0.0, 0.7, std::atan( n ), 1.4 } )
    {
        const Scalar mu = std::cos( theta );
        const Scalar alpha2 = 1 - mu * mu;
        const Scalar q = std::sqrt( n * n - alpha2 );
        for ( Scalar p : { 0., 1. } )
        {
            const Scalar a = p == 1 ? n * n * mu : mu;
            const Scalar r = std::pow( ( a - q ) / ( a + q ), 2 );
            const auto wave =
                laser::helmholtz( 1, alpha2, n * n, p, 0, OpticalStack{} );
            CHECK( wave.reflected == Catch::Approx( r ).margin( 1.e-14 ) );
            CHECK( wave.transmitted ==
                   Catch::Approx( 1 - r ).margin( 1.e-14 ) );
            CHECK( wave.absorbed == 0 );
            if ( p == 1 && theta == std::atan( n ) )
                CHECK( wave.reflected < 1.e-28 );
        }
    }
}

//---------------------------------------------------------------------------//
TEST_CASE(
    "Separated films preserve the outgoing polarization at Brewster incidence",
    "[laser][helmholtz]" )
{
    // One quarter-wave film, epsilon = 0.1, between two vacuum half-spaces.
    // p passes unchanged, while s reflects with R = ((1-0.1^2)/(1+0.1^2))^2.
    constexpr Scalar alpha2 = 1. / 11;
    const laser::OpticalLayer film{ 0.1, 0.5 * physics::pi /
                                             std::sqrt( 0.1 - alpha2 ) };
    Scalar absorption = 0;
    const auto scatter = [&]( Scalar p )
    {
        return laser::helmholtz( 1, alpha2, 1, p, 1,
                                 OpticalStack{ &film, &absorption } );
    };
    const auto first = scatter( 0.5 );
    const Scalar rs = std::pow( 99. / 101, 2 );
    CHECK( first.reflected_p_fraction == Catch::Approx( 0 ).margin( 1.e-14 ) );
    CHECK( first.transmitted_p_fraction ==
           Catch::Approx( 1 / ( 2 - rs ) ).epsilon( 1.e-13 ) );
    const auto second = scatter( first.transmitted_p_fraction );
    CHECK( first.transmitted * second.transmitted ==
           Catch::Approx( 0.5 * ( 1 + ( 1 - rs ) * ( 1 - rs ) ) )
               .epsilon( 1.e-13 ) );
    CHECK( scatter( first.reflected_p_fraction ).reflected ==
           Catch::Approx( rs ).epsilon( 1.e-13 ) );
}

//---------------------------------------------------------------------------//
TEST_CASE( "Helmholtz transfer resolves evanescent tunneling and opaque skins",
           "[laser][helmholtz]" )
{
    for ( Scalar p : { 0., 0.5, 1. } )
    {
        Scalar a[3]{};
        // A lossless epsilon=-1 slab between two vacuum half-spaces.
        const laser::OpticalLayer film{ -1., 0.7 };
        const auto thin =
            laser::helmholtz( 1, 0, 1, p, 1, OpticalStack{ &film, a } );
        CHECK( thin.transmitted ==
               Catch::Approx( 1 / std::pow( std::cosh( 0.7 ), 2 ) ) );
        CHECK( thin.absorbed < 1.e-14 );
        const auto metal = laser::drudePermittivity( 15, 0.35 );
        for ( Scalar depth : { 0.05, 1.e5 } )
        {
            const laser::OpticalLayer layers[]{
                { laser::drudePermittivity( 0.95, 0.4 ), 0.25 },
                { laser::drudePermittivity( 2, 0.35 ), 0.2 },
                { metal, depth } };
            const auto wave =
                laser::helmholtz( 1, 0.2, 1, p, 3, OpticalStack{ layers, a } );
            CHECK( wave.reflected > 0 );
            CHECK( wave.reflected < 1 );
            for ( Scalar absorbed : a )
                CHECK( absorbed > 0 );
            CHECK( wave.reflected + wave.transmitted + a[0] + a[1] + a[2] ==
                   Catch::Approx( 1.0 ).margin( 2.e-14 ) );
            CHECK( wave.absorbed == Catch::Approx( a[0] + a[1] + a[2] ) );
            if ( depth > 1 )
                CHECK( wave.transmitted == 0. );
            else
                CHECK( wave.transmitted > 0. );
        }
    }
}

//---------------------------------------------------------------------------//
TEST_CASE( "Pauli blocking regularizes optical collisions in cold liquid tin",
           "[laser][helmholtz]" )
{
    const Scalar omega = 2 * physics::pi * physics::light_speed / 1.064e-6;
    const Scalar cold = laser::drudeSommerfeld( 1.e29, 10, 3.5, omega );
    CHECK( cold > 0 );
    CHECK( laser::drudeSommerfeld( 1.e29, 1, 3.5, omega ) ==
           Catch::Approx( cold ).epsilon( 1.e-4 ) );
    CHECK( laser::fermiFactor( 1.e-5, 1 ) ==
           Catch::Approx( 1 ).epsilon( 1.e-6 ) );
    CHECK( laser::drudeSommerfeld( 0, 1.e6, 1, omega ) == 0 );
    CHECK( laser::drudeSommerfeld( 1.e26, 1.e6, 2, omega ) > 0 );
    // Eq. (67), with laser and plasma frequency cutoffs respectively.
    CHECK( laser::opticalCollisionFrequency( 1.e26, 1.e6, 2, omega, 0 ) ==
           Catch::Approx( 3.55129389267e12 ) );
    CHECK( laser::opticalCollisionFrequency( 1.e28, 2.e6, 4, omega, 0 ) ==
           Catch::Approx( 2.09856583812e14 ) );
}

//---------------------------------------------------------------------------//
TEST_CASE( "Only constant plasma reconstructions use the cell collision rate",
           "[laser][helmholtz]" )
{
    constexpr Scalar wavelength = 1.064e-6;
    const Scalar omega = 2 * physics::pi * physics::light_speed / wavelength;
    const Scalar nc = laser::criticalDensity( wavelength );
    const Scalar ne = 0.1 * nc, te = 1.e5, z = 3.;
    Scalar v[Dim]{ physics::light_speed }, gn[Dim]{}, gt[Dim]{};
    const Scalar frequency =
        laser::opticalCollisionFrequency( ne, te, z, omega, 1. );
    const auto depth = [&]( const Scalar* center )
    {
        return laser::opticalDepth( ne, te, z, nc, omega, v, gn, gt, 1.e-15,
                                    300., laser::CoulombLog::QuantumLaser, 2.,
                                    true, 1., center );
    };
    const Scalar flat = depth( nullptr );
    REQUIRE( flat > 0. );
    CHECK( depth( &frequency ) == Catch::Approx( flat ).epsilon( 1.e-14 ) );
    for ( bool density_ramp : { true, false } )
    {
        gn[0] = density_ramp ? ne / 1.e-6 : 0.;
        gt[0] = density_ramp ? 0. : te / 1.e-6;
        const Scalar resolved = depth( nullptr );
        CHECK( std::abs( resolved - flat ) > 1.e-3 * flat );
        CHECK( depth( &frequency ) ==
               Catch::Approx( resolved ).epsilon( 1.e-14 ) );
    }
}

#if defined( HELIOSK_MODEL_FEOS ) && HELIOSK_DIM == 2
//---------------------------------------------------------------------------//
TEST_CASE( "Clipped tin illumination preserves sample IDs across ray batches",
           "[laser][helmholtz][feos]" )
{
    using C = ModelType::ConservedIndex;
    const auto eos =
        EOSType::load( HELIOSK_SOURCE_DIR "/data/feos/sn_pte.bin" );
    constexpr Scalar h = 1.e-6, rho = 1.e-5;
    FlowMesh mesh( MPI_COMM_SELF, { 0, -2 * h }, { 8 * h, 2 * h }, { 8, 4 },
                   { false, false }, 1, 0, { 4, 2 },
                   FlowMesh::defaultRefineDim(),
                   Cabana::Grid::AdaptiveBlockOrder::Hilbert );
    // Lexicographic ray addresses must map back to the correct Hilbert
    // block even when both coordinate directions contain multiple blocks.
    const auto geometry = laser::makeLeafGeometry<Kokkos::HostSpace>( mesh );
    for ( int b = 0; b < mesh.numLocalBlocks(); ++b )
    {
        const auto corner = mesh.globalGrid()->blockLowCorner(
            mesh.globalGrid()->localLeaf( b ) );
        const Scalar x[Dim]{ corner[0] + 2 * h, corner[1] + h };
        const int leaf = geometry.locate( x );
        REQUIRE( leaf >= 0 );
        CHECK( geometry.address( leaf, Dim + 2 ) == b );
    }
    ConservedField state( "corona", mesh.localGrid() );
    auto u = Kokkos::create_mirror_view( state.view() );
    Kokkos::deep_copy( u, 0. );
    const Scalar energy = rho * EOSType::specificEnergy( rho, 2000., eos );
    for ( int b = 0; b < mesh.numLocalBlocks(); ++b )
        for ( int i = 0; i < u.extent_int( 1 ); ++i )
            for ( int j = 0; j < u.extent_int( 2 ); ++j )
            {
                u( b, i, j, C::rho ) = rho;
                u( b, i, j, C::E ) = energy;
            }
    Kokkos::deep_copy( state.view(), u );
    laser::LaserConfig config;
    config.enabled = config.hybrid_helmholtz = true;
    config.max_steps_per_launch = 2;
    config.write_ray_paths_every = 1;
    auto& pulse = config.pulses.emplace_back();
    pulse.type = "flat_top";
    pulse.peak_power = 33;
    pulse.end = 1;
    auto& beam = config.beams.emplace_back();
    beam.num_rays = 33;
    beam.lens_position = { -h, 0 };
    beam.target_position = { 8 * h, 0 };
    beam.lens_semi_axes = beam.target_semi_axes = { 4 * h };

    // The central 17 samples cross both blocks. The other 16 miss the
    // mesh but must still contribute to the incident aperture weight.
    laser::EnergyDeposition light( config );
    const auto audit = light.trace( state, mesh, eos, 0., 1.e-12 );
    CHECK( audit.input == Catch::Approx( 33. ) );
    CHECK( audit.missed == Catch::Approx( 16. ) );
    CHECK( audit.escaped + audit.deposited == Catch::Approx( 17. ) );
    std::array<bool, 33> exited{};
    for ( const auto& point : light.sampledPaths() )
    {
        REQUIRE( point.id >= 8 );
        REQUIRE( point.id <= 24 );
        if ( point.position[0] >= 8 * h )
            exited[point.id] = true;
    }
    for ( int r = 8; r <= 24; ++r )
        CHECK( exited[r] );
    const auto dark = light.trace( state, mesh, eos, 2., 1.e-12 );
    CHECK( dark.input == 0 );
    CHECK( dark.deposited == 0 );
    CHECK( light.sampledPaths().empty() );
}

//---------------------------------------------------------------------------//
TEST_CASE( "Distributed rays preserve heating and residence on a plasma ramp",
           "[laser][helmholtz][feos][amr][mpi]" )
{
    using C = ModelType::ConservedIndex;
    const auto eos =
        EOSType::load( HELIOSK_SOURCE_DIR "/data/feos/sn_pte.bin" );
    constexpr Scalar h = 1.e-6;
    laser::LaserConfig config;
    config.enabled = config.hybrid_helmholtz = true;
    config.max_steps_per_launch = 3;
    auto& pulse = config.pulses.emplace_back();
    pulse.type = "flat_top";
    pulse.peak_power = 1;
    pulse.end = 1;
    auto& beam = config.beams.emplace_back();
    beam.num_rays = 39;
    beam.lens_position = { -h, 0 };
    beam.target_position = { 15 * h, 0 };
    beam.lens_semi_axes = beam.target_semi_axes = { 7.5 * h };
    bool refine = false;
    SECTION( "Common collision frequency" ) {}
    SECTION( "Partial refinement inside the beam" ) { refine = true; }
    SECTION( "Two wavelengths" )
    {
        auto second = beam;
        second.id = 1;
        second.wavelength *= 0.5;
        config.beams.push_back( second );
    }
    const auto trace = [&]( MPI_Comm comm )
    {
        FlowMesh mesh( comm, { 0., 0. }, { 16 * h, 8 * h }, { 16, 8 },
                       { false, false }, 1, refine ? 1 : 0, { 4, 2 },
                       FlowMesh::defaultRefineDim(),
                       Cabana::Grid::AdaptiveBlockOrder::Hilbert, true );
        if ( refine )
        {
            using Flag = Cabana::Grid::RefineFlag;
            std::vector<Flag> flags( mesh.numLocalBlocks(), Flag::Keep );
            for ( int b = 0; b < mesh.numLocalBlocks(); ++b )
                if ( mesh.globalGrid()->localLeaf( b ).coord[0] == 1 )
                    flags[b] = Flag::Refine;
            REQUIRE( mesh.adapt( flags, 0 ) );
            REQUIRE( mesh.numGlobalBlocks() == 28 );
        }
        ConservedField state( "graded_corona", mesh.localGrid() );
        auto u = Kokkos::create_mirror_view( state.view() );
        Kokkos::deep_copy( u, 0. );
        for ( int b = 0; b < mesh.numLocalBlocks(); ++b )
        {
            const auto& leaf = mesh.globalGrid()->localLeaf( b );
            const auto coord = leaf.coord;
            const Scalar spacing = leaf.level ? 0.5 : 1.;
            for ( int i = 0; i < 6; ++i )
                for ( int j = 0; j < 4; ++j )
                {
                    const Scalar rho =
                        0.5 + 0.01 * ( 4 * coord[0] + i ) * spacing;
                    const Scalar t =
                        1.e5 + 1300 * ( 2 * coord[1] + j ) * spacing;
                    u( b, i, j, C::rho ) = rho;
                    u( b, i, j, C::E ) =
                        rho * EOSType::specificEnergy( rho, t, eos );
                }
        }
        Kokkos::deep_copy( state.view(), u );
        laser::EnergyDeposition light( config );
        const auto audit = light.trace( state, mesh, eos, 0., 1.e-12 );
        CHECK( audit.deposited > 0 );
        CHECK( audit.escaped > 0 );
        CHECK( audit.relative_error < 1.e-12 );
        return std::pair{ Kokkos::create_mirror_view_and_copy(
                              Kokkos::HostSpace(), light.diagnostics() ),
                          mesh.globalGrid()->localBeginGid() };
    };
    const auto [local, offset] = trace( MPI_COMM_WORLD );
    const auto [whole, first] = trace( MPI_COMM_SELF );
    for ( int b = 0; b < local.extent_int( 0 ); ++b )
        for ( int n = 0; n < local.extent_int( 1 ); ++n )
            for ( int f = 0; f < 2; ++f )
                CHECK( local( b, n, f ) ==
                       Catch::Approx( whole( b + offset - first, n, f ) )
                           .epsilon( 1.e-11 ) );
    // A rank with no incident ray must still observe the failure.
    config.beams.resize( 1 );
    config.beams.front().num_rays = 1;
    config.max_steps_per_ray = 1;
    CHECK_THROWS_AS( trace( MPI_COMM_WORLD ), std::runtime_error );
}

//---------------------------------------------------------------------------//
TEST_CASE( "A radial wave traverses both halves of a tin core and returns "
           "through the corona",
           "[laser][helmholtz][feos][mpi]" )
{
    using C = ModelType::ConservedIndex;
    const auto eos =
        EOSType::load( HELIOSK_SOURCE_DIR "/data/feos/sn_pte.bin" );
    constexpr Scalar dr = 4.e-9, rho = 6900., temperature = 505.;
    // The outer axial boundary lets rays exit after a single round trip
    // between the shell and the core, avoiding a cascade of weak branches.
    FlowMesh mesh( MPI_COMM_WORLD, { 0, 0 }, { 20.125 * dr, 16 * dr },
                   { 4, 16 }, { false, false }, 1, 0, { 4, 8 },
                   FlowMesh::defaultRefineDim(),
                   Cabana::Grid::AdaptiveBlockOrder::Morton, true );
    ConservedField state( "radial_film", mesh.localGrid() );
    laser::LaserConfig config;
    config.enabled = true;
    config.hybrid_helmholtz = true;
    config.plasma.atomic_mass_A = physics::tin_atomic_weight;
    config.max_steps_per_launch = 3;
    laser::Pulse pulse;
    pulse.type = "flat_top";
    pulse.peak_power = 1;
    pulse.end = 1;
    config.pulses.push_back( pulse );
    // The single equal-area sample travels from r = 17 dr to r = dr.
    // Its radial velocity points inward and its tangential k^2/k0^2 = 1/5.
    auto& beam = config.beams.emplace_back();
    beam.wavelength = 1.064e-6;
    beam.num_rays = 1;
    beam.lens_position = { 4 * dr, 0 };
    beam.target_position = { 12 * dr, 0 };
    beam.lens_semi_axes = { 17 * dr * std::sqrt( 2. ) };
    beam.target_semi_axes = { dr * std::sqrt( 2. ) };
    const auto trace = [&]( Scalar p )
    {
        config.p_fraction = p;
        laser::EnergyDeposition light( config );
        return light.trace( state, mesh, eos, 0., 1.e-12 );
    };
    for ( bool shell : { false, true } )
    {
        CAPTURE( shell );
        auto u = Kokkos::create_mirror_view( state.view() );
        Kokkos::deep_copy( u, 0. );
        for ( int b = 0; b < mesh.numLocalBlocks(); ++b )
            for ( int i = 0; i < u.extent_int( 1 ); ++i )
                for ( int j = 0; j < u.extent_int( 2 ); ++j )
                {
                    const int ring =
                        mesh.globalGrid()->localLeaf( b ).coord[1] * 8 + j - 1;
                    const bool tin = ring <= 0 || ( shell && ring == 10 );
                    const Scalar density = tin ? rho : 1.;
                    u( b, i, j, C::rho ) = density;
                    u( b, i, j, C::E ) =
                        density * EOSType::specificEnergy(
                                      density, tin ? temperature : 1.e5, eos );
                }
        Kokkos::deep_copy( state.view(), u );
        const auto mixed = trace( 0.5 );
        REQUIRE( mixed.transmitted > 0 );
        REQUIRE( mixed.relative_error < 1.e-12 );
        if ( shell )
        {
            // Both branches now encounter additional films across MPI ranks.
            // The incoherent sum must agree with two pure incident beams.
            const auto s = trace( 0. ), p = trace( 1. );
            CHECK( mixed.wave_absorbed ==
                   Catch::Approx( 0.5 * ( s.wave_absorbed + p.wave_absorbed ) )
                       .epsilon( 1.e-12 ) );
            CHECK( mixed.transmitted ==
                   Catch::Approx( 0.5 * ( s.transmitted + p.transmitted ) )
                       .epsilon( 1.e-12 ) );
            continue;
        }
        // The core occupies one annulus and has optical thickness 2 dr.
        constexpr Scalar alpha2 = 0.2;
        const Scalar nc = laser::criticalDensity( beam.wavelength );
        const Scalar omega =
            2 * physics::pi * physics::light_speed / beam.wavelength;
        const Scalar mass = config.plasma.atomic_mass_A * physics::atomic_mass;
        const Scalar z = EOSType::meanCharge( rho, temperature, eos );
        const Scalar ne = rho * z / mass;
        const Scalar nu = laser::opticalCollisionFrequency( ne, temperature, z,
                                                            omega, config.kds );
        const laser::OpticalLayer core{
            laser::drudePermittivity( ne / nc, nu / omega ),
            2 * dr * omega / physics::light_speed };
        const Scalar corona_z = EOSType::meanCharge( 1., 1.e5, eos );
        const Scalar ratio = corona_z / ( mass * nc );
        Scalar absorption = 0;
        const auto wave =
            laser::helmholtz( 1 - ratio, alpha2, 1 - ratio, 0.5, 1,
                              OpticalStack{ &core, &absorption } );
        const Scalar transit =
            15 * dr /
            ( physics::light_speed * std::sqrt( 1 - ratio - alpha2 ) );
        const Scalar collision = laser::opticalCollisionFrequency(
            corona_z / mass, 1.e5, corona_z, omega, config.kds );
        const Scalar attenuation = std::exp( -transit * ratio * collision );
        CHECK( mixed.wave_absorbed ==
               Catch::Approx( attenuation * absorption ).epsilon( 1.e-7 ) );
        CHECK(
            mixed.transmitted ==
            Catch::Approx( attenuation * wave.transmitted ).epsilon( 1.e-7 ) );
        CHECK( mixed.escaped ==
               Catch::Approx( attenuation *
                              ( mixed.reflected + mixed.transmitted ) )
                   .epsilon( 1.e-7 ) );
    }
}

//---------------------------------------------------------------------------//
TEST_CASE( "A reflected ray keeps its matched substrate between two tin films",
           "[laser][helmholtz][feos][mpi]" )
{
    using C = ModelType::ConservedIndex;
    const auto eos =
        EOSType::load( HELIOSK_SOURCE_DIR "/data/feos/sn_pte.bin" );
    constexpr Scalar dx = 8.e-9, dr = 1.e-6, rho = 30., temperature = 1.e5;
    FlowMesh mesh( MPI_COMM_WORLD, { 0, 0 }, { 8 * dx, 4 * dr }, { 8, 4 },
                   { false, false }, 1, 0, { 4, 4 },
                   FlowMesh::defaultRefineDim(),
                   Cabana::Grid::AdaptiveBlockOrder::Morton, true );
    ConservedField state( "tin_films", mesh.localGrid() );
    laser::LaserConfig config;
    config.enabled = true;
    config.hybrid_helmholtz = true;
    config.max_steps_per_launch = 1;
    config.plasma.atomic_mass_A = physics::tin_atomic_weight;
    laser::Pulse pulse;
    pulse.type = "flat_top";
    pulse.peak_power = 1;
    pulse.end = 1;
    config.pulses.push_back( pulse );
    auto& beam = config.beams.emplace_back();
    beam.num_rays = 1;
    beam.lens_position = { -dx, 0 };
    beam.target_position = { 8 * dx, 0 };
    beam.lens_semi_axes =
        beam.target_semi_axes = { 1.9 * dr * std::sqrt( 2. ) };
    // Match the substrate to ne/nc = 0.75. The transverse ramp reconstructs
    // ne/nc > 1 at the ray, but it cannot alter the piecewise-constant
    // substrate used for both directions of propagation between the films.
    const Scalar ne = rho * EOSType::meanCharge( rho, temperature, eos ) /
                      ( config.plasma.atomic_mass_A * physics::atomic_mass );
    beam.wavelength =
        1.e-6 * std::sqrt( 0.75 * laser::criticalDensity( 1.e-6 ) / ne );
    const auto trace = [&]( bool ramp )
    {
        auto u = Kokkos::create_mirror_view( state.view() );
        Kokkos::deep_copy( u, 0. );
        for ( int b = 0; b < mesh.numLocalBlocks(); ++b )
            for ( int i = 0; i < u.extent_int( 1 ); ++i )
                for ( int j = 0; j < u.extent_int( 2 ); ++j )
                {
                    const int k =
                        mesh.globalGrid()->localLeaf( b ).coord[0] * 4 + i - 1;
                    const bool film = k == 2 || k == 4;
                    Scalar density = film ? 6900. : ( k == 3 ? rho : 1. );
                    if ( ramp && k == 3 && j != 2 )
                        density = j < 2 ? 1. : 6900.;
                    u( b, i, j, C::rho ) = density;
                    u( b, i, j, C::E ) =
                        density * EOSType::specificEnergy(
                                      density, film ? 505. : temperature, eos );
                }
        Kokkos::deep_copy( state.view(), u );
        laser::EnergyDeposition light( config );
        return light.trace( state, mesh, eos, 0., 1.e-12 );
    };
    const auto flat = trace( false ), ramp = trace( true );
    REQUIRE( flat.transmitted > 0 );
    CHECK( ramp.wave_absorbed ==
           Catch::Approx( flat.wave_absorbed ).epsilon( 1.e-12 ) );
    CHECK( ramp.escaped == Catch::Approx( flat.escaped ).epsilon( 1.e-12 ) );
    CHECK( ramp.relative_error < 1.e-12 );
}

//---------------------------------------------------------------------------//
TEST_CASE( "Reflected and transmitted rays reheat a uniform FEOS corona",
           "[laser][helmholtz][feos][mpi]" )
{
    using C = ModelType::ConservedIndex;
    const auto eos =
        EOSType::load( HELIOSK_SOURCE_DIR "/data/feos/sn_pte.bin" );
    const Scalar corona_rho = 1, corona_t = 1.e5;
    const Scalar tin_rho = 6900, tin_t = 505;
    laser::LaserConfig config;
    config.enabled = true;
    config.hybrid_helmholtz = true;
    config.plasma.atomic_mass_A = physics::tin_atomic_weight;
    config.max_steps_per_launch = 3;
    laser::Beam beam;
    beam.wavelength = 1.064e-6;
    beam.num_rays = 8;
    beam.grid_type = "uniform_1d";
    beam.lens_position = { -1.e-6, 0 };
    beam.target_position = { 16.e-6, 0 };
    beam.lens_semi_axes = beam.target_semi_axes = { 4.e-6 };
    config.beams.push_back( beam );
    laser::Pulse pulse;
    pulse.type = "flat_top";
    pulse.peak_power = 1;
    pulse.end = 1;
    config.pulses.push_back( pulse );
    const Scalar z = EOSType::meanCharge( corona_rho, corona_t, eos );
    const Scalar ne =
        corona_rho * z / ( config.plasma.atomic_mass_A * physics::atomic_mass );
    const Scalar ratio = ne / laser::criticalDensity( beam.wavelength );
    const Scalar omega =
        2 * physics::pi * physics::light_speed / beam.wavelength;
    REQUIRE( ratio < config.critical_fraction );
    // The film spans the MPI partition between two blocks. Varying dx
    // switches from finite transmission to a fully attenuated skin.
    for ( Scalar dx : { 8.e-9, 1.e-6 } )
        for ( Scalar kds : { 1., 0. } )
        {
            config.kds = kds;
            const Scalar nu =
                laser::opticalCollisionFrequency( ne, corona_t, z, omega, kds );
            FlowMesh mesh( MPI_COMM_WORLD, { 0, 0 }, { 16 * dx, 4.e-6 },
                           { 16, 4 }, { false, false }, 1, 0, { 8, 4 },
                           FlowMesh::defaultRefineDim(),
                           Cabana::Grid::AdaptiveBlockOrder::Morton, true );
            ConservedField state( "corona", mesh.localGrid() );
            auto u = Kokkos::create_mirror_view( state.view() );
            Kokkos::deep_copy( u, 0. );
            for ( int b = 0; b < mesh.numLocalBlocks(); ++b )
                for ( int i = 0; i < mesh.blockCells()[0] + 2; ++i )
                    for ( int j = 0; j < mesh.blockCells()[1] + 2; ++j )
                    {
                        const int index =
                            mesh.globalGrid()->localLeaf( b ).coord[0] * 8 + i -
                            1;
                        const bool film = index == 7 || index == 8;
                        const Scalar rho = film ? tin_rho : corona_rho;
                        const Scalar t = film ? tin_t : corona_t;
                        u( b, i, j, C::rho ) = rho;
                        u( b, i, j, C::E ) =
                            rho * EOSType::specificEnergy( rho, t, eos );
                    }
            Kokkos::deep_copy( state.view(), u );
            laser::EnergyDeposition light( config );
            const auto audit = light.trace( state, mesh, eos, 0, 1.e-12 );
            const Scalar transit =
                7 * dx / ( physics::light_speed * std::sqrt( 1 - ratio ) );
            const Scalar attenuation = std::exp( -transit * ratio * nu );
            CHECK( audit.reflected > 0 );
            CHECK( audit.wave_absorbed > 0 );
            if ( dx < 1.e-8 )
                CHECK( audit.transmitted > 0 );
            CHECK( audit.reflected + audit.transmitted + audit.wave_absorbed ==
                   Catch::Approx( attenuation ).epsilon( 1.e-7 ) );
            CHECK( audit.escaped ==
                   Catch::Approx( ( audit.reflected + audit.transmitted ) *
                                  attenuation )
                       .epsilon( 1.e-7 ) );
            CHECK( audit.deposited - audit.wave_absorbed ==
                   Catch::Approx( ( 1 + audit.reflected + audit.transmitted ) *
                                  ( 1 - attenuation ) )
                       .epsilon( 1.e-6 ) );
            CHECK( audit.relative_error < 1.e-12 );
            if ( dx < 1.e-8 && kds == 1. )
            {
                // Incoherent colours see different collision frequencies
                // both in the corona and in the partially transmitting film.
                auto colours = config;
                colours.beams.front().wavelength *= 0.5;
                colours.beams.front().id = 1;
                const auto second = laser::EnergyDeposition( colours ).trace(
                    state, mesh, eos, 0, 1.e-12 );
                colours.beams.push_back( beam );
                const auto both = laser::EnergyDeposition( colours ).trace(
                    state, mesh, eos, 0, 1.e-12 );
                CHECK( both.relative_error < 1.e-12 );
                CHECK( both.deposited ==
                       Catch::Approx( audit.deposited + second.deposited )
                           .epsilon( 1.e-12 ) );
                CHECK(
                    both.wave_absorbed ==
                    Catch::Approx( audit.wave_absorbed + second.wave_absorbed )
                        .epsilon( 1.e-12 ) );
                CHECK( both.escaped ==
                       Catch::Approx( audit.escaped + second.escaped )
                           .epsilon( 1.e-12 ) );
            }
        }
}
#endif

} // namespace test
} // namespace heliosk

//---------------------------------------------------------------------------//
/*!
  \file test_pressure_impulse.cpp
  \brief Optical energy, momentum and simultaneous-pulse recoil on a sphere.
*/
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "laser/pressure_impulse.hpp"
#include "vof/droplet_input.hpp"

namespace heliosk
{
namespace vof
{
namespace illumination
{
//---------------------------------------------------------------------------//
YAML::Node sphere()
{
    return YAML::Load( R"(
mesh: {low_corner: [-1,-1,-1], high_corner: [1,1,1], num_cells: [16,16,16]}
amr: {enable: false, block_cells: [8,8,8]}
phases: {rho_liquid: 1, rho_gas: 0.01, mu_liquid: 0, mu_gas: 0, sigma: 1}
droplet: {center: [0,0,0], radius: 0.5, degree: 6}
laser:
  coupling: pressure_impulse
  latitudes: 32
  azimuths: 64
  pulses:
    - {id: 0, type: gaussian, energy: 8, fwhm: 0.04}
  beams:
    - id: 1
      pulse_id: 0
      grid_type: radial
      num_rays: 32768
      lens_position: [0,0,-2]
      target_position: [0,0,0]
      lens_semi_axes: [1,1]
      target_semi_axes: [1,1]
ablation: {model: empirical, absorptance: 0.5, reference_pressure: 2, reference_intensity: 1, exponent: 1}
time: {end: 0.1}
projection: {}
output: {directory: pulse}
)" );
}
} // namespace illumination

//---------------------------------------------------------------------------//
TEST_CASE( "The laser and prescribed drop impulse cannot drive the same drop",
           "[vof][laser][input]" )
{
    auto node = illumination::sphere();
    auto cfg = readDropletInput( node );
    const auto& pulse = cfg.illumination.pulses.front();
    REQUIRE( pulse.integral( pulse.start, pulse.end ) == Catch::Approx( 8 ) );
    node["droplet"]["propulsion"] = 1;
    REQUIRE_THROWS_AS( readDropletInput( node ), std::invalid_argument );
    node["droplet"]["propulsion"] = 0;
    node["ablation"]["absorptance"] = 1.01;
    REQUIRE_THROWS_AS( readDropletInput( node ), std::invalid_argument );
    node["ablation"]["absorptance"] = 0.2;
    node["laser"]["azimuths"] = 12;
    REQUIRE_THROWS_AS( readDropletInput( node ), std::invalid_argument );
    node["laser"]["azimuths"] = 64;
    node["laser"]["pulses"][0]["peak_power"] = 1;
    REQUIRE_THROWS_AS( readDropletInput( node ), std::runtime_error );
}

//---------------------------------------------------------------------------//
TEST_CASE(
    "Projected area, recoil and optical energy are consistent on all ranks",
    "[vof][laser][mpi]" )
{
    auto cfg = readDropletInput( illumination::sphere() );
    Mesh mesh( MPI_COMM_WORLD, cfg.low, cfg.high, cfg.cells, cfg.periodic, 4,
               cfg.level, cfg.blocks );
    MixtureState state( "target", mesh.localGrid() );
    auto load = [&]()
    {
        return laser::pressureImpulse( cfg.illumination, cfg.optical_surface,
                                       cfg.ablation, cfg.drop,
                                       cfg.properties.rho_liquid, mesh, state );
    };
    const auto profile = load();
    // The sphere covers one quarter of a uniform, collimated aperture.
    REQUIRE( profile.input == Catch::Approx( 8 ) );
    REQUIRE( profile.missed == Catch::Approx( 6 ) );
    REQUIRE( profile.absorbed == Catch::Approx( 1 ) );
    REQUIRE( profile.reflected == Catch::Approx( 1 ) );
    const auto u = profile.field.translation();
    // J = (8 / pi) max(-nz,0). Integrating -J n dA / mass gives 8/pi.
    REQUIRE( u[2] == Catch::Approx( 8 / physics::pi ).epsilon( 0.004 ) );
    REQUIRE( std::hypot( u[0], u[1] ) < 0.002 );
    cfg.optical_surface.absorptance = 0;
    const auto mirror = load();
    REQUIRE( mirror.reflected == Catch::Approx( 2 ) );
    REQUIRE( mirror.absorbed == 0 );
    REQUIRE( mirror.field.translation()[2] == 0 );

    cfg.optical_surface.absorptance = 0.5;
    cfg.optical_surface.use_plic = true;
    initialize( state, mesh, cfg.properties, cfg.drop );
    const auto plic = load();
    REQUIRE( plic.absorbed == Catch::Approx( 1 ).margin( 0.12 ) );
    REQUIRE( plic.field.translation()[2] > 0 );
    REQUIRE( plic.missed + plic.absorbed + plic.reflected ==
             Catch::Approx( plic.input ) );
}

//---------------------------------------------------------------------------//
TEST_CASE( "Recoil sums coincident irradiances before applying a nonlinear law",
           "[vof][laser][mpi]" )
{
    auto cfg = readDropletInput( illumination::sphere() );
    Mesh mesh( MPI_COMM_WORLD, cfg.low, cfg.high, cfg.cells, cfg.periodic, 4,
               cfg.level, cfg.blocks );
    MixtureState state( "target", mesh.localGrid() );
    auto& source = cfg.illumination;
    auto& pulse = source.pulses.front();
    pulse.type = "flat_top";
    pulse.peak_power = 2;
    pulse.end = 1;
    cfg.ablation.exponent = 0.5;
    auto speed = [&]()
    {
        return laser::pressureImpulse( source, cfg.optical_surface,
                                       cfg.ablation, cfg.drop,
                                       cfg.properties.rho_liquid, mesh, state )
            .field.translation()[2];
    };
    const Scalar single = speed();
    REQUIRE( single > 0 );
    auto other = source.beams.front();
    other.id = 2;
    source.beams.push_back( other );
    REQUIRE( speed() == Catch::Approx( std::sqrt( 2. ) * single ) );
    auto later = pulse;
    later.id = 1;
    later.start = 1;
    later.end = 2;
    source.pulses.push_back( later );
    source.beams.back().pulse_id = 1;
    REQUIRE( speed() == Catch::Approx( 2 * single ) );
}

//---------------------------------------------------------------------------//
TEST_CASE( "Optical and recoil modes require representable nonnegative loads",
           "[vof][laser][input]" )
{
    auto node = illumination::sphere();
    auto beam = node["laser"]["beams"][0];
    auto model = node["ablation"];
    beam["azimuthal_modes"] = YAML::Load( "[{m: 7, amplitude: 0.1}]" );
    REQUIRE_THROWS_AS( readDropletInput( node ), std::invalid_argument );
    beam["azimuthal_modes"][0]["m"] = 6;
    model["impulse_modes"] =
        YAML::Load( "[{m: 2, amplitude: 0.8}, {m: 3, amplitude: -0.3}]" );
    REQUIRE_THROWS_AS( readDropletInput( node ), std::invalid_argument );
    model["impulse_modes"][1]["amplitude"] = 0.1;
    model["impulse_modes"][0]["phase"] = ".nan";
    REQUIRE_THROWS_AS( readDropletInput( node ), std::invalid_argument );
    model["impulse_modes"][0]["phase"] = 0.1;
    model["impulse_modes"][0]["m"] = 0;
    REQUIRE_THROWS_AS( readDropletInput( node ), std::invalid_argument );
    model["impulse_modes"][0]["m"] = 1;
    model["impulse_axis"] = YAML::Load( "[0,0,0]" );
    REQUIRE_THROWS_AS( readDropletInput( node ), std::invalid_argument );
    model["impulse_axis"] = YAML::Load( "[0,3,4]" );
    const auto cfg = readDropletInput( node );
    REQUIRE( cfg.ablation.impulse_axis[1] == Catch::Approx( 0.6 ) );
    REQUIRE( cfg.ablation.impulse_axis[2] == Catch::Approx( 0.8 ) );
    REQUIRE( cfg.ablation.impulse_modes.size() == 2 );
    REQUIRE( cfg.illumination.beams.front().azimuthal_modes.front().phase ==
             0 );
}

//---------------------------------------------------------------------------//
TEST_CASE( "Spot harmonics rotate with the beam and preserve its total power",
           "[vof][laser]" )
{
    auto node = illumination::sphere();
    auto beam = node["laser"]["beams"][0];
    beam["lens_position"] = YAML::Load( "[-2,0,0]" );
    beam["azimuthal_modes"] =
        YAML::Load( "[{m: 2, amplitude: 0.4, phase: 1.5707963267948966}, "
                    "{m: 3, amplitude: 0.2}]" );
    const auto cfg = readDropletInput( node );
    REQUIRE( cfg.ablation.impulse_axis[0] == 1 );
    const auto rays = laser::incidentRays( cfg.illumination.beams.front(),
                                           cfg.illumination.random_seed, 0 );
    // Looking along +x, the azimuth runs from +y to +z. The lens and
    // target have equal radii, so their physical angles agree.
    Scalar total = 0, sine = 0, cosine = 0, quadrature = 0;
    for ( const auto& ray : rays )
    {
        const Scalar phi = std::atan2( ray.origin[2], ray.origin[1] );
        total += ray.weight;
        sine += ray.weight * std::sin( 2 * phi );
        cosine += ray.weight * std::cos( 3 * phi );
        quadrature += ray.weight * std::cos( 2 * phi );
    }
    REQUIRE( total == Catch::Approx( 1 ).epsilon( 1.e-12 ) );
    REQUIRE( 2 * sine == Catch::Approx( 0.4 ).margin( 0.001 ) );
    REQUIRE( 2 * cosine == Catch::Approx( 0.2 ).margin( 0.001 ) );
    REQUIRE( std::abs( quadrature ) < 0.001 );
}

//---------------------------------------------------------------------------//
TEST_CASE(
    "Independent pressure modes preserve mean impulse and optical fluence",
    "[vof][laser][mpi]" )
{
    auto node = illumination::sphere();
    node["laser"]["beams"][0]["azimuthal_modes"] =
        YAML::Load( "[{m: 2, amplitude: 0.3}]" );
    node["ablation"]["exponent"] = 0.5;
    node["ablation"]["impulse_axis"] = YAML::Load( "[2,0,0]" );
    node["ablation"]["impulse_modes"] =
        YAML::Load( "[{m: 2, amplitude: 0.4}, "
                    "{m: 3, amplitude: 0.2, phase: 1.5707963267948966}]" );
    auto cfg = readDropletInput( node );
    Mesh mesh( MPI_COMM_WORLD, cfg.low, cfg.high, cfg.cells, cfg.periodic, 4,
               cfg.level, cfg.blocks );
    MixtureState state( "illuminated_drop", mesh.localGrid() );
    const auto& grid = cfg.optical_surface;
    auto load = [&]()
    {
        return laser::pressureImpulse( cfg.illumination, grid, cfg.ablation,
                                       cfg.drop, cfg.properties.rho_liquid,
                                       mesh, state );
    };
    const auto perturbed = load();
    cfg.ablation.impulse_modes.clear();
    const auto base = load();
    REQUIRE( perturbed.input == Catch::Approx( 8 ) );
    REQUIRE( perturbed.absorbed + perturbed.reflected + perturbed.missed ==
             Catch::Approx( perturbed.input ).epsilon( 1.e-11 ) );
    Scalar before = 0, after = 0, expected = 0, optical_error = 0;
    Scalar change = 0, projection_change = 0;
    const auto factor = [&]( int i )
    {
        const auto n = grid.normal( i );
        const Scalar phi = std::atan2( n[2], n[1] );
        return 1 + 0.4 * std::cos( 2 * phi ) + 0.2 * std::sin( 3 * phi );
    };
    for ( int i = 0; i < grid.size(); ++i )
    {
        const auto& a = base.surface[i];
        const auto& b = perturbed.surface[i];
        before += a.impulse;
        after += b.impulse;
        expected += factor( i ) * a.impulse;
        optical_error += std::abs( a.incident - b.incident ) +
                         std::abs( a.absorbed - b.absorbed );
        change += std::abs( b.impulse - a.impulse );
        const auto n = grid.normal( i );
        projection_change +=
            std::abs( perturbed.field.value( n ) - base.field.value( n ) );
    }
    REQUIRE( before > 0 );
    REQUIRE( after == Catch::Approx( before ).epsilon( 1.e-12 ) );
    REQUIRE( optical_error == 0 );
    REQUIRE( change > 0.01 * before );
    REQUIRE( projection_change > 0.01 * before );
    Scalar deviation = 0;
    for ( int i = 0; i < grid.size(); ++i )
        deviation += std::abs( perturbed.surface[i].impulse -
                               base.surface[i].impulse * factor( i ) * before /
                                   expected );
    REQUIRE( deviation < 1.e-12 * before );
}
} // namespace vof
} // namespace heliosk

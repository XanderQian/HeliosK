#include "laser/optics.hpp"
#include "laser/plasma_state.hpp"
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <cmath>

using namespace heliosk;

TEST_CASE( "SI critical density and electron collision frequency",
           "[laser][physics]" )
{
    CHECK( laser::criticalDensity( 1.0e-6 ) ==
           Catch::Approx( 1.1148542e27 ).epsilon( 2.0e-6 ) );
    const Scalar temperature =
        100.0 * physics::elementary_charge / physics::boltzmann;
    CHECK( laser::collisionFrequency( 1.0e26, temperature, 1.0, 10.0 ) ==
           Catch::Approx( 2.9063e12 ).epsilon( 5.0e-4 ) );
    CHECK( laser::collisionFrequency( 0.0, temperature, 1.0, 10.0 ) == 0.0 );
}

TEST_CASE( "Parabolic crossings include an exit through the entry face",
           "[laser][physics]" )
{
    CHECK( laser::positiveRoot( -1.0, 1.0, 0.0, 1.0, 1.0e-12 ) ==
           Catch::Approx( 1.0 ) );
    CHECK( laser::positiveRoot( 0.0, 1.0, -2.0, 1.0, 1.0e-12 ) ==
           Catch::Approx( 2.0 ) );
    CHECK( laser::positiveRoot( 1.0, 0.0, -1.0, 1.0, 1.0e-12 ) ==
           Catch::Approx( 1.0 ) );
    Scalar normal = physics::light_speed;
    CHECK( laser::snell( normal, 0.25, 0.25, 1.0 ) );
    CHECK( normal ==
           Catch::Approx( physics::light_speed * std::sqrt( 0.75 ) ) );
    CHECK_FALSE( laser::snell( normal, 1.0, 1.25, 1.0 ) );
    CHECK( normal < 0.0 );
}

TEST_CASE( "Single temperature composition uses SI pressure and density",
           "[laser][physics]" )
{
    laser::PlasmaConfig material;
    const Scalar ni = 1.0e25, temperature = 1.0e6;
    const auto p = laser::plasmaState(
        ni * material.atomic_mass_A * physics::atomic_mass,
        ( 1.0 + material.ionization_Z ) * ni * physics::boltzmann * temperature,
        material );
    CHECK( p.electron_density == Catch::Approx( 6.0e25 ) );
    CHECK( p.electron_temperature == Catch::Approx( temperature ) );
}

TEST_CASE( "Pulse integration clips support and preserves a triangle's energy",
           "[laser][pulse]" )
{
    laser::Pulse p;
    p.points = { { 0.0, 0.0 }, { 1.0, 2.0 }, { 2.0, 0.0 } };
    CHECK( p.integral( -1.0, 3.0 ) == Catch::Approx( 2.0 ) );
    CHECK( p.integral( 0.25, 1.75 ) == Catch::Approx( 1.875 ) );
    CHECK( p.nextEvent( 1.0 ) == 2.0 );
    p.type = "flat_top";
    p.start = 1.0;
    p.end = 2.0;
    p.peak_power = 3.0;
    CHECK( p.integral( 0.0, 3.0 ) == 3.0 );
    p.type = "gaussian";
    p.start = -8.0;
    p.end = 8.0;
    p.center = 0.0;
    p.sigma = 1.0;
    p.peak_power = 1.0;
    CHECK( p.integral( -8.0, 8.0 ) ==
           Catch::Approx( std::sqrt( 2.0 * physics::pi ) ) );
}

TEST_CASE( "Laser input rejects unsupported modes and missing units",
           "[laser][input]" )
{
    CHECK_FALSE(
        laser::parseLaserInput( YAML::Load( "case: sod" ), 1.4 ).enabled );
    CHECK_THROWS(
        laser::parseLaserInput( YAML::Load( "laser: {enabled: true}" ), 1.4 ) );
    CHECK_THROWS( laser::parseLaserInput(
        YAML::Load( "units: {system: SI}\nplasma: {model: ideal_1t}\nlaser: "
                    "{enabled: true, scheme: cipprt}" ),
        1.4 ) );
}

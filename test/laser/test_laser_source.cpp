//---------------------------------------------------------------------------//
/*!
  \file test_laser_source.cpp
  \brief Check the incident light before either solver interacts with matter.
*/
#include "laser/laser_source.hpp"
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <stdexcept>

namespace heliosk
{
namespace test
{
//---------------------------------------------------------------------------//
TEST_CASE( "Shared aperture sampling conserves pulse energy and replays a step",
           "[laser][source]" )
{
    auto node = YAML::Load( R"(
random_seed: 42
pulses:
  - {id: 3, type: gaussian, energy: 0.007, fwhm: 1.0e-8, start: 1.0e-9}
beams:
  - {id: 2, pulse_id: 3, num_rays: 32, grid_type: statistical, profile: gaussian}
)" );
    auto beam = node["beams"][0];
    std::array<Scalar, Dim> position{};
    position[0] = -1;
    beam["lens_position"] = position;
    position[0] = 1;
    beam["target_position"] = position;
    std::array<Scalar, Dim - 1> axes;
    axes.fill( 0.2 );
    beam["lens_semi_axes"] = axes;
    beam["target_semi_axes"] = axes;

    laser::LaserSource source;
    laser::parseBeams( node, source );
    REQUIRE( source.random_seed == 42 );
    REQUIRE( source.pulses.size() == 1 );
    REQUIRE( source.beams.size() == 1 );
    const auto& pulse = source.pulses.front();
    const Scalar energy = pulse.integral( pulse.start, pulse.center ) +
                          pulse.integral( pulse.center, pulse.end );
    CHECK( energy == Catch::Approx( 0.007 ).epsilon( 1.e-12 ) );

    const auto sample = [&]( int step )
    {
        return laser::incidentRays( source.beams.front(), source.random_seed,
                                    step );
    };
    const auto rays = sample( 0 );
    const auto replay = sample( 0 );
    const auto next = sample( 1 );
    REQUIRE( rays.size() == 32 );
    REQUIRE( replay.size() == rays.size() );
    REQUIRE( next.size() == rays.size() );
    CHECK( rays.front().origin != next.front().origin );
    Scalar incident = 0;
    for ( std::size_t i = 0; i < rays.size(); ++i )
    {
        CHECK( rays[i].origin == replay[i].origin );
        CHECK( rays[i].weight == replay[i].weight );
        CHECK( rays[i].weight > 0 );
        CHECK( rays[i].direction[0] == Catch::Approx( 1.0 ) );
        incident += energy * rays[i].weight;
    }
    CHECK( incident == Catch::Approx( 0.007 ).epsilon( 1.e-12 ) );

    // The legacy peak-power form describes the same finite pulse.
    auto legacy = node["pulses"][0];
    legacy["peak_power"] = pulse.peak_power;
    legacy["sigma"] = pulse.sigma;
    legacy["center"] = pulse.center;
    legacy["end"] = pulse.end;
    laser::LaserSource explicit_power;
    CHECK_THROWS_AS( laser::parseBeams( node, explicit_power ),
                     std::runtime_error );
    legacy.remove( "energy" );
    legacy.remove( "fwhm" );
    laser::parseBeams( node, explicit_power );
    const auto& other = explicit_power.pulses.front();
    CHECK( other.integral( pulse.start, pulse.end ) ==
           Catch::Approx( energy ).epsilon( 1.e-12 ) );
    beam["pulse_id"] = 99;
    CHECK_THROWS_AS( laser::parseBeams( node, explicit_power ),
                     std::runtime_error );
}

} // namespace test
} // namespace heliosk

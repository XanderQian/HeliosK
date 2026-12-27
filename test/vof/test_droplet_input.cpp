//---------------------------------------------------------------------------//
/*!
  \file test_droplet_input.cpp
  \brief VOF pressure solver selection and legacy input validation.
*/
#include <catch2/catch_test_macros.hpp>

#include "vof/droplet_input.hpp"

namespace heliosk
{
namespace vof
{

//---------------------------------------------------------------------------//
TEST_CASE( "VOF pressure accepts HYPRE and legacy solver names on odd blocks",
           "[vof][input][hypre]" )
{
    auto root = YAML::Load( R"(
mesh: {low_corner: [0,0,0], high_corner: [1,1,1], num_cells: [18,18,18]}
amr: {enable: false, block_cells: [9,9,9]}
phases: {rho_liquid: 1000, rho_gas: 1, mu_liquid: 0, mu_gas: 0, sigma: 1}
droplet: {center: [0.5,0.5,0.5], radius: 0.2}
time: {end: 1}
projection: {tolerance: 1.e-11, max_iterations: 700}
output: {directory: static_drop}
)" );
    const auto defaults = readDropletInput( root );
    REQUIRE( defaults.tolerance == 1.e-11 );
    REQUIRE( defaults.iterations == 700 );

    auto projection = root["projection"];
    projection["solver"] = "hypre_pcg";
    projection["preconditioner"] = "boomeramg";
    REQUIRE_NOTHROW( readDropletInput( root ) );
    projection["solver"] = "pcg";
    projection["preconditioner"] = "default";
    REQUIRE_NOTHROW( readDropletInput( root ) );

    projection["solver"] = "unknown";
    REQUIRE_THROWS_AS( readDropletInput( root ), std::invalid_argument );
    projection["solver"] = "pcg";
    projection["preconditioner"] = "unknown";
    REQUIRE_THROWS_AS( readDropletInput( root ), std::invalid_argument );

    projection["preconditioner"] = "mlmg";
    REQUIRE_NOTHROW( readDropletInput( root ) );
    for ( const char* removed : { "{}", "{cycle: V}" } )
    {
        projection["mlmg"] = YAML::Load( removed );
        REQUIRE_THROWS_AS( readDropletInput( root ), std::invalid_argument );
    }
}

} // namespace vof
} // namespace heliosk

//---------------------------------------------------------------------------//
/*!
  \file test_droplet_input.cpp
  \brief VOF pressure solver selection and symmetric cycle controls.
*/
#include <catch2/catch_test_macros.hpp>

#include "vof/droplet_input.hpp"

namespace heliosk
{
namespace vof
{

//---------------------------------------------------------------------------//
TEST_CASE( "VOF pressure input enforces a symmetric multigrid cycle",
           "[vof][input][mlmg]" )
{
    auto root = YAML::Load( R"(
mesh: {low_corner: [0,0,0], high_corner: [1,1,1], num_cells: [16,16,16]}
amr: {enable: false, block_cells: [8,8,8]}
phases: {rho_liquid: 1000, rho_gas: 1, mu_liquid: 0, mu_gas: 0, sigma: 1}
droplet: {center: [0.5,0.5,0.5], radius: 0.2}
time: {end: 1}
projection: {tolerance: 1.e-11, max_iterations: 700}
output: {directory: static_drop}
)" );
    REQUIRE_FALSE( readDropletInput( root ).multigrid.enabled );
    auto projection = root["projection"];
    projection["solver"] = "pcg";
    projection["preconditioner"] = "mlmg";
    const auto defaults = readDropletInput( root );
    REQUIRE( defaults.multigrid.enabled );
    REQUIRE( defaults.tolerance == 1.e-11 );
    REQUIRE( defaults.iterations == 700 );
    REQUIRE( defaults.multigrid.smoother == linear::Relaxation::Jacobi );
    REQUIRE( defaults.multigrid.prolongation ==
             linear::Prolongation::Smoothed );
    REQUIRE( defaults.multigrid.cuda_graph );

    projection["mlmg"] = YAML::Load( R"(
cycle: V
bottom_solver: direct
smoother: chebyshev
pre_smooth: 2
post_smooth: 2
prolongation: constant
cuda_graph: false
)" );
    const auto mg = readDropletInput( root ).multigrid;
    REQUIRE( mg.smoother == linear::Relaxation::Chebyshev );
    REQUIRE( mg.sweeps == 2 );
    REQUIRE( mg.prolongation == linear::Prolongation::Constant );
    REQUIRE_FALSE( mg.cuda_graph );

    for ( const char* invalid :
          { "{cycle: W}", "{pre_smooth: 0}", "{post_smooth: 2}",
            "{bottom_solver: inexact}", "{smoother: unknown}",
            "{prolongation: minmod}", "{pre_sweeps: 2}" } )
    {
        projection["mlmg"] = YAML::Load( invalid );
        REQUIRE_THROWS_AS( readDropletInput( root ), std::invalid_argument );
    }
    projection["mlmg"] = YAML::Load( "{}" );
    projection["preconditioner"] = "default";
    REQUIRE_THROWS_AS( readDropletInput( root ), std::invalid_argument );
    projection.remove( "mlmg" );
    REQUIRE_FALSE( readDropletInput( root ).multigrid.enabled );
    projection["preconditioner"] = "unknown";
    REQUIRE_THROWS_AS( readDropletInput( root ), std::invalid_argument );
    projection["preconditioner"] = "mlmg";
    projection["solver"] = "unknown";
    REQUIRE_THROWS_AS( readDropletInput( root ), std::invalid_argument );
    projection["solver"] = "pcg";
    root["mesh"]["num_cells"] = YAML::Load( "[18,18,18]" );
    root["amr"]["block_cells"] = YAML::Load( "[9,9,9]" );
    REQUIRE_THROWS_AS( readDropletInput( root ), std::invalid_argument );
    projection["preconditioner"] = "default";
    REQUIRE_FALSE( readDropletInput( root ).multigrid.enabled );
}

} // namespace vof
} // namespace heliosk

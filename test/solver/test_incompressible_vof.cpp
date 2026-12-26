//---------------------------------------------------------------------------//
/*!
  \file test_incompressible_vof.cpp
  \brief Input validation and Young-Laplace pressure from numerical curvature.
*/
#include <cmath>
#include <iostream>

#include <catch2/catch_test_macros.hpp>

#include "vof/curvature.hpp"
#include "vof/droplet_input.hpp"
#include "vof/pressure_projection.hpp"
#include "vof/refinement.hpp"

namespace heliosk
{
namespace vof
{

//---------------------------------------------------------------------------//
TEST_CASE( "VOF inputs reject unphysical coefficients and incompatible mesh",
           "[vof][input]" )
{
    auto node = YAML::Load( R"(
mesh: {low_corner: [0,0,0], high_corner: [1,1,1], num_cells: [16,16,16]}
amr: {enable: false, block_cells: [8,8,8]}
phases: {rho_liquid: 10, rho_gas: 1, mu_liquid: 0, mu_gas: 0, sigma: 1}
droplet: {center: [0.5,0.5,0.5], radius: 0.2}
time: {end: 1}
projection: {}
output: {directory: static_drop}
)" );
    REQUIRE( readDropletInput( node ).level == 0 );
    REQUIRE_FALSE( readDropletInput( node ).geometry.enabled );
    auto adaptive = YAML::Clone( node );
    auto amr = adaptive["amr"];
    amr["geometry"] =
        YAML::Load( "{axis: x, film_cells: 5, ligament_cells: 12}" );
    REQUIRE_THROWS_AS( readDropletInput( adaptive ), std::invalid_argument );
    amr["enable"] = true;
    amr["max_level"] = 2;
    const auto cfg = readDropletInput( adaptive ).geometry;
    REQUIRE( cfg.enabled );
    REQUIRE( cfg.axis == 0 );
    REQUIRE( cfg.interface_level == 1 );
    REQUIRE( cfg.film_cells == 5 );
    REQUIRE( cfg.rim_cells == 8 );
    REQUIRE( cfg.ligament_cells == 12 );
    REQUIRE( cfg.neck_cells == 0 );
    REQUIRE_FALSE( cfg.predictive );
    REQUIRE( cfg.film_level == -1 );
    REQUIRE( cfg.pre_refine_thickness == 0 );
    amr["geometry"]["pre_refine_thickness"] = 16.e-6;
    REQUIRE( readDropletInput( adaptive ).geometry.pre_refine_thickness ==
             16.e-6 );
    amr["geometry"].remove( "pre_refine_thickness" );
    amr["geometry"]["neck_cells"] = 16;
    amr["geometry"]["structure_level"] = 1;
    adaptive["output"]["geometry_interval"] = 4;
    REQUIRE( readDropletInput( adaptive ).geometry.neck_cells == 16 );
    REQUIRE( readDropletInput( adaptive ).geometry.structure_level == 1 );
    REQUIRE( readDropletInput( adaptive ).geometry_interval == 4 );
    auto levels = YAML::Clone( adaptive );
    levels["amr"]["max_level"] = 7;
    levels["amr"]["geometry"] = YAML::Load(
        "{interface_level: 3, structure_level: 4, film_level: 6, rim_level: 5, "
        "ligament_level: 6, neck_level: 7, neck_cells: 12, predictive: true}" );
    const auto limits = readDropletInput( levels ).geometry;
    REQUIRE( limits.predictive );
    REQUIRE( limits.film_level == 6 );
    REQUIRE( limits.rim_level == 5 );
    REQUIRE( limits.ligament_level == 6 );
    REQUIRE( limits.neck_level == 7 );
    for ( const std::string& invalid :
          { "{axis: r}",
            "{interface_level: 2}",
            "{interface_level: -1}",
            "{film_cells: 0}",
            "{rim_cells: -3}",
            "{ligament_cells: 0}",
            "{hysteresis: 0.9}",
            "{hysteresis: .nan}",
            "{fllm_cells: 3}",
            "{film_level: -2}",
            "{rim_level: 0}",
            "{ligament_level: 3}",
            "{neck_level: 3}",
            "{structure_level: 0}",
            "{structure_level: 3}",
            "{neck_cells: -1}",
            "{neck_cells: 4}",
            "{pre_refine_thickness: -1}",
            "{pre_refine_thickness: .nan}",
            "{structure_level: 1, pre_refine_thickness: 1}" } )
    {
        amr["geometry"] = YAML::Load( invalid );
        REQUIRE_THROWS_AS( readDropletInput( adaptive ),
                           std::invalid_argument );
    }
    REQUIRE( readDropletInput( node ).fragment_interval == 0 );
    REQUIRE( readDropletInput( node ).checkpoint_interval == 0 );
    REQUIRE( readDropletInput( node ).restart.empty() );
    auto segment = YAML::Clone( node );
    segment["time"]["segment_steps"] = 4;
    REQUIRE_THROWS_AS( readDropletInput( segment ), std::invalid_argument );
    segment["output"]["checkpoint_interval"] = 2;
    segment["restart"] = "previous/chk00000012.hkv";
    const auto resume = readDropletInput( segment );
    REQUIRE( resume.segment_steps == 4 );
    REQUIRE( resume.checkpoint_keep == 2 );
    REQUIRE( resume.restart == "previous/chk00000012.hkv" );
    segment["output"]["checkpoint_keep"] = 0;
    REQUIRE_THROWS_AS( readDropletInput( segment ), std::invalid_argument );
    segment["output"]["checkpoint_keep"] = 3;
    segment["output"]["checkpoint_interval"] = -1;
    REQUIRE_THROWS_AS( readDropletInput( segment ), std::invalid_argument );
    segment["output"]["checkpoint_interval"] = 1;
    segment["restart"] = "";
    REQUIRE_THROWS_AS( readDropletInput( segment ), std::invalid_argument );
    node["output"]["geometry_interval"] = 1;
    REQUIRE_THROWS_AS( readDropletInput( node ), std::invalid_argument );
    node["output"]["geometry_interval"] = -1;
    REQUIRE_THROWS_AS( readDropletInput( node ), std::invalid_argument );
    node["output"].remove( "geometry_interval" );
    node["output"]["plot_interval"] = 20;
    REQUIRE( readDropletInput( node ).fragment_interval == 20 );
    node["output"]["fragment_interval"] = 1;
    REQUIRE( readDropletInput( node ).fragment_interval == 1 );
    REQUIRE( readDropletInput( node ).output.plot_interval == 20 );
    auto plot = YAML::Clone( node );
    plot["output"]["format"] = "hdf5";
    plot["output"]["merge_blocks"] = true;
    plot["output"]["asynchronous"] = true;
    const auto output = readDropletInput( plot ).output;
    REQUIRE( output.format == io::PlotFormat::Hdf5 );
    REQUIRE( output.merge_blocks );
    REQUIRE( output.asynchronous );
    REQUIRE( output.plot_interval == 20 );
    plot["output"]["format"] = "invalid";
    REQUIRE_THROWS_AS( readDropletInput( plot ), std::invalid_argument );
    node["output"]["fragment_interval"] = -1;
    REQUIRE_THROWS_AS( readDropletInput( node ), std::invalid_argument );
    node["output"]["fragment_interval"] = 0;
    REQUIRE( readDropletInput( node ).fragment_interval == 0 );
    node["mesh"]["num_cells"][2] = 32;
    REQUIRE_THROWS_AS( readDropletInput( node ), std::invalid_argument );
    node["mesh"]["num_cells"][2] = 16;
    node["phases"]["rho_gas"] = 0;
    REQUIRE_THROWS_AS( readDropletInput( node ), std::invalid_argument );
    node["phases"]["rho_gas"] = 1;
    node["time"]["cfl"] = 0.75;
    REQUIRE_THROWS_AS( readDropletInput( node ), std::invalid_argument );
    node["time"]["cfl"] = 0.4;
    node["droplet"]["impluse"] = 42;
    REQUIRE_THROWS_AS( readDropletInput( node ), std::invalid_argument );
}

//---------------------------------------------------------------------------//
TEST_CASE( "Static sphere pressure from the computed height curvature",
           "[vof][capillary][mpi]" )
{
    Mesh mesh( MPI_COMM_WORLD, { -1, -1, -1 }, { 1, 1, 1 }, { 32, 32, 32 },
               { false, false, false }, 4, 1, { 8, 8, 8 } );
    const PhaseProperties properties{ 1000, 1, 0, 0, 1 };
    InitialCondition drop;
    drop.radius = 0.26;
    refineInitial( mesh, drop, 6 );
    MixtureState state( "static", mesh.localGrid() );
    Cells<1> pressure( "pressure", mesh.localGrid() ),
        kappa( "curvature", mesh.localGrid() );
    Faces<1> velocity( mesh.localGrid() );
    const auto h = mesh.blockCellSizes<Kokkos::HostSpace>();
    const auto low = mesh.blockLowCorners<Kokkos::HostSpace>();
    Kokkos::deep_copy( pressure.view(), Scalar( 0 ) );
    initialize( state, mesh, properties, drop );
    Cells<3> patch( "sphere_geometry", mesh.localGrid() );
    const auto methods = computeCurvature( state, mesh, kappa, patch );
    PressureProjection projection( mesh );
    constexpr Scalar dt = 0.001;
    projection.project( state, pressure, kappa, velocity, properties, dt,
                        1.e-12, 1000 );
    const auto p = Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(),
                                                        pressure.view() );
    const auto faces = faceViews( velocity );
    const std::array w{
        Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(), faces[0] ),
        Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(), faces[1] ),
        Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(), faces[2] ) };
    Scalar result[4] = {}, peak = 0;
    for ( int b = 0; b < mesh.numLocalBlocks(); ++b )
        for ( int i = 4; i < 12; ++i )
            for ( int j = 4; j < 12; ++j )
                for ( int z = 4; z < 12; ++z )
                {
                    Scalar r2 = 0;
                    for ( int d = 0; d < 3; ++d )
                    {
                        const int ijk[3] = { i, j, z };
                        const Scalar x =
                            low( b, d ) + ( ijk[d] - 3.5 ) * h( b, d );
                        r2 += x * x;
                        peak =
                            std::max( peak, std::abs( w[d]( b, i, j, z, 0 ) ) );
                    }
                    const Scalar radius = std::sqrt( r2 ) / drop.radius;
                    const Scalar dv = std::pow( h( b, 0 ), 3 );
                    if ( radius < 0.6 || radius > 2 )
                    {
                        const int offset = radius > 2 ? 2 : 0;
                        result[offset] += p( b, i, j, z, 0 ) * dv;
                        result[offset + 1] += dv;
                    }
                }
    MPI_Allreduce( MPI_IN_PLACE, result, 4, MPI_DOUBLE, MPI_SUM,
                   MPI_COMM_WORLD );
    MPI_Allreduce( MPI_IN_PLACE, &peak, 1, MPI_DOUBLE, MPI_MAX,
                   MPI_COMM_WORLD );
    const Scalar jump = result[0] / result[1] - result[2] / result[3];
    const Scalar error =
        std::abs( jump * drop.radius / ( 2 * properties.sigma ) - 1 );
    if ( mesh.globalGrid()->commRank() == 0 )
        std::cout << "Young-Laplace relative error=" << error
                  << " peak face speed=" << peak << '\n';
    long long fallback = methods[NormalDivergence];
    MPI_Allreduce( MPI_IN_PLACE, &fallback, 1, MPI_LONG_LONG_INT, MPI_SUM,
                   MPI_COMM_WORLD );
    REQUIRE( fallback == 0 );
    REQUIRE( error < 0.005 );
    REQUIRE( peak < 1.e-5 );
}

} // namespace vof
} // namespace heliosk

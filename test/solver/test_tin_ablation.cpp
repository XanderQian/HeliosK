//---------------------------------------------------------------------------//
/*!
  \file test_tin_ablation.cpp
  \brief Axisymmetric coupling of FEOS hydrodynamics, laser and gray FLD.
*/
#include "solver/compressible_flow.hpp"

#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>
#include <yaml-cpp/yaml.h>

namespace tin_ablation
{
using namespace heliosk;

//---------------------------------------------------------------------------//
TEST_CASE( "FEOS tin has one atomic weight for optics and conduction",
           "[solver][feos][laser]" )
{
    auto doc =
        YAML::LoadFile( HELIOSK_SOURCE_DIR "/examples/tin_feos_6mJ_2d.yaml" );
    doc["plasma"].remove( "atomic_mass_A" );
    auto light = laser::parseLaserInput( doc, 0 );
    CHECK( light.plasma.atomic_mass_A == physics::tin_atomic_weight );
    doc["plasma"]["atomic_mass_A"] = 59.345;
    REQUIRE_THROWS_WITH(
        laser::parseLaserInput( doc, 0 ),
        Catch::Matchers::ContainsSubstring( "atomic_mass_A" ) );
    light.plasma.atomic_mass_A = 59.345;
    CHECK_THROWS_AS( laser::EnergyDeposition{ light }, std::invalid_argument );
}

//---------------------------------------------------------------------------//
TEST_CASE(
    "Changing the tin specific energy datum preserves the heating history",
    "[solver][feos][laser][mpi]" )
{
    auto doc =
        YAML::LoadFile( HELIOSK_SOURCE_DIR "/examples/tin_feos_6mJ_2d.yaml" );
    doc["eos"]["table"] = HELIOSK_SOURCE_DIR "/data/feos/sn_pte.bin";
    doc["mesh"]["ncells"] = std::array{ 100, 32 };
    doc["laser"]["pulses"][0]["peak_time"] = 0.;
    doc["laser"]["beams"][0]["num_rays"] = 512;
    doc["laser"].remove( "diagnostics" );
    doc.remove( "radiation" );
    auto cfg = io::parseInputString( YAML::Dump( doc ) );

    // SnPTE01 contains three critical values, four axes and five quantities
    // per state. Shift only the second quantity (specific energy in J/kg).
    const auto& eos = cfg.eos_params;
    const auto count = 3 + eos.nr + 3 * eos.nt + 5 * eos.nr * eos.nt;
    std::vector<Scalar> table( count );
    std::ifstream file( cfg.eos_table, std::ios::binary );
    char header[16];
    file.read( header, sizeof( header ) );
    file.read( reinterpret_cast<char*>( table.data() ),
               count * sizeof( Scalar ) );
    REQUIRE( file.good() );
    for ( int i = 3 + eos.nr + 3 * eos.nt + 1; i < count; i += 5 )
        table[i] += 1.e5;
    int rank;
    MPI_Comm_rank( MPI_COMM_WORLD, &rank );
    const auto stamp =
        std::chrono::steady_clock::now().time_since_epoch().count();
    const auto path = std::filesystem::temp_directory_path() /
                      ( "tin_energy_" + std::to_string( rank ) + "_" +
                        std::to_string( stamp ) );
    std::ofstream out( path, std::ios::binary );
    out.write( header, sizeof( header ) );
    out.write( reinterpret_cast<const char*>( table.data() ),
               count * sizeof( Scalar ) );
    out.close();
    REQUIRE( out.good() );
    solver::CompressibleFlow reference( MPI_COMM_WORLD, cfg );
    cfg.eos_params = EOSType::load( path.string() );
    std::filesystem::remove( path );
    solver::CompressibleFlow shifted( MPI_COMM_WORLD, cfg );
    for ( auto* flow : { &reference, &shifted } )
        flow->evolve( cfg.max_time, cfg.cfl, {}, 3 );
    REQUIRE( reference.depositedEnergy() > 0 );
    CHECK( shifted.time() ==
           Catch::Approx( reference.time() ).epsilon( 1.e-7 ) );
    CHECK( shifted.depositedEnergy() ==
           Catch::Approx( reference.depositedEnergy() ).epsilon( 1.e-7 ) );
    CHECK( shifted.ablation().peak_temperature ==
           Catch::Approx( reference.ablation().peak_temperature )
               .epsilon( 1.e-7 ) );
}

//---------------------------------------------------------------------------//
TEST_CASE( "A tin droplet exchanges energy with light and the vacuum",
           "[solver][feos][axisymmetric]" )
{
    const std::string root = HELIOSK_SOURCE_DIR;
    auto document = YAML::LoadFile( root + "/examples/tin_feos_6mJ_2d.yaml" );
    document["eos"]["table"] = root + "/data/feos/sn_pte.bin";
    document["mesh"]["ncells"] = std::array{ 100, 32 };
    auto laser = document["laser"];
    laser["pulses"][0]["peak_time"] = 0.0;
    laser["beams"][0]["num_rays"] = 512;
    laser.remove( "diagnostics" );
    auto radiation = document["radiation"];
    radiation.remove( "opacity_table" );
    radiation["groups"] = 1;
    radiation["gray_opacity"] = 100.;
    const auto cfg = io::parseInputString( YAML::Dump( document ) );
    REQUIRE( cfg.axisymmetric );
    REQUIRE( cfg.laser.hybrid_helmholtz );
    const auto& pulse = cfg.laser.pulses.front();
    REQUIRE( pulse.integral( pulse.start, pulse.end ) ==
             Catch::Approx( 6.e-3 ) );
    REQUIRE( pulse.integral( 0, pulse.end ) == Catch::Approx( 3.e-3 ) );

    solver::CompressibleFlow flow( MPI_COMM_WORLD, cfg );
    const auto initial = flow.ablation();
    REQUIRE( initial.radiation > 0 );
    flow.evolve( cfg.max_time, cfg.cfl, {}, 3 );
    const auto final = flow.ablation();
    REQUIRE( flow.stepCount() == 3 );
    CHECK( flow.depositedEnergy() > 0 );
    CHECK( flow.depositedEnergy() < pulse.integral( 0, flow.time() ) );
    CHECK( final.mass == Catch::Approx( initial.mass ).epsilon( 1.e-11 ) );
    CHECK( final.exterior_mass > initial.exterior_mass );
    CHECK( final.radiation > 0 );
    CHECK( final.escaped > 0 );
    CHECK( final.energy - initial.energy + final.outflow + final.radiation -
               initial.radiation + final.escaped ==
           Catch::Approx( flow.depositedEnergy() ).epsilon( 1.e-8 ) );
}
} // namespace tin_ablation

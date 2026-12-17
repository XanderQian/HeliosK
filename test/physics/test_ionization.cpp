/*! \file test_ionization.cpp
    \brief Mean-charge limits, SI conversion and device evaluation.
*/
#include "physics/ionization.hpp"
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <cmath>

using namespace heliosk;

TEST_CASE(
    "Thomas-Fermi charge has the cold density limit and ionization bounds",
    "[physics][multiphase][ionization]" )
{
    const Scalar rho = 6980.0, mass = 118.71;
    const Scalar x =
        14.3139 * std::pow( rho / ( 1000.0 * mass * 50.0 ), 0.6624 );
    const Scalar cold = 50.0 * x / ( 1.0 + x + std::sqrt( 1.0 + 2.0 * x ) );
    CHECK( physics::thomasFermiCharge( rho, 0.0, mass, 50 ) ==
           Catch::Approx( cold ) );
    CHECK( physics::thomasFermiCharge( 0.0, 1.0e6, mass, 50 ) == 0.0 );
    CHECK( physics::thomasFermiCharge( rho, -1.0, mass, 50 ) == 0.0 );
    CHECK( physics::thomasFermiCharge( rho, 1.0e12, mass, 50 ) > 49.0 );
    CHECK( physics::thomasFermiCharge( rho, 1.0e6, mass, 50 ) >
           physics::thomasFermiCharge( rho, 1.0e5, mass, 50 ) );
    CHECK( physics::thomasFermiCharge( rho, 1.0e5, mass, 50 ) >
           physics::thomasFermiCharge( rho, 593.0, mass, 50 ) );
    CHECK( physics::thomasFermiCharge( rho, 0.0, mass, 50 ) >
           physics::thomasFermiCharge( rho / 100.0, 0.0, mass, 50 ) );
    Kokkos::View<Scalar*> charge( "tin_charge", 16 );
    Kokkos::parallel_for(
        "tin_ionization", 16, KOKKOS_LAMBDA( int i ) {
            const Scalar density = i < 8 ? 10.0 : 6980.0;
            const Scalar temperature = Kokkos::pow( 10.0, i % 8 + 1.0 );
            charge( i ) =
                physics::thomasFermiCharge( density, temperature, 118.71, 50 );
        } );
    const auto host =
        Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace{}, charge );
    for ( int i = 0; i < 16; ++i )
    {
        CHECK( std::isfinite( host( i ) ) );
        CHECK( host( i ) >= 0.0 );
        CHECK( host( i ) <= 50.0 );
    }
}

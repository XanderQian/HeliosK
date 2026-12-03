#include <catch2/catch_test_macros.hpp>
#include <catch2/catch_approx.hpp>

#include "model/eos/idealgas.hpp"

using heliosk::Scalar;
using heliosk::model::eos::IdealGas;

TEST_CASE( "IdealGas thermodynamic relations", "[model][eos]" )
{
    const IdealGas::Params params{ 1.4 };
    const Scalar rho = 1.2;
    const Scalar p = 2.0;
    const Scalar rho_e = p / 0.4; // = 5.0

    REQUIRE( IdealGas::valid( params ) );
    REQUIRE( IdealGas::internalEnergy( rho, p, params ) ==
             Catch::Approx( rho_e ) );
    REQUIRE( IdealGas::pressure( rho, rho_e, params ) ==
             Catch::Approx( p ) );
    REQUIRE( IdealGas::soundSpeedSquared( rho, p, params ) ==
             Catch::Approx( 1.4 * p / rho ) );
}

TEST_CASE( "IdealGas parameter validation", "[model][eos]" )
{
    REQUIRE( IdealGas::valid( { 1.4 } ) );
    REQUIRE_FALSE( IdealGas::valid( { 1.0 } ) );
    REQUIRE_FALSE( IdealGas::valid( { 0.5 } ) );
}

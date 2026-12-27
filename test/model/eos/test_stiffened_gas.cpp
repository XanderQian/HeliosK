//---------------------------------------------------------------------------//
/*!
  \file test_stiffened_gas.cpp
  \brief Stiffened-gas thermodynamics in compression and tension.
*/
#include "model/eos/stiffened_gas.hpp"

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <limits>

using heliosk::Scalar;
using heliosk::model::eos::StiffenedGas;

static_assert( heliosk::model::eos::EquationOfState<StiffenedGas> );

TEST_CASE( "Stiffened-gas acoustic pressure includes the material offset",
           "[model][multiphase][eos]" )
{
    constexpr StiffenedGas::Params water{ 4.4, 6.0e8 };
    constexpr Scalar rho = 1000.0;
    for ( const Scalar pressure : { -3.5e6, 0.0, 1.0e5 } )
    {
        CAPTURE( pressure );
        const Scalar rho_e =
            StiffenedGas::internalEnergy( rho, pressure, water );
        CHECK( StiffenedGas::pressure( rho, rho_e, water ) ==
               Catch::Approx( pressure ).margin( 1.0e-6 ) );
        CHECK( StiffenedGas::soundSpeedSquared( rho, pressure, water ) ==
               Catch::Approx( 4.4 * ( pressure + 6.0e8 ) / rho ) );
    }
    CHECK( StiffenedGas::soundSpeedSquared( rho, -water.pressure_offset,
                                            water ) == 0.0 );
}

TEST_CASE(
    "Stiffened gas rejects zero acoustic pressure after energy inversion",
    "[model][multiphase][eos][positivity]" )
{
    constexpr StiffenedGas::Params water{ 4.4, 6.0e8 };
    constexpr Scalar rho = 1000.0;
    const Scalar rho_e =
        StiffenedGas::internalEnergy( rho, -water.pressure_offset, water );
    CHECK( rho_e == water.pressure_offset );
    const Scalar pressure = StiffenedGas::pressure( rho, rho_e, water );
    CHECK( pressure == -water.pressure_offset );
    CHECK_FALSE( StiffenedGas::admissiblePressure( pressure, water, 0.0 ) );
    CHECK( StiffenedGas::admissiblePressure( -3.5e6, water, 0.0 ) );
    CHECK_FALSE( StiffenedGas::admissiblePressure(
        std::numeric_limits<Scalar>::infinity(), water, 0.0 ) );
    CHECK_FALSE( StiffenedGas::admissiblePressure(
        std::numeric_limits<Scalar>::quiet_NaN(), water, 0.0 ) );
}

TEST_CASE( "Stiffened-gas validation covers thermal and ionization data",
           "[model][multiphase][eos]" )
{
    StiffenedGas::Params material;
    CHECK( StiffenedGas::valid( material ) );
    material.pressure_offset = -1.0;
    CHECK_FALSE( StiffenedGas::valid( material ) );
    material.pressure_offset = 0.0;
    material.ionization_model = heliosk::physics::IonizationModel::ThomasFermi;
    CHECK_FALSE( StiffenedGas::valid( material ) );
    material.atomic_number = 50;
    CHECK( StiffenedGas::valid( material ) );
    material.heat_capacity = std::numeric_limits<Scalar>::quiet_NaN();
    CHECK_FALSE( StiffenedGas::valid( material ) );
}

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "hydro/acoustics/adiabatic.hpp"
#include "model/eos/ideal_gas.hpp"
#include "model/euler_model.hpp"

using heliosk::Scalar;
using heliosk::hydro::Adiabatic;
using heliosk::model::EulerModel;
using heliosk::model::eos::IdealGas;

using Euler = EulerModel<IdealGas>;
using SS = Adiabatic<Euler>;

static_assert( heliosk::hydro::SoundSpeedClosure<SS, Euler> );
static_assert( !heliosk::hydro::SoundSpeedClosure<IdealGas, Euler> );

TEST_CASE( "adiabatic sound speed of ideal gas", "[hydro][soundspeed]" )
{
    constexpr Euler::Params params{ 1.4 };
    Scalar P[Euler::PrimitiveIndex::nprim] = {};
    P[Euler::PrimitiveIndex::rho] = 2.0;
    P[Euler::PrimitiveIndex::p] = 3.0;

    // c = sqrt( gamma p / rho ) = sqrt( 2.1 ).
    REQUIRE( SS::evaluate( P, params ) ==
             Catch::Approx( Kokkos::sqrt( 2.1 ) ) );
}

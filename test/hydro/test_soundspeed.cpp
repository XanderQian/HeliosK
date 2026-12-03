#include <catch2/catch_test_macros.hpp>
#include <catch2/catch_approx.hpp>

#include "hydro/soundspeed/adiabatic.hpp"
#include "model/eos/idealgas.hpp"
#include "model/euler_model.hpp"

using heliosk::Scalar;
using heliosk::hydro::Adiabatic;
using heliosk::model::EulerModel;
using heliosk::model::eos::IdealGas;

using Euler = EulerModel<IdealGas>;
using SS = Adiabatic<Euler>;

TEST_CASE( "adiabatic sound speed of ideal gas", "[hydro][soundspeed]" )
{
    constexpr Euler::Params params{ 1.4 };
    Scalar P[Euler::PIdx::nprim] = {};
    P[Euler::PIdx::rho] = 2.0;
    P[Euler::PIdx::p] = 3.0;

    // c = sqrt( gamma p / rho ) = sqrt( 2.1 ).
    REQUIRE( SS::evaluate( P, params ) ==
             Catch::Approx( Kokkos::sqrt( 2.1 ) ) );
}

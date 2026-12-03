#include <catch2/catch_test_macros.hpp>
#include <catch2/catch_approx.hpp>

#include "hydro/riemann/hll.hpp"
#include "hydro/riemann/hllc.hpp"
#include "hydro/riemann/wavespeed/pvrs.hpp"
#include "hydro/riemann/wavespeed/roe_average.hpp"
#include "hydro/soundspeed/adiabatic.hpp"
#include "model/eos/idealgas.hpp"
#include "model/euler_model.hpp"

using heliosk::Scalar;
using heliosk::hydro::Adiabatic;
using heliosk::model::EulerModel;
using heliosk::model::eos::IdealGas;
using namespace heliosk::riemann;

using Euler = EulerModel<IdealGas>;
using SS = Adiabatic<Euler>;
using Wave = PVRS<Euler, SS>;
using RoeWave = RoeAverage<Euler, SS>;

namespace
{
constexpr Euler::Params params{ 1.4 };

// Primitive state (rho, u = un in direction 0, p); tangentials zero.
void makeState( Scalar* P, Scalar rho, Scalar un, Scalar p )
{
    for ( int n = 0; n < Euler::PIdx::nprim; ++n )
        P[n] = 0.0;
    P[Euler::PIdx::rho] = rho;
    P[Euler::PIdx::u] = un;
    P[Euler::PIdx::p] = p;
}

template <class Solver>
void checkConsistency()
{
    constexpr int nc = Euler::CIdx::ncons;
    Scalar P[Euler::PIdx::nprim], F[nc], Fexact[nc];
    makeState( P, 1.0, 0.5, 1.0 );

    // Uniform state: numerical flux equals the physical flux.
    Solver::solve( params, P, P, 0, F );
    Euler::fluxFromPrim( P, 0, Fexact, params );
    for ( int m = 0; m < nc; ++m )
        REQUIRE( F[m] == Catch::Approx( Fexact[m] ) );

    // Supersonic right-going flow: pure upwind of the left state.
    Scalar PL[Euler::PIdx::nprim], PR[Euler::PIdx::nprim], FL[nc];
    makeState( PL, 1.0, 5.0, 1.0 );
    makeState( PR, 0.5, 4.5, 0.6 );
    Solver::solve( params, PL, PR, 0, F );
    Euler::fluxFromPrim( PL, 0, FL, params );
    for ( int m = 0; m < nc; ++m )
        REQUIRE( F[m] == Catch::Approx( FL[m] ) );

    // Supersonic left-going flow: pure upwind of the right state.
    Scalar FR[nc];
    makeState( PL, 1.0, -4.5, 1.0 );
    makeState( PR, 0.5, -5.0, 0.6 );
    Solver::solve( params, PL, PR, 0, F );
    Euler::fluxFromPrim( PR, 0, FR, params );
    for ( int m = 0; m < nc; ++m )
        REQUIRE( F[m] == Catch::Approx( FR[m] ) );
}
} // namespace

TEST_CASE( "HLL consistency and upwinding", "[hydro][riemann]" )
{
    checkConsistency<HLL<Euler, Wave>>();
    checkConsistency<HLL<Euler, RoeWave>>();
}

TEST_CASE( "HLLC consistency and upwinding", "[hydro][riemann]" )
{
    checkConsistency<HLLC<Euler, Wave>>();
    checkConsistency<HLLC<Euler, RoeWave>>();
}

TEST_CASE( "HLLC contact speed of the Sod problem", "[hydro][riemann]" )
{
    // Sod states in primitive form, zero velocity everywhere.
    Scalar PL[Euler::PIdx::nprim], PR[Euler::PIdx::nprim];
    makeState( PL, 1.0, 0.0, 1.0 );
    makeState( PR, 0.125, 0.0, 0.1 );

    Scalar F[Euler::CIdx::ncons], un_face;
    HLLC<Euler, Wave>::solve( params, PL, PR, 0, F, un_face );

    // The contact moves right (positive star speed, Sod exact ~ 0.927)
    // and the mass flux is positive and finite.
    REQUIRE( un_face > 0.0 );
    REQUIRE( un_face < 2.0 );
    REQUIRE( F[Euler::CIdx::rho] > 0.0 );
}

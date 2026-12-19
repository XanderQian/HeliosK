#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "hydro/acoustics/adiabatic.hpp"
#include "hydro/riemann/hll.hpp"
#include "hydro/riemann/hllc.hpp"
#include "hydro/riemann/wave_speed/pvrs.hpp"
#include "hydro/riemann/wave_speed/roe_average.hpp"
#include "model/eos/ideal_gas.hpp"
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

namespace riemann_flux
{
constexpr Euler::Params params{ 1.4 };

// Primitive state (rho, u = un in direction 0, p); tangentials zero.
void makeState( Scalar* P, Scalar rho, Scalar un, Scalar p )
{
    for ( int n = 0; n < Euler::PrimitiveIndex::nprim; ++n )
        P[n] = 0.0;
    P[Euler::PrimitiveIndex::rho] = rho;
    P[Euler::PrimitiveIndex::u] = un;
    P[Euler::PrimitiveIndex::p] = p;
}

template <class Solver>
void checkConsistency()
{
    constexpr int nc = Euler::ConservedIndex::ncons;
    Scalar P[Euler::PrimitiveIndex::nprim], F[nc], Fexact[nc];
    makeState( P, 1.0, 0.5, 1.0 );

    // Uniform state: numerical flux equals the physical flux.
    Solver::solve( params, P, P, 0, F );
    Euler::fluxFromPrim( P, 0, Fexact, params );
    for ( int m = 0; m < nc; ++m )
        REQUIRE( F[m] == Catch::Approx( Fexact[m] ) );

    // Supersonic right-going flow: pure upwind of the left state.
    Scalar PL[Euler::PrimitiveIndex::nprim], PR[Euler::PrimitiveIndex::nprim],
        FL[nc];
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

TEST_CASE( "HLL and HLLE consistency and upwinding", "[hydro][riemann]" )
{
    checkConsistency<HLL<Euler, Wave>>();
    checkConsistency<HLL<Euler, RoeWave>>();
    checkConsistency<HLLE<Euler, Wave>>();
    checkConsistency<HLLE<Euler, RoeWave>>();
}

TEST_CASE( "HLL and HLLE retain their respective in-fan face velocities",
           "[hydro][riemann]" )
{
    Scalar left[Euler::nprim()], right[Euler::nprim()];
    makeState( left, 1.0, 0.6, 1.0 );
    makeState( right, 0.8, -0.2, 0.9 );
    Scalar speed_left, speed_right;
    Wave::estimate( left, right, 0, speed_left, speed_right, params );
    REQUIRE( speed_left < 0 );
    REQUIRE( speed_right > 0 );

    Scalar hll[Euler::ncons()], hlle[Euler::ncons()];
    Scalar u_hll, u_hlle;
    HLL<Euler, Wave>::solve( params, left, right, 0, hll, u_hll );
    HLLE<Euler, Wave>::solve( params, left, right, 0, hlle, u_hlle );
    CHECK( u_hll == Catch::Approx( 0.2 ) );
    CHECK( u_hlle == Catch::Approx( ( speed_right * 0.6 + speed_left * 0.2 ) /
                                    ( speed_right - speed_left ) ) );
    CHECK( u_hll != Catch::Approx( u_hlle ) );
    for ( int m = 0; m < Euler::ncons(); ++m )
        CHECK( hll[m] == Catch::Approx( hlle[m] ) );
}

TEST_CASE( "HLLC consistency and upwinding", "[hydro][riemann]" )
{
    checkConsistency<HLLC<Euler, Wave>>();
    checkConsistency<HLLC<Euler, RoeWave>>();
}

TEST_CASE( "HLLC contact speed of the Sod problem", "[hydro][riemann]" )
{
    // Sod states in primitive form, zero velocity everywhere.
    Scalar PL[Euler::PrimitiveIndex::nprim], PR[Euler::PrimitiveIndex::nprim];
    makeState( PL, 1.0, 0.0, 1.0 );
    makeState( PR, 0.125, 0.0, 0.1 );

    Scalar F[Euler::ConservedIndex::ncons], un_face;
    HLLC<Euler, Wave>::solve( params, PL, PR, 0, F, un_face );

    // The contact moves right (positive star speed, Sod exact ~ 0.927)
    // and the mass flux is positive and finite.
    REQUIRE( un_face > 0.0 );
    REQUIRE( un_face < 2.0 );
    REQUIRE( F[Euler::ConservedIndex::rho] > 0.0 );
}

} // namespace riemann_flux

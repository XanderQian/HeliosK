#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <cmath>

#include "hydro/riemann/hll.hpp"
#include "hydro/riemann/hllc.hpp"
#include "hydro/riemann/hlle.hpp"
#include "hydro/riemann/lowmach.hpp"
#include "hydro/riemann/wavespeed/pvrs.hpp"
#include "hydro/soundspeed/adiabatic.hpp"
#include "model/eos/idealgas.hpp"
#include "model/euler_model.hpp"

using heliosk::Dim;
using heliosk::Scalar;
using heliosk::hydro::Adiabatic;
using heliosk::model::EulerModel;
using heliosk::model::eos::IdealGas;
using namespace heliosk::riemann;

using Euler = EulerModel<IdealGas>;
using SS = Adiabatic<Euler>;
using Wave = PVRS<Euler, SS>;

namespace
{
constexpr Euler::Params params{ 1.4 };

void makeState( Scalar* P, Scalar rho, Scalar un, Scalar p )
{
    for ( int n = 0; n < Euler::PIdx::nprim; ++n )
        P[n] = 0.0;
    P[Euler::PIdx::rho] = rho;
    P[Euler::PIdx::u] = un;
    P[Euler::PIdx::p] = p;
}

// Sound speed c = sqrt(gamma p / rho) = 10 for rho = 1, p = 100 / 1.4.
constexpr Scalar p_c10 = 100.0 / 1.4;

Scalar totalMach( const Scalar* P )
{
    Scalar mag = 0.0;
    for ( std::size_t d = 0; d < Dim; ++d )
        mag += P[Euler::PIdx::u + d] * P[Euler::PIdx::u + d];
    return std::sqrt( mag ) / SS::evaluate( P, params );
}
} // namespace

TEST_CASE( "LowMach scaling follows the sine activation law",
           "[hydro][riemann][lowmach]" )
{
    using LM = LowMachOn<0.1>;
    Scalar P[Euler::PIdx::nprim];

    // Ma = 0.05 = ma_limit / 2 -> phi = sin(pi/4).
    makeState( P, 1.0, 0.5, p_c10 );
    const Scalar phi = LM::scaling<SS, Euler>( P, P, params );
    REQUIRE( phi == Catch::Approx( std::sin( M_PI / 4.0 ) ).epsilon( 1e-14 ) );

    // Ma >= ma_limit -> full strength of the original scheme.
    makeState( P, 1.0, 2.0, p_c10 );
    REQUIRE( LM::scaling<SS, Euler>( P, P, params ) == 1.0 );

    // Zero velocity -> zero acoustic dissipation.
    makeState( P, 1.0, 0.0, p_c10 );
    REQUIRE( LM::scaling<SS, Euler>( P, P, params ) == 0.0 );

    // The Mach measure is orientation-independent: a purely tangential
    // velocity of the same magnitude gives the same scaling.
    Scalar PT[Euler::PIdx::nprim];
    makeState( PT, 1.0, 0.0, p_c10 );
    PT[Euler::PIdx::u + 1] = 0.5;
    REQUIRE( LM::scaling<SS, Euler>( PT, PT, params ) ==
             Catch::Approx( phi ).epsilon( 1e-14 ) );

    // The larger of the two side Mach numbers controls.
    Scalar PL[Euler::PIdx::nprim], PR[Euler::PIdx::nprim];
    makeState( PL, 1.0, 0.5, p_c10 );
    makeState( PR, 1.0, 2.0, p_c10 );
    REQUIRE( LM::scaling<SS, Euler>( PL, PR, params ) == 1.0 );

    // LowMachOff is the constant unit scaling.
    REQUIRE( LowMachOff::scaling<SS, Euler>( PL, PR, params ) == 1.0 );
}

TEST_CASE( "Default solver flux matches the uncorrected two-wave "
           "formula",
           "[hydro][riemann][lowmach]" )
{
    // Regression guard for the correction plumbing: with the default
    // (disabled) policy the HLL flux must reproduce the original
    // uncorrected two-wave formula exactly, recomputed here by hand from
    // the public wave-speed and flux interfaces.
    Scalar PL[Euler::PIdx::nprim], PR[Euler::PIdx::nprim];
    makeState( PL, 1.0, 0.05, p_c10 );
    makeState( PR, 1.3, -0.02, p_c10 * 1.01 );

    constexpr int nc = Euler::CIdx::ncons;
    Scalar qL[nc], qR[nc], FL[nc], FR[nc];
    Euler::primToCons( PL, qL, params );
    Euler::primToCons( PR, qR, params );
    Euler::fluxFromPrim( PL, 0, FL, params );
    Euler::fluxFromPrim( PR, 0, FR, params );
    Scalar SL, SR;
    Wave::estimate( PL, PR, 0, SL, SR, params );
    const Scalar inv = 1.0 / ( SR - SL );

    Scalar F[nc];
    HLL<Euler, Wave>::solve( params, PL, PR, 0, F );
    for ( int m = 0; m < nc; ++m )
    {
        const Scalar Fref =
            ( SR * FL[m] - SL * FR[m] + SR * SL * ( qR[m] - qL[m] ) ) * inv;
        // Tight ulp-level tolerance: FMA contraction choices differ
        // between translation-unit contexts, so exact bitwise equality
        // across separate expressions is not attainable even when the
        // correction constant-folds away entirely.
        REQUIRE( F[m] == Catch::Approx( Fref ).epsilon( 1e-14 ) );
    }
}

TEST_CASE( "Enabled correction switches off at high Mach",
           "[hydro][riemann][lowmach]" )
{
    // In-fan state (small normal velocities) but a large tangential
    // velocity: the orientation-independent Mach number exceeds ma_limit,
    // so phi is exactly 1 and the corrected fluxes must agree with the
    // uncorrected ones to within contraction-level roundoff.
    Scalar PL[Euler::PIdx::nprim], PR[Euler::PIdx::nprim];
    makeState( PL, 1.0, 0.05, 1.0 );
    makeState( PR, 1.1, -0.03, 1.02 );
    PL[Euler::PIdx::u + 1] = 5.0;
    PR[Euler::PIdx::u + 1] = 5.0;
    REQUIRE( totalMach( PL ) > 0.1 );

    constexpr int nc = Euler::CIdx::ncons;
    Scalar Foff[nc], Fon[nc];

    HLL<Euler, Wave, LowMachOff>::solve( params, PL, PR, 0, Foff );
    HLL<Euler, Wave, LowMachOn<0.1>>::solve( params, PL, PR, 0, Fon );
    for ( int m = 0; m < nc; ++m )
        REQUIRE( Fon[m] == Catch::Approx( Foff[m] ).epsilon( 1e-14 ) );

    HLLE<Euler, Wave, LowMachOff>::solve( params, PL, PR, 0, Foff );
    HLLE<Euler, Wave, LowMachOn<0.1>>::solve( params, PL, PR, 0, Fon );
    for ( int m = 0; m < nc; ++m )
        REQUIRE( Fon[m] == Catch::Approx( Foff[m] ).epsilon( 1e-14 ) );

    HLLC<Euler, Wave, LowMachOff>::solve( params, PL, PR, 0, Foff );
    HLLC<Euler, Wave, LowMachOn<0.1>>::solve( params, PL, PR, 0, Fon );
    for ( int m = 0; m < nc; ++m )
        REQUIRE( Fon[m] == Catch::Approx( Foff[m] ).epsilon( 1e-14 ) );
}

TEST_CASE( "HLL dissipative jump term scales exactly with phi",
           "[hydro][riemann][lowmach]" )
{
    // Low-Mach in-fan states.
    Scalar PL[Euler::PIdx::nprim], PR[Euler::PIdx::nprim];
    makeState( PL, 1.0, 0.05, p_c10 );
    makeState( PR, 1.3, -0.02, p_c10 * 1.01 );

    constexpr int nc = Euler::CIdx::ncons;
    Scalar Foff[nc], Fon[nc];
    HLL<Euler, Wave, LowMachOff>::solve( params, PL, PR, 0, Foff );
    HLL<Euler, Wave, LowMachOn<0.1>>::solve( params, PL, PR, 0, Fon );

    // Predicted difference: only the jump term SL SR (UR-UL) / (SR-SL)
    // is scaled, so F_on - F_off = (phi-1) SL SR (UR-UL) / (SR-SL).
    Scalar SL, SR;
    Wave::estimate( PL, PR, 0, SL, SR, params );
    REQUIRE( SL < 0.0 );
    REQUIRE( SR > 0.0 );
    Scalar qL[nc], qR[nc];
    Euler::primToCons( PL, qL, params );
    Euler::primToCons( PR, qR, params );
    const Scalar phi = LowMachOn<0.1>::scaling<SS, Euler>( PL, PR, params );
    REQUIRE( phi < 0.1 ); // deeply inside the low-Mach regime
    const Scalar inv = 1.0 / ( SR - SL );
    for ( int m = 0; m < nc; ++m )
    {
        const Scalar expect = ( phi - 1.0 ) * SL * SR * ( qR[m] - qL[m] ) * inv;
        REQUIRE( Fon[m] - Foff[m] == Catch::Approx( expect ).epsilon( 1e-12 ) );
    }
}

TEST_CASE( "Corrected fluxes stay consistent on uniform states",
           "[hydro][riemann][lowmach]" )
{
    Scalar P[Euler::PIdx::nprim];
    makeState( P, 1.0, 0.05, p_c10 );

    constexpr int nc = Euler::CIdx::ncons;
    Scalar F[nc], Fexact[nc];
    Euler::fluxFromPrim( P, 0, Fexact, params );

    HLL<Euler, Wave, LowMachOn<0.1>>::solve( params, P, P, 0, F );
    for ( int m = 0; m < nc; ++m )
        REQUIRE( F[m] == Catch::Approx( Fexact[m] ) );

    HLLC<Euler, Wave, LowMachOn<0.1>>::solve( params, P, P, 0, F );
    for ( int m = 0; m < nc; ++m )
        REQUIRE( F[m] == Catch::Approx( Fexact[m] ) );
}

TEST_CASE( "Stationary contact at zero velocity stays finite",
           "[hydro][riemann][lowmach]" )
{
    // u = 0 on both sides -> phi = 0: the acoustic dissipation vanishes
    // entirely. The flux must remain finite (no NaN) and the HLL mass
    // flux of a velocity-free state is zero.
    Scalar PL[Euler::PIdx::nprim], PR[Euler::PIdx::nprim];
    makeState( PL, 1.0, 0.0, p_c10 );
    makeState( PR, 2.0, 0.0, p_c10 );

    constexpr int nc = Euler::CIdx::ncons;
    Scalar F[nc];

    HLL<Euler, Wave, LowMachOn<0.1>>::solve( params, PL, PR, 0, F );
    for ( int m = 0; m < nc; ++m )
        REQUIRE( std::isfinite( F[m] ) );
    REQUIRE( F[Euler::CIdx::rho] == Catch::Approx( 0.0 ).margin( 1e-14 ) );

    HLLC<Euler, Wave, LowMachOn<0.1>>::solve( params, PL, PR, 0, F );
    for ( int m = 0; m < nc; ++m )
        REQUIRE( std::isfinite( F[m] ) );
}

TEST_CASE( "Corrected solvers preserve supersonic upwinding",
           "[hydro][riemann][lowmach]" )
{
    constexpr int nc = Euler::CIdx::ncons;
    Scalar PL[Euler::PIdx::nprim], PR[Euler::PIdx::nprim], F[nc], FL[nc];

    // Supersonic right-going flow: pure upwind of the left state even
    // with the correction enabled.
    makeState( PL, 1.0, 5.0, 1.0 );
    makeState( PR, 0.5, 4.5, 0.6 );
    Euler::fluxFromPrim( PL, 0, FL, params );

    HLL<Euler, Wave, LowMachOn<0.1>>::solve( params, PL, PR, 0, F );
    for ( int m = 0; m < nc; ++m )
        REQUIRE( F[m] == Catch::Approx( FL[m] ) );
    HLLE<Euler, Wave, LowMachOn<0.1>>::solve( params, PL, PR, 0, F );
    for ( int m = 0; m < nc; ++m )
        REQUIRE( F[m] == Catch::Approx( FL[m] ) );
    HLLC<Euler, Wave, LowMachOn<0.1>>::solve( params, PL, PR, 0, F );
    for ( int m = 0; m < nc; ++m )
        REQUIRE( F[m] == Catch::Approx( FL[m] ) );
}

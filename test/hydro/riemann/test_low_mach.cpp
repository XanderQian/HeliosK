#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <cmath>
#include <numbers>

#include "hydro/acoustics/adiabatic.hpp"
#include "hydro/riemann/hll.hpp"
#include "hydro/riemann/hllc.hpp"
#include "hydro/riemann/low_mach.hpp"
#include "hydro/riemann/wave_speed/pvrs.hpp"
#include "model/eos/ideal_gas.hpp"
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

namespace low_mach_flux
{
constexpr Euler::Params params{ 1.4 };

void makeState( Scalar* P, Scalar rho, Scalar un, Scalar p )
{
    for ( int n = 0; n < Euler::PrimitiveIndex::nprim; ++n )
        P[n] = 0.0;
    P[Euler::PrimitiveIndex::rho] = rho;
    P[Euler::PrimitiveIndex::u] = un;
    P[Euler::PrimitiveIndex::p] = p;
}

// Sound speed c = sqrt(gamma p / rho) = 10 for rho = 1, p = 100 / 1.4.
constexpr Scalar p_c10 = 100.0 / 1.4;

TEST_CASE( "LowMach scaling follows the sine activation law",
           "[hydro][riemann][lowmach]" )
{
    using LM = LowMachOn<0.1>;
    Scalar P[Euler::PrimitiveIndex::nprim];

    // Ma = 0.05 = ma_limit / 2 -> phi = sin(pi/4).
    makeState( P, 1.0, 0.5, p_c10 );
    const Scalar phi = LM::scaling<SS, Euler>( P, P, 0, params );
    REQUIRE(
        phi ==
        Catch::Approx( std::sin( std::numbers::pi / 4.0 ) ).epsilon( 1e-14 ) );

    // Ma >= ma_limit -> full strength of the original scheme.
    makeState( P, 1.0, 2.0, p_c10 );
    REQUIRE( LM::scaling<SS, Euler>( P, P, 0, params ) == 1.0 );

    // Zero normal velocity -> zero scaling.
    makeState( P, 1.0, 0.0, p_c10 );
    REQUIRE( LM::scaling<SS, Euler>( P, P, 0, params ) == 0.0 );

    // The Mach measure uses the face-NORMAL velocity: a purely tangential
    // velocity must not weaken the correction for this face.
    Scalar PT[Euler::PrimitiveIndex::nprim];
    makeState( PT, 1.0, 0.0, p_c10 );
    PT[Euler::PrimitiveIndex::u + 1] = 5.0;
    REQUIRE( LM::scaling<SS, Euler>( PT, PT, 0, params ) == 0.0 );

    // The normal component in another direction is what matters there.
    Scalar PN[Euler::PrimitiveIndex::nprim];
    makeState( PN, 1.0, 0.0, p_c10 );
    PN[Euler::PrimitiveIndex::u + 1] = 0.5;
    REQUIRE( LM::scaling<SS, Euler>( PN, PN, 1, params ) ==
             Catch::Approx( phi ).epsilon( 1e-14 ) );

    // The larger of the two side Mach numbers controls.
    Scalar PL[Euler::PrimitiveIndex::nprim], PR[Euler::PrimitiveIndex::nprim];
    makeState( PL, 1.0, 0.5, p_c10 );
    makeState( PR, 1.0, 2.0, p_c10 );
    REQUIRE( LM::scaling<SS, Euler>( PL, PR, 0, params ) == 1.0 );

    // LowMachOff is the constant unit scaling.
    REQUIRE( LowMachOff::scaling<SS, Euler>( PL, PR, 0, params ) == 1.0 );
}

TEST_CASE( "Default solver flux matches the uncorrected two-wave "
           "formula",
           "[hydro][riemann][lowmach]" )
{
    // Regression guard for the correction plumbing: with the default
    // (disabled) policy the HLL flux must reproduce the original
    // uncorrected two-wave formula exactly, recomputed here by hand from
    // the public wave-speed and flux interfaces.
    Scalar PL[Euler::PrimitiveIndex::nprim], PR[Euler::PrimitiveIndex::nprim];
    makeState( PL, 1.0, 0.05, p_c10 );
    makeState( PR, 1.3, -0.02, p_c10 * 1.01 );

    constexpr int nc = Euler::ConservedIndex::ncons;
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
        // between separately compiled expressions.
        REQUIRE( F[m] == Catch::Approx( Fref ).epsilon( 1e-14 ) );
    }
}

TEST_CASE( "Enabled correction switches off at high Mach",
           "[hydro][riemann][lowmach]" )
{
    // In-fan state with normal Mach above ma_limit (vn = 1.5, c = 10):
    // phi is exactly 1 and the corrected fluxes must agree with the
    // uncorrected ones to within contraction-level roundoff.
    Scalar PL[Euler::PrimitiveIndex::nprim], PR[Euler::PrimitiveIndex::nprim];
    makeState( PL, 1.0, 1.5, p_c10 );
    makeState( PR, 1.1, 1.3, p_c10 * 1.01 );

    constexpr int nc = Euler::ConservedIndex::ncons;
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

TEST_CASE( "Centralized HLLC-LM flux at unit scaling matches the upwind "
           "form",
           "[hydro][riemann][lowmach]" )
{
    // With phi = 1 the centralized HLLC-LM formulation is algebraically
    // equivalent to the classical upwind-assembled HLLC flux. Use a
    // high-Mach in-fan state where phi clamps to exactly 1 and compare
    // against the disabled-policy implementation.
    Scalar PL[Euler::PrimitiveIndex::nprim], PR[Euler::PrimitiveIndex::nprim];
    makeState( PL, 1.0, 1.5, p_c10 );
    makeState( PR, 0.9, 1.2, p_c10 * 0.98 );

    constexpr int nc = Euler::ConservedIndex::ncons;
    Scalar Fup[nc], Fcen[nc];
    HLLC<Euler, Wave, LowMachOff>::solve( params, PL, PR, 0, Fup );
    HLLC<Euler, Wave, LowMachOn<0.1>>::solve( params, PL, PR, 0, Fcen );
    for ( int m = 0; m < nc; ++m )
        REQUIRE( Fcen[m] == Catch::Approx( Fup[m] ).epsilon( 1e-12 ) );
}

TEST_CASE( "HLL dissipative jump term scales exactly with phi",
           "[hydro][riemann][lowmach]" )
{
    // Low-Mach in-fan states.
    Scalar PL[Euler::PrimitiveIndex::nprim], PR[Euler::PrimitiveIndex::nprim];
    makeState( PL, 1.0, 0.05, p_c10 );
    makeState( PR, 1.3, -0.02, p_c10 * 1.01 );

    constexpr int nc = Euler::ConservedIndex::ncons;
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
    const Scalar phi = LowMachOn<0.1>::scaling<SS, Euler>( PL, PR, 0, params );
    REQUIRE( phi < 0.1 ); // deeply inside the low-Mach regime
    const Scalar inv = 1.0 / ( SR - SL );
    for ( int m = 0; m < nc; ++m )
    {
        const Scalar expect = ( phi - 1.0 ) * SL * SR * ( qR[m] - qL[m] ) * inv;
        REQUIRE( Fon[m] - Foff[m] == Catch::Approx( expect ).epsilon( 1e-12 ) );
    }
}

TEST_CASE( "HLLC-LM acoustic dissipation vanishes but contact dissipation "
           "survives at zero velocity",
           "[hydro][riemann][lowmach]" )
{
    // Stationary contact: u = 0 on both sides, density jump. phi = 0, so
    // the acoustic terms drop out and the flux must be the centered flux
    // minus the contact-wave dissipation |S*| (U*R - U*L) only. In
    // particular the mass flux must remain finite and free of NaN, and
    // for these velocity-free states the mass flux is zero.
    Scalar PL[Euler::PrimitiveIndex::nprim], PR[Euler::PrimitiveIndex::nprim];
    makeState( PL, 1.0, 0.0, p_c10 );
    makeState( PR, 2.0, 0.0, p_c10 );

    constexpr int nc = Euler::ConservedIndex::ncons;
    Scalar F[nc];

    HLL<Euler, Wave, LowMachOn<0.1>>::solve( params, PL, PR, 0, F );
    for ( int m = 0; m < nc; ++m )
        REQUIRE( std::isfinite( F[m] ) );
    REQUIRE( F[Euler::ConservedIndex::rho] ==
             Catch::Approx( 0.0 ).margin( 1e-14 ) );

    HLLC<Euler, Wave, LowMachOn<0.1>>::solve( params, PL, PR, 0, F );
    for ( int m = 0; m < nc; ++m )
        REQUIRE( std::isfinite( F[m] ) );
    REQUIRE( F[Euler::ConservedIndex::rho] ==
             Catch::Approx( 0.0 ).margin( 1e-12 ) );
}

TEST_CASE( "HLLC-LM keeps dissipation in the low-Mach fan",
           "[hydro][riemann][lowmach]" )
{
    // The defect of scaling the upwind-assembled flux was the complete
    // loss of dissipation as phi -> 0. In the centralized form the
    // contact term survives: for a low-Mach shear-free in-fan state the
    // corrected flux must differ from the plain centered flux
    // 0.5 (FL + FR) (i.e. dissipation is still active), while the
    // uncorrected solver coincides with the centered flux only up to its
    // own dissipation.
    Scalar PL[Euler::PrimitiveIndex::nprim], PR[Euler::PrimitiveIndex::nprim];
    makeState( PL, 1.0, 0.0, p_c10 );
    makeState( PR, 1.0, 0.0, p_c10 );

    // Perturb the right density to have a nonzero contact jump and give
    // both states the same small normal velocity: the contact then moves
    // (S* != 0) and its unscaled dissipation must measurably deviate the
    // flux from the undissipated centered flux, while the vanishingly
    // small phi suppresses the acoustic terms. (A strictly stationary
    // contact has S* = 0 and its dissipation is exactly zero - the
    // correct physical answer - so it cannot discriminate.)
    PR[Euler::PrimitiveIndex::rho] = 1.05;
    PL[Euler::PrimitiveIndex::u] = 0.05;
    PR[Euler::PrimitiveIndex::u] = 0.05;

    constexpr int nc = Euler::ConservedIndex::ncons;
    Scalar FLc[nc], FRc[nc], F[nc];
    Euler::fluxFromPrim( PL, 0, FLc, params );
    Euler::fluxFromPrim( PR, 0, FRc, params );

    HLLC<Euler, Wave, LowMachOn<0.1>>::solve( params, PL, PR, 0, F );
    Scalar max_dev = 0.0;
    for ( int m = 0; m < nc; ++m )
    {
        const Scalar central = 0.5 * ( FLc[m] + FRc[m] );
        max_dev = std::max( max_dev, std::fabs( F[m] - central ) );
        REQUIRE( std::isfinite( F[m] ) );
    }
    // The contact dissipation must produce a measurable deviation from
    // the undissipated centered flux for the density-jump state.
    REQUIRE( max_dev > 0.0 );
}

TEST_CASE( "Corrected fluxes stay consistent on uniform states",
           "[hydro][riemann][lowmach]" )
{
    Scalar P[Euler::PrimitiveIndex::nprim];
    makeState( P, 1.0, 0.05, p_c10 );

    constexpr int nc = Euler::ConservedIndex::ncons;
    Scalar F[nc], Fexact[nc];
    Euler::fluxFromPrim( P, 0, Fexact, params );

    HLL<Euler, Wave, LowMachOn<0.1>>::solve( params, P, P, 0, F );
    for ( int m = 0; m < nc; ++m )
        REQUIRE( F[m] == Catch::Approx( Fexact[m] ) );

    HLLC<Euler, Wave, LowMachOn<0.1>>::solve( params, P, P, 0, F );
    for ( int m = 0; m < nc; ++m )
        REQUIRE( F[m] == Catch::Approx( Fexact[m] ) );
}

TEST_CASE( "Corrected solvers preserve supersonic upwinding",
           "[hydro][riemann][lowmach]" )
{
    constexpr int nc = Euler::ConservedIndex::ncons;
    Scalar PL[Euler::PrimitiveIndex::nprim], PR[Euler::PrimitiveIndex::nprim],
        F[nc], FL[nc];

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

} // namespace low_mach_flux

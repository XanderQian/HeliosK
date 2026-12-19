#include "amr/refinement_indicator.hpp"
#include "hydro/positivity.hpp"
#include "model/two_phase_model.hpp"
#include "multiphase/conservative_level_set.hpp"
#include "time_integrator/cfl.hpp"
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <limits>

/*! \file test_two_phase_model.cpp
    \brief Two-material thermodynamics, acoustic closure and optical
   composition.
*/
using namespace heliosk;

TEST_CASE( "Phase admissibility distinguishes accumulated roundoff from "
           "negative phase mass",
           "[multiphase][model][roundoff]" )
{
    using M = model::TwoPhaseModel;
    Scalar u[M::ncons()]{};
    u[M::ConservedIndex::rho] = 100.0;
    u[M::ConservedIndex::alpha] = 1.0;
    // The oscillating-drop run previously stopped at this relative 1e-12
    // discrepancy after about 14000 steps despite positive rho and pressure.
    u[M::ConservedIndex::liquid_mass] = 99.986152093125256;
    u[M::ConservedIndex::rho] = 99.986152093025197;
    CHECK( M::validComposition( u ) );
    const Scalar original_mass = u[M::ConservedIndex::liquid_mass];
    CHECK( M::validComposition( u ) );
    CHECK( u[M::ConservedIndex::liquid_mass] == original_mass );
    u[M::ConservedIndex::rho] = 100.0;
    u[M::ConservedIndex::liquid_mass] = 100.0 + 5.0e-9;
    CHECK( M::validComposition( u ) );
    u[M::ConservedIndex::liquid_mass] = 100.0 + 1.0e-6;
    CHECK_FALSE( M::validComposition( u ) );
    u[M::ConservedIndex::liquid_mass] = -5.0e-9;
    CHECK( M::validComposition( u ) );
    u[M::ConservedIndex::liquid_mass] = -1.0e-6;
    CHECK_FALSE( M::validComposition( u ) );
    u[M::ConservedIndex::liquid_mass] = 100.0;
    u[M::ConservedIndex::alpha] = 1.0 + 1.0e-8;
    CHECK_FALSE( M::validComposition( u ) );
}

TEST_CASE( "Two-phase EOS recovers each pure material and mixture pressure",
           "[multiphase][model]" )
{
    using M = model::TwoPhaseModel;
    M::Params params;
    params.liquid.gamma = 4.4;
    params.liquid.pressure_offset = 6.0;
    params.gas.gamma = 1.4;
    CHECK( model::TwoPhaseEOS::valid( params ) );
    for ( Scalar alpha : { 0.0, 0.3, 1.0 } )
    {
        Scalar p[M::nprim()]{}, u[M::ncons()], recovered[M::nprim()];
        p[M::PrimitiveIndex::rho] = alpha * 1000.0 + ( 1.0 - alpha );
        p[M::PrimitiveIndex::liquid_mass_fraction] =
            alpha * 1000.0 / p[M::PrimitiveIndex::rho];
        p[M::PrimitiveIndex::alpha] = alpha;
        p[M::PrimitiveIndex::p] = 2.0;
        p[M::PrimitiveIndex::u] = 0.7;
        M::primToCons( p, u, params );
        M::consToPrim( u, recovered, params );
        for ( int c = 0; c < M::nprim(); ++c )
            CHECK( recovered[c] == Catch::Approx( p[c] ).margin( 1.0e-11 ) );
        CHECK( M::soundSpeedSquared( p, params ) > 0.0 );
        if ( alpha == 0.0 || alpha == 1.0 )
        {
            const auto material = alpha == 1.0 ? params.liquid : params.gas;
            CHECK( M::soundSpeedSquared( p, params ) ==
                   Catch::Approx(
                       material.gamma *
                       ( p[M::PrimitiveIndex::p] + material.pressure_offset ) /
                       p[M::PrimitiveIndex::rho] ) );
        }
    }
    params.liquid.pressure_offset = -1.0;
    CHECK_FALSE( model::TwoPhaseEOS::valid( params ) );
}

TEST_CASE( "Frozen mixture pressure admissibility follows the acoustic offset",
           "[multiphase][model][positivity]" )
{
    using M = model::TwoPhaseModel;
    using P = M::PrimitiveIndex;
    M::Params params;
    params.liquid = { 2.0, 5.0 };
    params.gas = { 1.5, 0.0 };

    const auto check = [&]( Scalar alpha, Scalar pressure, bool expected )
    {
        CAPTURE( alpha, pressure, params.compressible_volume_fraction );
        Scalar p[M::nprim()]{}, u[M::ncons()];
        p[P::rho] = 1.0 + 9.0 * alpha;
        p[P::liquid_mass_fraction] = 10.0 * alpha / p[P::rho];
        p[P::alpha] = alpha;
        p[P::p] = pressure;
        M::primToCons( p, u, params );
        const auto error =
            expected ? hydro::StateError::None : hydro::StateError::Pressure;
        CHECK( hydro::stateError<M>( u, params ) == error );
        const amr::AdmissibleProlongation<M> admissible{ params };
        CHECK( admissible( u ) == expected );
    };
    check( 0.0, -0.1, false );
    check( 0.0, hydro::pressure_min, false );
    check( 0.0, 2.0 * hydro::pressure_min, true );
    check( 1.0, -4.0, true );
    check( 1.0, -5.0, false );
    check( 1.0, -5.1, false );
    // At alpha=1/2, A=1.5, B=5, so the acoustic offset is exactly 2.
    check( 0.5, 0.0, true );
    check( 0.5, -1.99, true );
    check( 0.5, -2.0, false );
    check( 0.5, -2.01, false );
    params.gas.pressure_offset = 1.0;
    check( 0.0, -0.9, true );
    check( 0.0, -1.0, false );
    check( 0.5, -2.5, true );
    check( 0.5, -2.7, false );

    // Pressure and composition of the first rejected Mach 2 water-drop stage.
    params.liquid = { 4.4, 6.0e8 };
    params.gas = { 1.4, 0.0 };
    check( 0.763370322093993, -3924.813513934489, true );
    params.compressible_volume_fraction = true;
    check( 0.763370322093993, -3924.813513934489, false );
    check( 0.5, 101325.0, true );
}

TEST_CASE(
    "Energy flux limiting permits tension up to the frozen mixture bound",
    "[multiphase][model][positivity]" )
{
    using M = model::TwoPhaseModel;
    M::Params params;
    params.liquid = { 2.0, 5.0 };
    params.gas = { 1.5, 0.0 };
    Scalar p[M::nprim()]{}, u[M::ncons()], flux[M::ncons()],
        reference[M::ncons()];
    p[M::PrimitiveIndex::rho] = 5.5;
    p[M::PrimitiveIndex::liquid_mass_fraction] = 5.0 / 5.5;
    p[M::PrimitiveIndex::alpha] = 0.5;
    p[M::PrimitiveIndex::p] = -1.0;
    M::primToCons( p, u, params );
    M::fluxFromCons( u, 0, reference, params );
    M::fluxFromCons( u, 0, flux, params );
    Scalar velocity = 0.0;
    // With beta=1/2, the two trial pressures are -1 +/- flux[E]/3.
    flux[M::ConservedIndex::E] = 1.5;
    CHECK( hydro::limitFlux<M>( u, u, flux, velocity, 0, 0.5, params ) == 1 );
    flux[M::ConservedIndex::E] = 6.0;
    const Scalar theta =
        hydro::limitFlux<M>( u, u, flux, velocity, 0, 0.5, params );
    CHECK( theta == Catch::Approx( 0.5 ).margin( 1.0e-8 ) );
    for ( Scalar weight : { -0.5, 0.5 } )
        CHECK( hydro::admissibleContribution<M>( u, flux, weight, velocity,
                                                 params, reference, 0.0 ) );
}

TEST_CASE( "Interface regularization transports material energy consistently",
           "[multiphase][model]" )
{
    using M = model::TwoPhaseModel;
    M::Params params;
    params.liquid.gamma = 4.4;
    params.liquid.pressure_offset = 6.0;
    Scalar p[2][M::nprim()]{};
    for ( int side = 0; side < 2; ++side )
    {
        const Scalar alpha = side == 0 ? 0.2 : 0.8;
        p[side][M::PrimitiveIndex::rho] = alpha * 1000.0 + ( 1.0 - alpha );
        p[side][M::PrimitiveIndex::liquid_mass_fraction] =
            alpha * 1000.0 / p[side][M::PrimitiveIndex::rho];
        p[side][M::PrimitiveIndex::alpha] = alpha;
        p[side][M::PrimitiveIndex::p] = 2.0;
        p[side][M::PrimitiveIndex::u] = 0.7;
    }
    Scalar f[M::ncons()]{};
    multiphase::addRegularization( p[0], p[1], 0.01, params, f );
    CHECK( f[M::ConservedIndex::liquid_mass] == Catch::Approx( -10.0 ) );
    CHECK( f[M::ConservedIndex::rho] - f[M::ConservedIndex::liquid_mass] ==
           Catch::Approx( 0.01 ) );
    const Scalar dq = ( 2.0 + 4.4 * 6.0 ) / 3.4 - 2.0 / 0.4;
    CHECK( f[M::ConservedIndex::E] ==
           Catch::Approx( -0.01 * ( dq + 0.5 * 0.7 * 0.7 * 999.0 ) ) );
}

TEST_CASE( "Compressible phase volumes recover Wood acoustics under dilatation",
           "[multiphase][model][pressure_equilibrium]" )
{
    using M = model::TwoPhaseModel;
    M::Params params;
    params.liquid = { 7.5200487803964435, 5667251563.866927, 210.0, 118.71,
                      0.0 };
    params.gas.gamma = 5.0 / 3.0;
    params.compressible_volume_fraction = true;
    for ( Scalar alpha : { 0.0, 0.01, 0.37, 0.99, 1.0 } )
    {
        Scalar p[M::nprim()]{}, u[M::ncons()];
        p[M::PrimitiveIndex::rho] = alpha * 6980.0 + ( 1.0 - alpha ) * 1.622767;
        p[M::PrimitiveIndex::alpha] = alpha;
        p[M::PrimitiveIndex::liquid_mass_fraction] =
            alpha * 6980.0 / p[M::PrimitiveIndex::rho];
        p[M::PrimitiveIndex::p] = 200000.0;
        M::primToCons( p, u, params );
        const Scalar liquid_bulk =
            params.liquid.gamma *
            ( p[M::PrimitiveIndex::p] + params.liquid.pressure_offset );
        const Scalar gas_bulk = params.gas.gamma * p[M::PrimitiveIndex::p];
        const Scalar wood_bulk =
            1.0 / ( alpha / liquid_bulk + ( 1.0 - alpha ) / gas_bulk );
        const Scalar coefficient = M::volumeDilatationCoefficient( u, params );
        const Scalar k = coefficient - alpha;
        CHECK( coefficient >= 0.0 );
        CHECK( coefficient <= 1.0 );
        CHECK( M::soundSpeedSquared( p, params ) * p[M::PrimitiveIndex::rho] ==
               Catch::Approx( wood_bulk ) );
        CHECK( M::frozenSoundSpeedSquared( p, params ) >=
               M::soundSpeedSquared( p, params ) * ( 1.0 - 1.0e-12 ) );
        const Scalar energy_alpha =
            ( p[M::PrimitiveIndex::p] +
              params.liquid.gamma * params.liquid.pressure_offset ) /
                ( params.liquid.gamma - 1.0 ) -
            ( p[M::PrimitiveIndex::p] +
              params.gas.gamma * params.gas.pressure_offset ) /
                ( params.gas.gamma - 1.0 );
        // For unit velocity divergence, d(alpha)/dt=K and
        // d(rho*e)/dt=-(rho*e+p). Recover dp/dt=-rho*c_Wood^2.
        const Scalar pressure_rate =
            -( u[M::ConservedIndex::E] + p[M::PrimitiveIndex::p] +
               energy_alpha * k ) /
            model::TwoPhaseEOS::coefficient( alpha, params );
        CHECK( pressure_rate == Catch::Approx( -wood_bulk ).epsilon( 1.0e-8 ) );
        params.compressible_volume_fraction = false;
        CHECK( M::volumeDilatationCoefficient( u, params ) == alpha );
        params.compressible_volume_fraction = true;
    }
}

TEST_CASE( "Two-phase numerical waves also enclose the faster Wood limit",
           "[multiphase][model][pressure_equilibrium]" )
{
    using M = model::TwoPhaseModel;
    M::Params params;
    params.compressible_volume_fraction = true;
    params.liquid.gamma = 100.0;
    params.gas.gamma = 1.1;
    Scalar p[M::nprim()]{};
    p[M::PrimitiveIndex::rho] = 1.0;
    p[M::PrimitiveIndex::alpha] = 0.9;
    p[M::PrimitiveIndex::p] = 1.0;
    const Scalar equilibrium = M::soundSpeedSquared( p, params );
    const Scalar frozen = M::frozenSoundSpeedSquared( p, params );
    REQUIRE( equilibrium > frozen );
    const Scalar numerical = multiphase::FrozenAcoustics::evaluate( p, params );
    CHECK( numerical * numerical >= equilibrium * ( 1.0 - 1.0e-12 ) );
    CHECK( numerical * numerical >= frozen );
    Kokkos::Array<Scalar, Dim> inverse_dx;
    for ( std::size_t d = 0; d < Dim; ++d )
        inverse_dx[d] = 1.0;
    CHECK( (
        time_integrator::HyperbolicCFL<M, hydro::Adiabatic<M>>::inverseDt<Dim>(
            p, inverse_dx, params ) >= Dim * std::sqrt( equilibrium ) ) );
}

TEST_CASE( "Two-phase optics distinguishes neutral gas from ionized target",
           "[multiphase][model]" )
{
    using M = model::TwoPhaseModel;
    M::Params params;
    params.liquid = { 4.4, 6.0e8, 200.0, 118.71, 1.0 };
    params.gas = { 1.4, 0.0, 700.0, 28.0, 0.0 };
    Scalar p[M::nprim()]{}, u[M::ncons()];
    p[M::PrimitiveIndex::rho] = 3500.5;
    p[M::PrimitiveIndex::liquid_mass_fraction] = 3500.0 / 3500.5;
    p[M::PrimitiveIndex::alpha] = 0.5;
    p[M::PrimitiveIndex::p] = 1.0e5;
    M::primToCons( p, u, params );
    Scalar ne, te, z;
    M::electronState( u, p, params, ne, te, z );
    CHECK( ne == Catch::Approx( 3500.0 / ( 118.71 * physics::atomic_mass ) ) );
    CHECK( te ==
           Catch::Approx( ( 1.0e5 + 6.0e8 ) / ( 3.4 * 7000.0 * 200.0 ) ) );
    CHECK( z == 1.0 );
    params.liquid.ionization_Z = 0.0;
    M::electronState( u, p, params, ne, te, z );
    CHECK( ne == 0.0 );
    CHECK( z == 0.0 );
}

TEST_CASE( "Two-phase Thomas-Fermi charge uses intrinsic density and responds "
           "to heating",
           "[multiphase][model][ionization]" )
{
    using M = model::TwoPhaseModel;
    M::Params params;
    params.liquid = { 7.5200487803964435, 5667251563.866927, 210.0, 118.71,
                      0.0 };
    params.liquid.ionization_model = physics::IonizationModel::ThomasFermi;
    params.liquid.atomic_number = 50;
    params.gas.ionization_model = physics::IonizationModel::Neutral;
    REQUIRE( model::TwoPhaseEOS::valid( params ) );
    const Scalar density = 6980.0;
    Scalar cold_charge = 0.0;
    for ( Scalar alpha : { 0.1, 0.5, 1.0 } )
    {
        Scalar p[M::nprim()]{}, u[M::ncons()];
        p[M::PrimitiveIndex::rho] = density * alpha + 1.6 * ( 1.0 - alpha );
        p[M::PrimitiveIndex::alpha] = alpha;
        p[M::PrimitiveIndex::liquid_mass_fraction] =
            density * alpha / p[M::PrimitiveIndex::rho];
        p[M::PrimitiveIndex::p] = 101325.0;
        M::primToCons( p, u, params );
        Scalar ne, te, z;
        M::electronState( u, p, params, ne, te, z );
        CHECK( te == Catch::Approx( 593.0 ) );
        CHECK( ne == Catch::Approx( z * density * alpha /
                                    ( 118.71 * physics::atomic_mass ) ) );
        if ( alpha == 0.1 )
            cold_charge = z;
        CHECK( z == Catch::Approx( cold_charge ) );
        M::electronState( u, p, params, ne, te, z, false );
        CHECK( ne == 0.0 );
        CHECK( z == 0.0 );
        p[M::PrimitiveIndex::p] = 1.0e11;
        M::primToCons( p, u, params );
        M::electronState( u, p, params, ne, te, z );
        CHECK( z > cold_charge );
    }
    params.liquid.atomic_number = 0;
    CHECK_FALSE( model::TwoPhaseEOS::valid( params ) );
}

#if HELIOSK_DIM == 2

TEST_CASE( "Capillary pressure reconstruction preserves a resting Laplace jump",
           "[multiphase][surface_tension][model]" )
{
    using M = model::TwoPhaseModel;
    M::Params params;
    params.surface_tension = 0.55;
    const Scalar jump = params.surface_tension / 0.2;
    for ( int dir = 0; dir < 2; ++dir )
    {
        Scalar p[2][M::nprim()]{};
        for ( int side = 0; side < 2; ++side )
        {
            const Scalar alpha = side == 0 ? 0.8 : 0.2;
            p[side][M::PrimitiveIndex::rho] = 1.0 + 9.0 * alpha;
            p[side][M::PrimitiveIndex::alpha] = alpha;
            p[side][M::PrimitiveIndex::liquid_mass_fraction] =
                10.0 * alpha / p[side][M::PrimitiveIndex::rho];
            p[side][M::PrimitiveIndex::p] = 2.0 + jump * alpha;
        }
        REQUIRE( multiphase::reconstructCapillaryPressure(
            p[0], p[1],
            jump * ( p[1][M::PrimitiveIndex::alpha] -
                     p[0][M::PrimitiveIndex::alpha] ),
            params ) );
        CHECK( p[0][M::PrimitiveIndex::p] ==
               Catch::Approx( p[1][M::PrimitiveIndex::p] ) );
        Scalar flux[M::ncons()], velocity;
        using Wave = riemann::RoeAverage<M, hydro::Adiabatic<M>>;
        riemann::HLLC<M, Wave>::solve( params, p[0], p[1], dir, flux,
                                       velocity );
        CHECK( velocity == Catch::Approx( 0.0 ).margin( 1.0e-10 ) );
        CHECK( flux[M::ConservedIndex::rho] ==
               Catch::Approx( 0.0 ).margin( 1.0e-10 ) );
        CHECK( flux[M::ConservedIndex::E] ==
               Catch::Approx( 0.0 ).margin( 1.0e-6 ) );
        CHECK( flux[M::ConservedIndex::rhou + dir] ==
               Catch::Approx( 2.0 + 0.5 * jump ) );
    }
    Scalar left[M::nprim()]{}, right[M::nprim()]{};
    left[M::PrimitiveIndex::p] = 0.1;
    right[M::PrimitiveIndex::p] = 0.2;
    CHECK_FALSE(
        multiphase::reconstructCapillaryPressure( left, right, 1.0, params ) );
    CHECK( left[M::PrimitiveIndex::p] == 0.1 );
    CHECK( right[M::PrimitiveIndex::p] == 0.2 );

    params.liquid = { 2.0, 5.0 };
    params.gas = { 1.5, 0.0 };
    right[M::PrimitiveIndex::alpha] = 0.5;
    params.compressible_volume_fraction = true;
    CHECK_FALSE(
        multiphase::reconstructCapillaryPressure( left, right, 1.0, params ) );
    params.compressible_volume_fraction = false;
    REQUIRE(
        multiphase::reconstructCapillaryPressure( left, right, 1.0, params ) );
    CHECK( left[M::PrimitiveIndex::p] == Catch::Approx( 0.6 ) );
    CHECK( right[M::PrimitiveIndex::p] == Catch::Approx( -0.3 ) );
    // The next jump would drive the mixed side below its -2 pressure bound.
    CHECK_FALSE(
        multiphase::reconstructCapillaryPressure( left, right, 4.0, params ) );
    CHECK( left[M::PrimitiveIndex::p] == Catch::Approx( 0.6 ) );
    CHECK( right[M::PrimitiveIndex::p] == Catch::Approx( -0.3 ) );
}

TEST_CASE(
    "Capillary timestep limits wave CFL and scales with mesh and tension",
    "[multiphase][surface_tension][cfl]" )
{
    using M = model::TwoPhaseModel;
    using CFL = time_integrator::HyperbolicCFL<M, hydro::Adiabatic<M>>;
    M::Params params;
    params.surface_tension = 0.55;
    Scalar p[M::nprim()]{};
    p[M::PrimitiveIndex::rho] = 1.0;
    p[M::PrimitiveIndex::p] = 1.0e-6;
    Kokkos::Array<Scalar, 2> inv_dx{ 1000.0, 500.0 };
    const Scalar expected =
        params.capillary_cfl *
        std::sqrt( 1.0e-9 / ( 8.0 * physics::pi * params.surface_tension ) );
    for ( Scalar cfl : { 0.2, 0.8 } )
        CHECK( cfl / CFL::inverseDt<2>( p, inv_dx, params, cfl ) ==
               Catch::Approx( expected ) );
    params.surface_tension *= 4.0;
    CHECK( 0.2 / CFL::inverseDt<2>( p, inv_dx, params, 0.2 ) ==
           Catch::Approx( expected / 2.0 ) );
    params.surface_tension /= 4.0;
    inv_dx[0] *= 2.0;
    inv_dx[1] *= 2.0;
    CHECK( 0.2 / CFL::inverseDt<2>( p, inv_dx, params, 0.2 ) ==
           Catch::Approx( expected / std::pow( 2.0, 1.5 ) ) );
    params.surface_tension = 0.0;
    CHECK( 0.2 / CFL::inverseDt<2>( p, inv_dx, params, 0.2 ) ==
           Catch::Approx( 0.2 / ( std::sqrt( 1.4e-6 ) * 3000.0 ) ) );
    for ( Scalar invalid : { -0.1, std::numeric_limits<Scalar>::infinity() } )
    {
        params.surface_tension = invalid;
        CHECK_FALSE( model::TwoPhaseEOS::valid( params ) );
    }
}

#endif // end HELIOSK_DIM == 2

TEST_CASE( "Face restriction bounds partial mass and compressible volume "
           "fraction together",
           "[multiphase][positivity]" )
{
    using M = model::TwoPhaseModel;
    M::Params params{};
    Scalar p[M::nprim()]{}, u[M::ncons()]{}, f[M::ncons()]{}, v = 0;
    p[0] = 1;
    p[M::PrimitiveIndex::p] = 1;
    p[M::PrimitiveIndex::alpha] = 0.5;
    p[M::PrimitiveIndex::liquid_mass_fraction] = 0.1;
    M::primToCons( p, u, params );
    REQUIRE( hydro::isAdmissibleState<M>( u, params ) );
    Scalar reference[M::ncons()];
    M::fluxFromCons( u, 0, reference, params );
    f[M::ConservedIndex::liquid_mass] = 10;
    f[M::ConservedIndex::alpha] = -100;
    const auto theta = hydro::limitFlux<M>( u, u, f, v, 0, 0.1, params );
    CHECK( theta > 0 );
    CHECK( theta < 1 );
    CHECK( hydro::admissibleContribution<M>( u, f, 0.1, v, params, reference,
                                             0 ) );
    CHECK( hydro::admissibleContribution<M>( u, f, -0.1, v, params, reference,
                                             0 ) );
    u[M::ConservedIndex::alpha] = 1.01;
    CHECK( hydro::stateError<M>( u, params ) ==
           hydro::StateError::Composition );
}

TEST_CASE( "Shared flux leaves roundoff for the unsplit composition update",
           "[multiphase][positivity][roundoff]" )
{
    using M = model::TwoPhaseModel;
    M::Params params;
    params.compressible_volume_fraction = true;
    for ( int c : { M::ConservedIndex::liquid_mass, M::ConservedIndex::alpha } )
        for ( Scalar endpoint : { 0.0, 1.0 } )
        {
            CAPTURE( c, endpoint );
            Scalar p[M::nprim()]{}, u[M::ncons()], f[M::ncons()],
                reference[M::ncons()];
            p[M::PrimitiveIndex::rho] = p[M::PrimitiveIndex::p] = 1;
            p[M::PrimitiveIndex::alpha] =
                p[M::PrimitiveIndex::liquid_mass_fraction] = endpoint;
            M::primToCons( p, u, params );
            M::fluxFromCons( u, 0, reference, params );
            M::fluxFromCons( u, 0, f, params );
            const Scalar tolerance =
                c == M::ConservedIndex::alpha ? 1.e-12 : 1.e-10;
            f[c] = ( 2 * endpoint - 1 ) *
                   ( tolerance - 4 * Kokkos::epsilon_v<Scalar> );
            Scalar trial[M::ncons()];
            M::primToCons( p, trial, params );
            trial[c] += f[c];
            REQUIRE( hydro::isAdmissibleState<M>( trial, params ) );
            CHECK_FALSE( hydro::admissibleContribution<M>( u, f, 1, 0, params,
                                                           reference, 0 ) );
            Scalar velocity = 0;
            const Scalar theta =
                hydro::limitFlux<M>( u, u, f, velocity, 0, 1, params );
            REQUIRE( theta > 0 );
            REQUIRE( theta < 1 );
            for ( Scalar weight : { -1.0, 1.0 } )
                CHECK( hydro::admissibleContribution<M>(
                    u, f, weight, velocity, params, reference, 0 ) );
            CHECK( u[c] == endpoint );

            // A uniform state in the margin needs no flux correction.
            M::fluxFromCons( trial, 0, f, params );
            CHECK( hydro::limitFlux<M>( trial, trial, f, velocity, 0, 1,
                                        params ) == 1 );
        }
}

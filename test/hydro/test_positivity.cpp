//---------------------------------------------------------------------------//
/*! \file test_positivity.cpp
    \brief Regression tests for near-vacuum reconstruction and face updates.
*/
#include "hydro/positivity.hpp"
#include "hydro/reconstruction/weno5.hpp"
#include "model/eos/ideal_gas.hpp"
#include "model/euler_model.hpp"
#include "model/navier_stokes_model.hpp"
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <limits>

using namespace heliosk;
using Gas = model::EulerModel<model::eos::IdealGas>;

TEST_CASE( "Positive Mach 5 wake stencils can undershoot at the face",
           "[hydro][positivity]" )
{
    // Primitive densities from the first Ma 5 wake at t = 0.5.
    Scalar s[5] = { 0.00230258, 0.00153691, 0.000225017, 0.00295797,
                    0.00326685 };
    Scalar left, right;
    hydro::Weno5JS::reconstructFace( s, s, left, right );
    REQUIRE( left < 0 );
    Scalar center[Gas::nprim()]{}, face[Gas::nprim()]{};
    center[0] = s[2];
    center[Gas::PrimitiveIndex::p] = 1;
    face[0] = left;
    face[1] = 3;
    face[Gas::PrimitiveIndex::p] = 0.5;
    const Scalar theta = hydro::limitFaceState<Gas>( center, face, {} );
    CHECK( theta > 0 );
    CHECK( theta < 1 );
    CHECK( face[0] > hydro::density_min );
    CHECK( face[1] == Catch::Approx( 3 * theta ) );
    CHECK( face[Gas::PrimitiveIndex::p] == Catch::Approx( 1 - 0.5 * theta ) );
    CHECK( hydro::limitFaceState<Gas>( center, face, {} ) == 1 );
    face[Gas::PrimitiveIndex::p] = -100;
    CHECK( hydro::limitFaceState<Gas>( center, face, {} ) < 1 );
    CHECK( face[Gas::PrimitiveIndex::p] > hydro::pressure_min );
    face[1] = std::numeric_limits<Scalar>::quiet_NaN();
    CHECK( hydro::limitFaceState<Gas>( center, face, {} ) == 0 );
    for ( int c = 0; c < Gas::nprim(); ++c )
        CHECK( face[c] == center[c] );
}

TEST_CASE( "Shared flux limits pressure and density on both sides",
           "[hydro][positivity]" )
{
    Gas::Params params{ 1.4 };
    Scalar u[Gas::ncons()]{};
    u[0] = 1;
    u[Gas::ConservedIndex::E] = 2.5;
    Scalar velocity = 0;
    Scalar flux[Gas::ncons()]{};
    Scalar reference[Gas::ncons()];
    Gas::fluxFromCons( u, 0, reference, params );
    flux[1] = 1;
    CHECK( hydro::limitFlux<Gas>( u, u, flux, velocity, 0, 0.1, params ) == 1 );
    for ( int m : { 0, 1, static_cast<int>( Gas::ConservedIndex::E ) } )
    {
        for ( int c = 0; c < Gas::ncons(); ++c )
            flux[c] = 0;
        flux[m] = 100;
        const auto theta =
            hydro::limitFlux<Gas>( u, u, flux, velocity, 0, 0.1, params );
        CHECK( theta > 0 );
        CHECK( theta < 1 );
        CHECK( hydro::admissibleContribution<Gas>( u, flux, -0.1, velocity,
                                                   params, reference, 0 ) );
        CHECK( hydro::admissibleContribution<Gas>( u, flux, 0.1, velocity,
                                                   params, reference, 0 ) );
    }
    flux[0] = std::numeric_limits<Scalar>::infinity();
    CHECK( hydro::limitFlux<Gas>( u, u, flux, velocity, 0, 0.1, params ) == 0 );
    CHECK( flux[0] == 0 );
    u[Gas::ConservedIndex::E] = 0;
    CHECK( hydro::stateError<Gas>( u, params ) == hydro::StateError::Pressure );
    u[0] = 0;
    CHECK( hydro::stateError<Gas>( u, params ) == hydro::StateError::Density );
}

TEST_CASE( "Heat flux limiting preserves positive thermal energy",
           "[hydro][positivity][viscous]" )
{
    using NS = model::NavierStokesModel<model::eos::IdealGas>;
    NS::Params params;
    params.enabled = true;
    Scalar u[NS::ncons()]{}, f[NS::ncons()]{}, v = 0;
    u[0] = 1;
    u[NS::ConservedIndex::E] = 2.5;
    Scalar reference[NS::ncons()];
    NS::fluxFromCons( u, 0, reference, params );
    f[NS::ConservedIndex::E] = -500;
    const auto theta = hydro::limitFlux<NS>( u, u, f, v, 0, 0.1, params );
    CHECK( theta > 0 );
    CHECK( theta < 1 );
    CHECK( hydro::admissibleContribution<NS>( u, f, 0.1, v, params, reference,
                                              0 ) );
}

TEST_CASE( "Fast uniform flow and small flux perturbations retain high order",
           "[hydro][positivity]" )
{
    Gas::Params params{ 1.4 };
    Scalar p[Gas::nprim()]{}, u[Gas::ncons()], f[Gas::ncons()];
    p[0] = 1.4;
    p[1] = 5;
    p[Gas::PrimitiveIndex::p] = 1;
    Gas::primToCons( p, u, params );
    Gas::fluxFromPrim( p, 0, f, params );
    f[0] += 1.0e-6;
    Scalar velocity = 5;
    const Scalar original = f[0];
    CHECK( hydro::limitFlux<Gas>( u, u, f, velocity, 0, 1.6 / 7, params ) ==
           1 );
    CHECK( f[0] == original );
}

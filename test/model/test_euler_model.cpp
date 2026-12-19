#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "model/eos/ideal_gas.hpp"
#include "model/euler_model.hpp"

using heliosk::Dim;
using heliosk::Scalar;
using heliosk::model::EulerModel;
using heliosk::model::eos::IdealGas;

using Euler = EulerModel<IdealGas>;

static_assert( heliosk::model::EulerFluxModel<Euler> );
static_assert( !heliosk::model::ViscousModel<Euler> );

constexpr Euler::Params params{ 1.4 };

TEST_CASE( "Euler component counts match dimension", "[model][euler]" )
{
    REQUIRE( Euler::ncons() == static_cast<int>( Dim ) + 2 );
    REQUIRE( Euler::nprim() == static_cast<int>( Dim ) + 2 );
    REQUIRE( Euler::numMass() == 1 );
    REQUIRE( Euler::massIndices()[0] == Euler::ConservedIndex::rho );
}

TEST_CASE( "prim-cons conversion roundtrips", "[model][euler]" )
{
    Scalar P[Euler::PrimitiveIndex::nprim]{}, C[Euler::ConservedIndex::ncons],
        P2[Euler::PrimitiveIndex::nprim];
    P[Euler::PrimitiveIndex::rho] = 1.0;
    P[Euler::PrimitiveIndex::u] = 1.0;
    P[Euler::PrimitiveIndex::p] = 1.0;

    Euler::primToCons( P, C, params );

    // rho e = p/(gamma-1) = 2.5, kinetic = 0.5, E = 3.0.
    REQUIRE( C[Euler::ConservedIndex::rho] == Catch::Approx( 1.0 ) );
    REQUIRE( C[Euler::ConservedIndex::rhou] == Catch::Approx( 1.0 ) );
    REQUIRE( C[Euler::ConservedIndex::E] == Catch::Approx( 3.0 ) );

    Euler::consToPrim( C, P2, params );
    for ( int n = 0; n < Euler::PrimitiveIndex::nprim; ++n )
        REQUIRE( P2[n] == Catch::Approx( P[n] ) );
}

TEST_CASE( "physical flux of a simple state", "[model][euler]" )
{
    Scalar P[Euler::PrimitiveIndex::nprim]{}, F[Euler::ConservedIndex::ncons];
    P[Euler::PrimitiveIndex::rho] = 1.0;
    P[Euler::PrimitiveIndex::u] = 1.0;
    P[Euler::PrimitiveIndex::p] = 1.0;

    Euler::fluxFromPrim( P, 0, F, params );

    // F_x = (rho u, rho u^2 + p, rho u v, rho u w, (E+p) u).
    REQUIRE( F[Euler::ConservedIndex::rho] == Catch::Approx( 1.0 ) );
    REQUIRE( F[Euler::ConservedIndex::rhou] == Catch::Approx( 2.0 ) );
    REQUIRE( F[Euler::ConservedIndex::E] == Catch::Approx( 4.0 ) );
    for ( std::size_t d = 1; d < Dim; ++d )
        REQUIRE( F[Euler::ConservedIndex::rhou + d] == Catch::Approx( 0.0 ) );
}

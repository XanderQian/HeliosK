#include <catch2/catch_test_macros.hpp>
#include <catch2/catch_approx.hpp>

#include "model/eos/idealgas.hpp"
#include "model/euler_model.hpp"

using heliosk::Dim;
using heliosk::Scalar;
using heliosk::model::EulerModel;
using heliosk::model::eos::IdealGas;

using Euler = EulerModel<IdealGas>;

namespace
{
constexpr Euler::Params params{ 1.4 };

// Primitive state: rho = 1, u = (1, 0, 0), p = 1, padded to nprim.
void makeState( Scalar* P )
{
    for ( int n = 0; n < Euler::PIdx::nprim; ++n )
        P[n] = 0.0;
    P[Euler::PIdx::rho] = 1.0;
    P[Euler::PIdx::u] = 1.0;
    P[Euler::PIdx::p] = 1.0;
}
} // namespace

TEST_CASE( "Euler component counts match dimension", "[model][euler]" )
{
    REQUIRE( Euler::ncons() == (int)Dim + 2 );
    REQUIRE( Euler::nprim() == (int)Dim + 2 );
    REQUIRE( Euler::numMass() == 1 );
    REQUIRE( Euler::massIndices()[0] == Euler::CIdx::rho );
}

TEST_CASE( "prim-cons conversion roundtrips", "[model][euler]" )
{
    Scalar P[Euler::PIdx::nprim], C[Euler::CIdx::ncons],
        P2[Euler::PIdx::nprim];
    makeState( P );

    Euler::primToCons( P, C, params );

    // rho e = p/(gamma-1) = 2.5, kinetic = 0.5, E = 3.0.
    REQUIRE( C[Euler::CIdx::rho] == Catch::Approx( 1.0 ) );
    REQUIRE( C[Euler::CIdx::rhou] == Catch::Approx( 1.0 ) );
    REQUIRE( C[Euler::CIdx::E] == Catch::Approx( 3.0 ) );

    Euler::consToPrim( C, P2, params );
    for ( int n = 0; n < Euler::PIdx::nprim; ++n )
        REQUIRE( P2[n] == Catch::Approx( P[n] ) );
}

TEST_CASE( "physical flux of a simple state", "[model][euler]" )
{
    Scalar P[Euler::PIdx::nprim], F[Euler::CIdx::ncons];
    makeState( P );

    Euler::fluxFromPrim( P, 0, F, params );

    // F_x = (rho u, rho u^2 + p, rho u v, rho u w, (E+p) u).
    REQUIRE( F[Euler::CIdx::rho] == Catch::Approx( 1.0 ) );
    REQUIRE( F[Euler::CIdx::rhou] == Catch::Approx( 2.0 ) );
    REQUIRE( F[Euler::CIdx::E] == Catch::Approx( 4.0 ) );
    for ( std::size_t d = 1; d < Dim; ++d )
        REQUIRE( F[Euler::CIdx::rhou + d] == Catch::Approx( 0.0 ) );
}

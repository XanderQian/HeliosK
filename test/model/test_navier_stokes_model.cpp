#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "model/eos/ideal_gas.hpp"
#include "model/navier_stokes_model.hpp"

using heliosk::Dim;
using heliosk::Scalar;
using heliosk::model::NavierStokesModel;
using heliosk::model::eos::IdealGas;

using NS = NavierStokesModel<IdealGas>;

static_assert( heliosk::model::EulerFluxModel<NS> );
static_assert( heliosk::model::ViscousModel<NS> );

constexpr NS::Params params{ { 1.4 }, true, 0.1, 0.0, 0.5 };

TEST_CASE( "Navier-Stokes primitive-conservative conversion roundtrips",
           "[model][navier_stokes]" )
{
    REQUIRE( NS::ncons() == static_cast<int>( Dim ) + 2 );
    REQUIRE( NS::nprim() == static_cast<int>( Dim ) + 2 );

    Scalar P[NS::PrimitiveIndex::nprim]{};
    P[NS::PrimitiveIndex::rho] = 1.2;
    P[NS::PrimitiveIndex::u] = 0.4;
    P[NS::PrimitiveIndex::u + 1] = -0.3;
    P[NS::PrimitiveIndex::p] = 2.0;

    Scalar C[NS::ConservedIndex::ncons]{};
    Scalar P2[NS::PrimitiveIndex::nprim]{};
    NS::primToCons( P, C, params );
    NS::consToPrim( C, P2, params );
    for ( int n = 0; n < NS::PrimitiveIndex::nprim; ++n )
        REQUIRE( P2[n] == Catch::Approx( P[n] ).margin( 1e-14 ) );
}

TEST_CASE( "Navier-Stokes and Euler have the same inviscid flux",
           "[model][navier_stokes]" )
{
    using Euler = heliosk::model::EulerModel<IdealGas>;
    constexpr NS::Params gas{ { 1.6 }, true, 0.1, 0.2, 0.8 };
    Scalar p[NS::nprim()]{};
    p[NS::PrimitiveIndex::rho] = 1.25;
    p[NS::PrimitiveIndex::u] = 0.6;
    p[NS::PrimitiveIndex::u + 1] = -0.2;
    p[NS::PrimitiveIndex::p] = 3.0;
    Scalar conserved[NS::ncons()];
    NS::primToCons( p, conserved, gas );
    for ( int dir = 0; dir < static_cast<int>( Dim ); ++dir )
    {
        Scalar euler[NS::ncons()], navier_stokes[NS::ncons()];
        Euler::fluxFromPrim( p, dir, euler, gas );
        NS::fluxFromCons( conserved, dir, navier_stokes, gas );
        for ( int c = 0; c < NS::ncons(); ++c )
            CHECK( navier_stokes[c] == Catch::Approx( euler[c] ) );
    }
}

TEST_CASE( "Navier-Stokes transport coefficients follow the Prandtl closure",
           "[model][navier_stokes]" )
{
    REQUIRE( NS::temperature( 1.2, 2.4 ) == Catch::Approx( 2.0 ) );
    REQUIRE( NS::shearViscosity( params ) == Catch::Approx( 0.1 ) );
    REQUIRE( NS::secondViscosity( params ) ==
             Catch::Approx( -0.1 * 2.0 / 3.0 ) );
    REQUIRE( NS::isochoricHeatCapacity( params ) == Catch::Approx( 2.5 ) );
    REQUIRE( NS::isobaricHeatCapacity( params ) == Catch::Approx( 3.5 ) );
    REQUIRE( NS::thermalConductivity( params ) == Catch::Approx( 0.7 ) );

    auto no_conduction = params;
    no_conduction.prandtl = 0.0;
    REQUIRE( NS::thermalConductivity( no_conduction ) == 0.0 );
}

TEST_CASE( "Navier-Stokes viscous stress tensor components",
           "[model][navier_stokes]" )
{
    Scalar grad[Dim][Dim]{};
    grad[0][0] = 1.0; // du/dx
    grad[0][1] = 2.0; // du/dy
    grad[1][0] = 3.0; // dv/dx
    grad[1][1] = 4.0; // dv/dy
    if constexpr ( Dim == 3 )
    {
        grad[2][2] = 2.0; // dw/dz
    }

    const Scalar mu = params.shear_viscosity;
    const Scalar lambda = NS::secondViscosity( params );
    Scalar divergence = grad[0][0] + grad[1][1];
    if constexpr ( Dim == 3 )
        divergence += grad[2][2];

    REQUIRE( NS::viscousStress( grad, 0, 0, params ) ==
             Catch::Approx( 2.0 * mu * grad[0][0] + lambda * divergence ) );
    REQUIRE( NS::viscousStress( grad, 0, 1, params ) ==
             Catch::Approx( mu * ( grad[0][1] + grad[1][0] ) ) );
    REQUIRE( NS::viscousStress( grad, 1, 1, params ) ==
             Catch::Approx( 2.0 * mu * grad[1][1] + lambda * divergence ) );
}

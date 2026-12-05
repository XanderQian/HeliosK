#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "model/eos/idealgas.hpp"
#include "model/ns_model.hpp"

using heliosk::Dim;
using heliosk::Scalar;
using heliosk::model::NSModel;
using heliosk::model::eos::IdealGas;

using NS = NSModel<IdealGas>;

namespace
{
NS::Params makeParams()
{
    NS::Params params{};
    params.gamma = 1.4;
    params.enabled = true;
    params.shear_viscosity = 0.1;
    params.bulk_viscosity = 0.0;
    params.prandtl = 0.5;
    return params;
}
} // namespace

TEST_CASE( "Navier-Stokes primitive-conservative conversion roundtrips",
           "[model][navier_stokes]" )
{
    const auto params = makeParams();
    static_assert( NS::uses_euler_flux );
    static_assert( NS::is_viscous );
    REQUIRE( NS::ncons() == static_cast<int>( Dim ) + 2 );
    REQUIRE( NS::nprim() == static_cast<int>( Dim ) + 2 );

    Scalar P[NS::PIdx::nprim]{};
    P[NS::PIdx::rho] = 1.2;
    P[NS::PIdx::u] = 0.4;
    P[NS::PIdx::u + 1] = -0.3;
    P[NS::PIdx::p] = 2.0;

    Scalar C[NS::CIdx::ncons]{};
    Scalar P2[NS::PIdx::nprim]{};
    NS::primToCons( P, C, params );
    NS::consToPrim( C, P2, params );
    for ( int n = 0; n < NS::PIdx::nprim; ++n )
        REQUIRE( P2[n] == Catch::Approx( P[n] ).margin( 1e-14 ) );
}

TEST_CASE( "Navier-Stokes transport coefficients follow the Prandtl closure",
           "[model][navier_stokes]" )
{
    const auto params = makeParams();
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
    const auto params = makeParams();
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

//---------------------------------------------------------------------------//
/*! \file test_sharp_reconstruction.cpp
    \brief Hydro stencils and two-material ghost states across a block face.
*/
#include "hydro/positivity.hpp"
#include "multiphase/ghost_fluid.hpp"
#include "solver/compressible_flow.hpp"
#include <array>
#include <catch2/catch_approx.hpp>
#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_test_macros.hpp>
#include <cmath>

namespace heliosk
{
namespace test
{
//---------------------------------------------------------------------------//
TEST_CASE( "Sharp face traces contract only at the material pressure bound",
           "[sharp_interface][reconstruction][positivity]" )
{
    using Phase = model::SharpPhaseModel;
    using P = Phase::PrimitiveIndex;
    for ( const Scalar offset : { 8., 0. } )
    {
        CAPTURE( offset );
        const Phase::Params material{ 2, offset };
        const Scalar center[] = { 2, 0, 0, 1 - offset };
        const std::array<Scalar, 4> trace{ 3, 0.25, -0.5, 0.25 - offset };
        auto face = trace;
        CHECK( hydro::limitFaceState<Phase>( center, face.data(), material ) ==
               1 );
        CHECK( face == trace );

        face[P::p] = -1 - offset;
        const Scalar theta =
            hydro::limitFaceState<Phase>( center, face.data(), material );
        CHECK( theta > 0.49 );
        CHECK( theta < 0.5 );
        CHECK( face[P::p] + offset > hydro::pressure_min );
        CHECK( face[P::p] ==
               Catch::Approx( 1 - offset - 2 * theta ).margin( 1.e-13 ) );
        CHECK( face[P::rho] == Catch::Approx( 2 + theta ) );
        CHECK( face[P::u] == Catch::Approx( 0.25 * theta ) );
        CHECK( face[P::u + 1] == Catch::Approx( -0.5 * theta ) );
    }

    // The contracted pressure can round back to the acoustic boundary.
    const Phase::Params water{ 4.4, 6.0e8 };
    const Scalar center[] = { 1, 0, 0, std::nextafter( -6.0e8, 0.0 ) };
    Scalar face[] = { 1, 0, 0, -6.0e8 };
    hydro::limitFaceState<Phase>( center, face, water );
    CHECK( face[P::p] + water.pressure_offset > hydro::pressure_min );
}

//---------------------------------------------------------------------------//
TEST_CASE( "Sharp flux limiting checks shifted pressure on both sides",
           "[sharp_interface][flux][positivity]" )
{
    using Phase = model::SharpPhaseModel;
    constexpr Scalar beta = 0.25;
    const Scalar p[] = { 1, 0, 0, 1 };
    for ( const Scalar offset : { 8., 0. } )
    {
        const Phase::Params material{ 2, offset };
        Scalar u[4];
        Phase::primToCons( p, u, material );
        // With gamma = 2 these energy transfers drive the left pressure
        // to -1 or the right pressure to -11 before limiting.
        for ( const Scalar energy_flux : { 8., -48. } )
        {
            CAPTURE( offset, energy_flux );
            Scalar flux[] = { 0, 1, 0, energy_flux }, velocity = 0;
            const Scalar theta = hydro::limitFlux<Phase>( u, u, flux, velocity,
                                                          0, beta, material );
            const Scalar drop = beta * std::abs( energy_flux );
            if ( drop < 1 + offset )
                CHECK( theta == 1 );
            else
                CHECK(
                    theta ==
                    Catch::Approx( ( 1 + offset ) / drop ).epsilon( 1.e-8 ) );
            const Scalar limited = flux[Phase::ConservedIndex::E];
            CHECK( limited == Catch::Approx( theta * energy_flux ) );
            CHECK( 1 + offset - beta * std::abs( limited ) >
                   hydro::pressure_min );
        }
    }
}

//---------------------------------------------------------------------------//
TEMPLATE_TEST_CASE(
    "Sharp phases reconstruct their own stencil up to a shared block face",
    "[sharp_interface][reconstruction]", hydro::MusclMC, hydro::Weno1,
    hydro::Linear, hydro::Upwind3, hydro::Upwind5, hydro::Weno3JS,
    hydro::Weno3Z, hydro::Weno3N, hydro::Weno3FP, hydro::Weno5JS, hydro::Weno5Z,
    hydro::Weno6CU, hydro::Weno6CUM1, hydro::Weno6CUM2, hydro::Weno7JS,
    hydro::Weno7Z, hydro::Weno9JS, hydro::Teno5, hydro::Teno5A, hydro::Teno6,
    hydro::Teno6A, hydro::CharacteristicWeno5Z, hydro::HybridCentralWeno )
{
    using Phase = model::SharpPhaseModel;
    using C = ModelType::ConservedIndex;
    namespace sharp = multiphase::sharp;
    constexpr int r = TestType::requiredNumGhost();
    constexpr int ng = 2 * std::max( 2, r ), n = 32;
    FlowMesh mesh( MPI_COMM_SELF, { -1, 0 }, { 1, 1 }, { 2 * n, n },
                   { false, false }, ng, 0, { n, n } );
    ConservedField state( "material_contact", mesh.localGrid() );
    solver::CompressibleFlow::FaceFluxes faces( mesh.localGrid() );
    ModelType::Params params;
    params.liquid.gamma = 2.4;
    params.liquid.pressure_offset = 2;
    constexpr Scalar density[] = { 4, 1 };

    // Stretch phi so the last WENO9 donor is well outside the 4h band.
    // Keep the wrong phase admissible but unmistakably different.
    auto u = Kokkos::create_mirror_view( state.view() );
    const auto low = mesh.blockLowCorners<Kokkos::HostSpace>();
    for ( int b = 0; b < 2; ++b )
        for ( int i = 0; i < n + 2 * ng; ++i )
            for ( int j = 0; j < n + 2 * ng; ++j )
            {
                const int x = ( low( b, 0 ) < 0 ? -n : 0 ) + i - ng;
                // A liquid tip also exercises transverse pressure sensing
                // where the only physical donor lies on a diagonal.
                const bool tip = x == 5 && j == ng + 5;
                const bool gas = x >= 0 && !tip;
                u( b, i, j, C::phi ) = tip ? 0.5 / n : -2 * ( x + 0.5 ) / n;
                for ( int phase : { 0, 1 } )
                {
                    const Scalar rho =
                        density[phase] +
                        ( std::abs( x ) > 8 ? 0.025 * std::sin( 0.4 * x ) : 0 );
                    const Scalar p[] = { gas == phase ? rho : 12.0, 3, -0.125,
                                         gas == phase ? 1.0 : 8.0 };
                    Scalar q[4];
                    Phase::primToCons( p, q,
                                       phase ? params.gas : params.liquid );
                    for ( int c = 0; c < 4; ++c )
                        u( b, i, j, 4 * phase + c ) = q[c];
                }
            }
    Kokkos::deep_copy( state.view(), u );
    Kokkos::View<int, MemorySpace> phase_error( "phase_error" );
    sharp::extendPhaseStates<TestType>( state, mesh, params, {},
                                        phase_error.data() );
    REQUIRE( Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace{},
                                                  phase_error )() == 0 );
    sharp::computeFlux<0, TestType>( state, faces, mesh, params, 1.e-5 );
    Kokkos::deep_copy( u, state.view() );
    const auto flux = Kokkos::create_mirror_view_and_copy(
        Kokkos::HostSpace{}, faces.flux<0>().view() );
    constexpr int j = ng + n / 2;
    for ( int b = 0; b < 2; ++b )
    {
        const int edge = low( b, 0 ) < 0 ? ng + n : ng;
        if constexpr ( std::same_as<TestType, hydro::HybridCentralWeno> )
            if ( low( b, 0 ) >= 0 )
            {
                Scalar diagonal[4];
                sharp::phasePrimitive( u, b, ng + 6, ng + 6, 0, diagonal,
                                       params );
                CHECK( diagonal[0] == Catch::Approx( density[0] ) );
                CHECK( diagonal[3] == Catch::Approx( 1.0 ) );
            }
        for ( int phase : { 0, 1 } )
        {
            CAPTURE( b, phase );
            const auto& material = phase ? params.gas : params.liquid;
            for ( int i = edge - r; i < edge + r; ++i )
                CHECK( u( b, i, j, 4 * phase ) ==
                       Catch::Approx( density[phase] ) );
            const Scalar contact[] = { density[phase], 3, -0.125, 1 };
            Scalar expected[4];
            Phase::fluxFromPrim( contact, 0, expected, material );
            for ( int c = 0; c < 4; ++c )
                CHECK( flux( b, edge, j, 4 * phase + c ) ==
                       Catch::Approx( expected[c] ).epsilon( 1.e-10 ) );
        }

        // On the smooth supersonic profile the left trace sets the mass
        // flux. The hybrid scheme instead uses its sixth-order central flux.
        const int phase = low( b, 0 ) < 0 ? 0 : 1;
        const auto& material = phase ? params.gas : params.liquid;
        constexpr int i = ng + n / 2;
        Scalar p[2 * r][4];
        for ( int s = 0; s < 2 * r; ++s )
            sharp::phasePrimitive( u, b, i + s - r, j, phase, p[s], params );
        Scalar expected[4];
        if constexpr ( std::same_as<TestType, hydro::HybridCentralWeno> )
            riemann::centralFlux<Phase>( material, p, 0, expected );
        else
        {
            Scalar left[4], right[4];
            if constexpr ( std::same_as<TestType, hydro::CharacteristicWeno5Z> )
                TestType::template reconstruct<0, Phase>( p, material, left,
                                                          right );
            else
                hydro::reconstructPrimitives<TestType>( p, left, right );
            Phase::fluxFromPrim( left, 0, expected, material );
        }
        for ( int c = 0; c < 4; ++c )
        {
            CHECK( flux( b, i, j, 4 * phase + c ) ==
                   Catch::Approx( expected[c] ).epsilon( 1.e-10 ) );
            CHECK( flux( b, i, j, 4 * ( 1 - phase ) + c ) == 0 );
        }
    }
}

//---------------------------------------------------------------------------//
TEST_CASE( "Stiffened-gas waves and central energy flux use shifted pressure",
           "[sharp_interface][reconstruction]" )
{
    using Phase = model::SharpPhaseModel;
    using Ideal = model::EulerModel<model::eos::IdealGas>;
    using Weno = hydro::CharacteristicWeno5Z;
    using Hybrid = hydro::HybridCentralWeno;
    Phase::Params liquid;
    liquid.gamma = 2.4;
    liquid.pressure_offset = 8;
    const Ideal::Params ideal{ liquid.gamma };
    Scalar p[6][4], shifted[6][4];
    for ( int s = 0; s < 6; ++s )
    {
        p[s][0] = 2 + 0.01 * s;
        p[s][1] = 0.125;
        p[s][2] = 0.01 * s;
        p[s][3] = s < 3 ? 1.0 : 1.125;
        for ( int c = 0; c < 4; ++c )
            shifted[s][c] = p[s][c] + ( c == 3 ? liquid.pressure_offset : 0 );
    }
    const Scalar jump =
        riemann::AllSpeedHLLC<Phase>::pressureJump( p[2][3], p[3][3], liquid );
    CHECK( jump == Catch::Approx( 0.125 / 18.125 ) );
    CHECK( Hybrid::order<Phase>( p, liquid, jump ) == 6 );
    Scalar face[2][4], reference[2][4];
    Weno::reconstruct<1, Phase>( p, liquid, face[0], face[1] );
    Weno::reconstruct<1, Ideal>( shifted, ideal, reference[0], reference[1] );
    for ( int side : { 0, 1 } )
        for ( int c = 0; c < 4; ++c )
            CHECK( face[side][c] ==
                   Catch::Approx( reference[side][c] -
                                  ( c == 3 ? liquid.pressure_offset : 0 ) )
                       .margin( 1.e-12 ) );
    Scalar flux[4], ideal_flux[4];
    riemann::centralFlux<Phase>( liquid, p, 1, flux );
    riemann::centralFlux<Ideal>( ideal, shifted, 1, ideal_flux );
    // Only the normal momentum flux changes under the pressure shift.
    for ( int c = 0; c < 4; ++c )
        CHECK( flux[c] ==
               Catch::Approx( ideal_flux[c] -
                              ( c == 2 ? liquid.pressure_offset : 0 ) )
                   .margin( 1.e-12 ) );
}
} // namespace test
} // namespace heliosk

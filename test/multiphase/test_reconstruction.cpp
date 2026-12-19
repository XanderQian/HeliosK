//---------------------------------------------------------------------------//
/*! \file test_reconstruction.cpp
    \brief Two-material face reconstruction and Riemann fluxes.
*/
#ifdef HELIOSK_MODEL_TWO_PHASE

#include "hydro/positivity.hpp"
#include "multiphase/conservative_level_set.hpp"
#include "solver/compressible_scheme.hpp"
#include <catch2/catch_approx.hpp>
#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_test_macros.hpp>
#include <cmath>

namespace heliosk
{
namespace test
{

//---------------------------------------------------------------------------//
TEMPLATE_TEST_CASE(
    "Supersonic two-phase fluxes can overwrite the upwind face state",
    "[multiphase][riemann]", (riemann::HLLC<ModelType, WaveSpeedType>),
    (riemann::HLL<ModelType, WaveSpeedType>),
    (riemann::HLLE<ModelType, WaveSpeedType>))
{
    using M = model::TwoPhaseModel;
    using P = M::PrimitiveIndex;
    using C = M::ConservedIndex;
    static_assert( M::nprim() == M::ncons() );
    const M::Params params{};
    for ( const Scalar speed : { -3.0, 3.0 } )
    {
        CAPTURE( speed );
        Scalar left[M::nprim()]{}, right[M::nprim()]{};
        left[P::rho] = right[P::rho] = 1.0;
        left[P::u] = right[P::u] = speed;
        Scalar* upwind = speed > 0 ? left : right;
        left[P::p] = right[P::p] = 0.5;
        upwind[P::p] = 1.0;

        Scalar flux[M::ncons()];
        TestType::solve( params, left, right, 0, flux );
        CHECK( flux[C::rhou] == Catch::Approx( 10.0 ) );
        CHECK( flux[C::E] == Catch::Approx( 8.0 * speed ) );

        Scalar normal_velocity;
        TestType::solve( params, left, right, 0, upwind, normal_velocity );
        CHECK( normal_velocity == speed );
        for ( int c = 0; c < M::ncons(); ++c )
        {
            CAPTURE( c );
            CHECK( upwind[c] == Catch::Approx( flux[c] ) );
        }
    }
}

//! Run the selected stencil on the same execution space as the solver.
template <class R>
struct TwoPhaseStencil
{
    static constexpr int n = model::TwoPhaseModel::nprim();
    struct Traces
    {
        Scalar left[n], right[n];
        int limited;
    };

    model::TwoPhaseModel::Params params{};
    Scalar primitive[2 * R::requiredNumGhost()][n]{};
    Kokkos::View<Traces> traces{ "two_phase_traces" };

    KOKKOS_INLINE_FUNCTION void operator()( int ) const
    {
        traces().limited = multiphase::reconstructFace<R>(
            primitive, traces().left, traces().right, params );
    }

    Traces reconstruct() const
    {
        Kokkos::parallel_for( "two_phase_stencil", 1, *this );
        return Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace{},
                                                    traces )();
    }
};

TEMPLATE_TEST_CASE(
    "Two-phase faces use the selected hydro stencil and preserve contacts",
    "[multiphase][reconstruction]", hydro::Weno1, hydro::Linear, hydro::Upwind3,
    hydro::Upwind5, hydro::Weno3JS, hydro::Weno3Z, hydro::Weno3N,
    hydro::Weno3FP, hydro::Weno5JS, hydro::Weno5Z, hydro::Weno6CU,
    hydro::Weno6CUM1, hydro::Weno6CUM2, hydro::Weno7JS, hydro::Weno7Z,
    hydro::Weno9JS, hydro::Teno5, hydro::Teno5A, hydro::Teno6, hydro::Teno6A )
{
    using M = model::TwoPhaseModel;
    using P = M::PrimitiveIndex;
    constexpr int ng = TestType::requiredNumGhost();
    constexpr int n = M::nprim();
    TwoPhaseStencil<TestType> stencil;
    auto& primitive = stencil.primitive;

    SECTION( "nonlinear profiles in every primitive component" )
    {
        for ( int s = 0; s < 2 * ng; ++s )
            for ( int c = 0; c < n; ++c )
                primitive[s][c] =
                    0.4 + 0.2 * std::sin( 0.6 * ( s - ng ) + 0.1 * c );

        const auto face = stencil.reconstruct();
        REQUIRE( face.limited == 0 );
        for ( int c = 0; c < n; ++c )
        {
            CAPTURE( c );
            constexpr int width = TestType::stencilSize();
            Scalar sl[width], sr[width], expected_l, expected_r;
            for ( int s = 0; s < width; ++s )
            {
                sl[s] = primitive[ng + TestType::offsetsL()[s]][c];
                sr[s] = primitive[ng + TestType::offsetsR()[s]][c];
            }
            TestType::reconstructFace( sl, sr, expected_l, expected_r );
            CHECK( face.left[c] ==
                   Catch::Approx( expected_l ).epsilon( 1.e-12 ) );
            CHECK( face.right[c] ==
                   Catch::Approx( expected_r ).epsilon( 1.e-12 ) );
        }
    }

    SECTION( "1000:1 isobaric contact at every stencil position" )
    {
        auto& params = stencil.params;
        params.liquid.gamma = 4.4;
        params.liquid.pressure_offset = 6.0;
        for ( int split = 0; split <= 2 * ng; ++split )
        {
            CAPTURE( split );
            for ( int s = 0; s < 2 * ng; ++s )
            {
                Scalar* p = primitive[s];
                p[P::rho] = s < split ? 1000.0 : 1.0;
                p[P::alpha] = p[P::liquid_mass_fraction] = s < split ? 1 : 0;
                p[P::p] = 2.0;
                for ( std::size_t d = 0; d < Dim; ++d )
                    p[P::u + d] = 0.125 * ( d + 1 );
            }
            const auto face = stencil.reconstruct();
            for ( int side = 0; side < 2; ++side )
            {
                const Scalar* p = side == 0 ? face.left : face.right;
                Scalar conserved[M::ncons()];
                M::primToCons( p, conserved, params );
                CHECK( hydro::isAdmissibleState<M>( conserved, params ) );
                CHECK( p[P::p] == Catch::Approx( 2.0 ).epsilon( 1.e-12 ) );
                for ( std::size_t d = 0; d < Dim; ++d )
                    CHECK(
                        p[P::u + d] ==
                        Catch::Approx( 0.125 * ( d + 1 ) ).epsilon( 1.e-12 ) );
                if ( split == 0 || split == 2 * ng )
                    for ( int c = 0; c < n; ++c )
                        CHECK( p[c] == Catch::Approx( primitive[0][c] )
                                           .epsilon( 1.e-12 ) );
            }
        }
    }
}

//---------------------------------------------------------------------------//
TEST_CASE(
    "WENO5 preserves tensile pressure only for admissible frozen mixtures",
    "[multiphase][reconstruction][positivity]" )
{
    using P = model::TwoPhaseModel::PrimitiveIndex;
    TwoPhaseStencil<hydro::Weno5JS> stencil;
    stencil.params.liquid.gamma = 4.4;
    stencil.params.liquid.pressure_offset = 6.0;
    for ( const Scalar alpha : { 0.0, 0.3, 1.0 } )
        for ( const bool kapila : { false, true } )
        {
            CAPTURE( alpha, kapila );
            stencil.params.compressible_volume_fraction = kapila;
            for ( int s = 0; s < 6; ++s )
            {
                auto& p = stencil.primitive[s];
                p[P::rho] = 1.0;
                p[P::alpha] = p[P::liquid_mass_fraction] = alpha;
                // Positive cell averages of x^2 - 1/4 on either side of x=0.
                p[P::p] = ( s - 2 ) * ( s - 3 ) + 1.0 / 12.0;
            }
            const auto face = stencil.reconstruct();
            if ( kapila || alpha == 0.0 )
            {
                REQUIRE( face.limited == 2 );
                CHECK( face.left[P::p] > hydro::pressure_min );
                CHECK( face.right[P::p] > hydro::pressure_min );
            }
            else
            {
                REQUIRE( face.limited == 0 );
                CHECK( face.left[P::p] == Catch::Approx( -0.25 ) );
                CHECK( face.right[P::p] == Catch::Approx( -0.25 ) );
            }
        }
}

//---------------------------------------------------------------------------//
TEST_CASE( "Two-phase face contraction follows the changing acoustic offset",
           "[multiphase][reconstruction][positivity]" )
{
    using M = model::TwoPhaseModel;
    using P = M::PrimitiveIndex;
    using R = hydro::Upwind3;
    TwoPhaseStencil<R> stencil;
    stencil.params.liquid.gamma = 4.4;
    stencil.params.liquid.pressure_offset = 6.0;
    for ( int s = 0; s < 4; ++s )
    {
        auto& p = stencil.primitive[s];
        p[P::rho] = 1.0 + s;
        p[P::u] = s;
        p[P::alpha] = s == 0 ? 0.8 : 0.2;
        p[P::liquid_mass_fraction] = 0.1 + 0.2 * s;
        p[P::p] = s == 0 ? 2.8 : 0.1;
    }
    // The raw left trace p=-0.35 is admissible at the cell alpha=0.2,
    // but its own alpha=0.1 gives a negative squared sound speed.
    Scalar left[M::nprim()], right[M::nprim()];
    hydro::reconstructPrimitives<R>( stencil.primitive, left, right );
    REQUIRE( M::frozenSoundSpeedSquared( left, stencil.params ) < 0 );
    const auto face = stencil.reconstruct();
    REQUIRE( face.limited == 1 );
    CHECK( face.left[P::p] < 0 );
    CHECK( M::frozenSoundSpeedSquared( face.left, stencil.params ) > 0 );
    const auto& center = stencil.primitive[1];
    const Scalar theta =
        ( face.left[P::u] - center[P::u] ) / ( left[P::u] - center[P::u] );
    REQUIRE( theta > 0 );
    REQUIRE( theta < 1 );
    for ( int c = 0; c < M::nprim(); ++c )
    {
        CAPTURE( c );
        CHECK( face.left[c] ==
               Catch::Approx( center[c] + theta * ( left[c] - center[c] ) )
                   .margin( 1.e-12 ) );
        CHECK( face.right[c] == Catch::Approx( right[c] ).margin( 1.e-12 ) );
    }
}

//---------------------------------------------------------------------------//
TEST_CASE( "A two-phase overshoot contracts only the inadmissible face state",
           "[multiphase][reconstruction][positivity]" )
{
    using M = model::TwoPhaseModel;
    using P = M::PrimitiveIndex;
    using R = hydro::Upwind3;
    TwoPhaseStencil<R> stencil;
    auto& primitive = stencil.primitive;
    for ( int c : { P::rho, P::p, P::alpha, P::liquid_mass_fraction } )
        for ( bool upper : { false, true } )
        {
            if ( upper && ( c == P::rho || c == P::p ) )
                continue;
            CAPTURE( c, upper );
            const Scalar center = upper ? 0.95 : 0.05;
            for ( int s = 0; s < 4; ++s )
            {
                Scalar* p = primitive[s];
                p[P::rho] = p[P::p] = 1.0;
                p[P::alpha] = p[P::liquid_mass_fraction] = 0.5;
                p[P::u] = s;
                p[c] = s == 0 ? 1 - center : center;
            }
            // The left stencil contains the jump. The right one is smooth.
            const auto face = stencil.reconstruct();
            REQUIRE( face.limited == 1 );
            const auto& left = face.left;
            const auto& right = face.right;
            CHECK( left[P::rho] > hydro::density_min );
            CHECK( left[P::p] > hydro::pressure_min );
            CHECK( left[c] >= 0 );
            CHECK( left[c] <= 1 );
            const Scalar theta = ( left[P::u] - 1.0 ) / 0.5;
            CHECK( theta >= 0 );
            CHECK( theta < 1 );
            CHECK( left[c] ==
                   Catch::Approx( center +
                                  theta * ( center - primitive[0][c] ) / 6.0 )
                       .margin( 1.e-12 ) );
            CHECK( right[P::u] == Catch::Approx( 1.5 ) );
            CHECK( right[c] == Catch::Approx( center ) );
        }
}

} // namespace test
} // namespace heliosk

#endif // end HELIOSK_MODEL_TWO_PHASE

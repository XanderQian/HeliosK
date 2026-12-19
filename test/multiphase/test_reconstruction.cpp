//---------------------------------------------------------------------------//
/*! \file test_reconstruction.cpp
    \brief Two-material face states for all hydro reconstruction policies.
*/
#ifdef HELIOSK_MODEL_TWO_PHASE

#include "config.hpp"
#include "hydro/positivity.hpp"
#include "multiphase/level_set.hpp"
#include <catch2/catch_approx.hpp>
#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_test_macros.hpp>
#include <cmath>

namespace heliosk
{
namespace test
{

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

    Scalar primitive[2 * R::requiredNumGhost()][n];
    Kokkos::View<Traces> traces{ "two_phase_traces" };

    KOKKOS_INLINE_FUNCTION void operator()( int ) const
    {
        traces().limited = multiphase::reconstructFace<R>(
            primitive, traces().left, traces().right );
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
    using P = M::PIdx;
    constexpr int ng = TestType::requiredNumGhost();
    constexpr int n = M::nprim();
    TwoPhaseStencil<TestType> stencil;
    auto& primitive = stencil.primitive;
    auto reconstruct = [&]()
    {
        Kokkos::parallel_for( "two_phase_stencil", 1, stencil );
        return Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace{},
                                                    stencil.traces )();
    };

    SECTION( "nonlinear profiles in every primitive component" )
    {
        for ( int s = 0; s < 2 * ng; ++s )
            for ( int c = 0; c < n; ++c )
                primitive[s][c] =
                    0.4 + 0.2 * std::sin( 0.6 * ( s - ng ) + 0.1 * c );

        const auto face = reconstruct();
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
        M::Params params;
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
            const auto face = reconstruct();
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
TEST_CASE( "A two-phase overshoot contracts only the inadmissible face state",
           "[multiphase][reconstruction][positivity]" )
{
    using M = model::TwoPhaseModel;
    using P = M::PIdx;
    using R = hydro::Upwind3;
    constexpr int n = M::nprim();
    for ( int c : { P::rho, P::p, P::alpha, P::liquid_mass_fraction } )
        for ( bool upper : { false, true } )
        {
            if ( upper && ( c == P::rho || c == P::p ) )
                continue;
            CAPTURE( c, upper );
            Scalar primitive[4][n]{}, left[n], right[n];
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
            REQUIRE( multiphase::reconstructFace<R>( primitive, left, right ) ==
                     1 );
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

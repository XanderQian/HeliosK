#include <catch2/catch_test_macros.hpp>
#include <catch2/catch_approx.hpp>

#include "hydro/reconstruction/linear.hpp"
#include "hydro/reconstruction/upwind.hpp"
#include "hydro/reconstruction/weno.hpp"

using heliosk::Scalar;
using namespace heliosk::hydro;

namespace
{
// Gather a stencil by evaluating f at integer offsets.
template <std::size_t S, class F>
void gather( const std::array<int, S>& offsets, F&& f, Scalar* s )
{
    for ( std::size_t n = 0; n < S; ++n )
        s[n] = f( offsets[n] );
}

template <class R, class F>
std::pair<Scalar, Scalar> reconstruct( F&& f )
{
    constexpr int S = R::stencilSize();
    Scalar sL[S], sR[S], qL, qR;
    gather( R::offsetsL(), f, sL );
    gather( R::offsetsR(), f, sR );
    R::reconstructFace( sL, sR, qL, qR );
    return { qL, qR };
}
} // namespace

TEST_CASE( "constant preservation", "[hydro][reconstruction]" )
{
    auto one = []( int ) { return 1.0; };
    for ( auto [qL, qR] : { reconstruct<Linear>( one ),
                            reconstruct<Upwind3>( one ),
                            reconstruct<Upwind5>( one ),
                            reconstruct<Weno5>( one ) } )
    {
        REQUIRE( qL == Catch::Approx( 1.0 ) );
        REQUIRE( qR == Catch::Approx( 1.0 ) );
    }
}

TEST_CASE( "linear exactness", "[hydro][reconstruction]" )
{
    // f(x) = 2x + 1; cell averages equal point values for linear data.
    // Exact point value at the face position x = -0.5 is 0.
    auto lin = []( int x ) { return 2.0 * x + 1.0; };

    auto [lL, lR] = reconstruct<Linear>( lin );
    REQUIRE( lL == Catch::Approx( 0.0 ).margin( 1e-12 ) );
    REQUIRE( lR == Catch::Approx( 0.0 ).margin( 1e-12 ) );

    auto [u3L, u3R] = reconstruct<Upwind3>( lin );
    REQUIRE( u3L == Catch::Approx( 0.0 ).margin( 1e-12 ) );
    REQUIRE( u3R == Catch::Approx( 0.0 ).margin( 1e-12 ) );

    auto [u5L, u5R] = reconstruct<Upwind5>( lin );
    REQUIRE( u5L == Catch::Approx( 0.0 ).margin( 1e-12 ) );
    REQUIRE( u5R == Catch::Approx( 0.0 ).margin( 1e-12 ) );

    // WENO weights on smooth data recover the linear values approximately.
    auto [wL, wR] = reconstruct<Weno5>( lin );
    REQUIRE( wL == Catch::Approx( 0.0 ).margin( 1e-12 ) );
    REQUIRE( wR == Catch::Approx( 0.0 ).margin( 1e-12 ) );
}

TEST_CASE( "quadratic exactness of fifth-order schemes", "[hydro][reconstruction]" )
{
    // Finite-volume coefficients consume cell averages, not point values:
    // for f(x) = x^2 the average over [x-1/2, x+1/2] is x^2 + 1/12.
    // Exact point value at the face x = -0.5 is 0.25.
    auto quad = []( int x ) { return Scalar( x * x ) + 1.0 / 12.0; };

    auto [u5L, u5R] = reconstruct<Upwind5>( quad );
    REQUIRE( u5L == Catch::Approx( 0.25 ) );
    REQUIRE( u5R == Catch::Approx( 0.25 ) );
}

TEST_CASE( "WENO stays bounded across a discontinuity", "[hydro][reconstruction]" )
{
    // Step function: 0 for x < 0, 1 for x >= 0. Face states must not
    // overshoot the stencil data range [0, 1].
    auto step = []( int x ) { return x < 0 ? 0.0 : 1.0; };
    auto [qL, qR] = reconstruct<Weno5>( step );
    REQUIRE( qL >= Catch::Approx( 0.0 ).margin( 1e-12 ) );
    REQUIRE( qL <= Catch::Approx( 1.0 ).margin( 1e-12 ) );
    REQUIRE( qR >= Catch::Approx( 0.0 ).margin( 1e-12 ) );
    REQUIRE( qR <= Catch::Approx( 1.0 ).margin( 1e-12 ) );
}

TEST_CASE( "ghost requirements", "[hydro][reconstruction]" )
{
    REQUIRE( Linear::requiredNumGhost() == 2 );
    REQUIRE( Upwind3::requiredNumGhost() == 2 );
    REQUIRE( Upwind5::requiredNumGhost() == 3 );
    REQUIRE( Weno5::requiredNumGhost() == 3 );
}

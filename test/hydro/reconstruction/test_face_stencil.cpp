#include <array>
#include <utility>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "hydro/reconstruction/linear.hpp"
#include "hydro/reconstruction/teno5.hpp"
#include "hydro/reconstruction/teno6.hpp"
#include "hydro/reconstruction/upwind.hpp"
#include "hydro/reconstruction/weno1.hpp"
#include "hydro/reconstruction/weno3.hpp"
#include "hydro/reconstruction/weno5.hpp"
#include "hydro/reconstruction/weno6cu.hpp"
#include "hydro/reconstruction/weno7.hpp"
#include "hydro/reconstruction/weno9.hpp"

using heliosk::Scalar;
using namespace heliosk::hydro;

namespace face_reconstruction
{
// The right stencil is reflected around -1/2 except for centered Linear.
static_assert( Linear::offsetsR() == std::array{ -1, 0, 1 } );
static_assert( Weno1::offsetsL() == std::array{ -1 } );
static_assert( Weno3JS::offsetsR() == std::array{ 1, 0, -1 } );
static_assert( Weno5JS::offsetsL() == std::array{ -3, -2, -1, 0, 1 } );
static_assert( Teno6A::offsetsR() == std::array{ 2, 1, 0, -1, -2, -3 } );
static_assert( Weno7Z::offsetsL() == std::array{ -4, -3, -2, -1, 0, 1, 2 } );
static_assert( Weno9JS::offsetsR() ==
               std::array{ 4, 3, 2, 1, 0, -1, -2, -3, -4 } );

template <FaceReconstruction R, class Profile>
std::pair<Scalar, Scalar> reconstruct( Profile f )
{
    constexpr int size = R::stencilSize();
    Scalar left[size], right[size], q_left, q_right;
    for ( int i = 0; i < size; ++i )
    {
        left[i] = f( R::offsetsL()[i] );
        right[i] = f( R::offsetsR()[i] );
    }
    R::reconstructFace( left, right, q_left, q_right );
    return { q_left, q_right };
}

TEST_CASE( "constant preservation", "[hydro][reconstruction]" )
{
    auto one = []( int ) { return 1.0; };
    for ( auto [qL, qR] :
          { reconstruct<Linear>( one ),    reconstruct<Upwind3>( one ),
            reconstruct<Upwind5>( one ),   reconstruct<Weno1>( one ),
            reconstruct<Weno3Z>( one ),    reconstruct<Weno3JS>( one ),
            reconstruct<Weno3N>( one ),    reconstruct<Weno3FP>( one ),
            reconstruct<Weno5JS>( one ),   reconstruct<Weno5Z>( one ),
            reconstruct<Weno6CU>( one ),   reconstruct<Weno6CUM1>( one ),
            reconstruct<Weno6CUM2>( one ), reconstruct<Weno7JS>( one ),
            reconstruct<Weno7Z>( one ),    reconstruct<Weno9JS>( one ),
            reconstruct<Teno5>( one ),     reconstruct<Teno5A>( one ),
            reconstruct<Teno6>( one ),     reconstruct<Teno6A>( one ) } )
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

    // WENO/TENO weights on smooth linear data are irrelevant because every
    // substencil polynomial is individually exact, so all nonlinear schemes
    // of order at least two reproduce the face value.
    for ( auto [qL, qR] :
          { reconstruct<Weno3Z>( lin ), reconstruct<Weno3JS>( lin ),
            reconstruct<Weno3N>( lin ), reconstruct<Weno3FP>( lin ),
            reconstruct<Weno5JS>( lin ), reconstruct<Weno5Z>( lin ),
            reconstruct<Weno6CU>( lin ), reconstruct<Weno6CUM1>( lin ),
            reconstruct<Weno6CUM2>( lin ), reconstruct<Weno7JS>( lin ),
            reconstruct<Weno7Z>( lin ), reconstruct<Weno9JS>( lin ),
            reconstruct<Teno5>( lin ), reconstruct<Teno5A>( lin ),
            reconstruct<Teno6>( lin ), reconstruct<Teno6A>( lin ) } )
    {
        REQUIRE( qL == Catch::Approx( 0.0 ).margin( 1e-12 ) );
        REQUIRE( qR == Catch::Approx( 0.0 ).margin( 1e-12 ) );
    }
}

TEST_CASE( "quadratic exactness of higher-order reconstructions",
           "[hydro][reconstruction]" )
{
    // Finite-volume coefficients consume cell averages, not point values:
    // for f(x) = x^2 the average over [x-1/2, x+1/2] is x^2 + 1/12.
    // Exact point value at the face x = -0.5 is 0.25.
    auto quad = []( int x ) { return Scalar( x * x ) + 1.0 / 12.0; };

    for ( auto [left, right] :
          { reconstruct<Upwind5>( quad ), reconstruct<Weno5JS>( quad ),
            reconstruct<Weno5Z>( quad ), reconstruct<Weno6CU>( quad ),
            reconstruct<Weno6CUM1>( quad ), reconstruct<Weno6CUM2>( quad ),
            reconstruct<Weno7JS>( quad ), reconstruct<Weno7Z>( quad ),
            reconstruct<Weno9JS>( quad ), reconstruct<Teno5>( quad ),
            reconstruct<Teno5A>( quad ), reconstruct<Teno6>( quad ),
            reconstruct<Teno6A>( quad ) } )
    {
        REQUIRE( left == Catch::Approx( 0.25 ).margin( 1e-12 ) );
        REQUIRE( right == Catch::Approx( 0.25 ).margin( 1e-12 ) );
    }
}

TEST_CASE( "WENO stays bounded across a discontinuity",
           "[hydro][reconstruction]" )
{
    // Step function: 0 for x < 0, 1 for x >= 0. Face states must not
    // overshoot the stencil data range [0, 1].
    auto step = []( int x ) { return x < 0 ? 0.0 : 1.0; };
    for ( auto [qL, qR] :
          { reconstruct<Weno1>( step ), reconstruct<Weno3Z>( step ),
            reconstruct<Weno3JS>( step ), reconstruct<Weno3N>( step ),
            reconstruct<Weno3FP>( step ), reconstruct<Weno5JS>( step ),
            reconstruct<Weno5Z>( step ), reconstruct<Weno6CU>( step ),
            reconstruct<Weno6CUM1>( step ), reconstruct<Weno6CUM2>( step ),
            reconstruct<Weno7JS>( step ), reconstruct<Weno7Z>( step ),
            reconstruct<Weno9JS>( step ), reconstruct<Teno5>( step ),
            reconstruct<Teno5A>( step ), reconstruct<Teno6>( step ),
            reconstruct<Teno6A>( step ) } )
    {
        REQUIRE( qL >= Catch::Approx( 0.0 ).margin( 1e-12 ) );
        REQUIRE( qL <= Catch::Approx( 1.0 ).margin( 1e-12 ) );
        REQUIRE( qR >= Catch::Approx( 0.0 ).margin( 1e-12 ) );
        REQUIRE( qR <= Catch::Approx( 1.0 ).margin( 1e-12 ) );
    }
}

TEST_CASE( "ghost requirements", "[hydro][reconstruction]" )
{
    REQUIRE( Linear::requiredNumGhost() == 2 );
    REQUIRE( Upwind3::requiredNumGhost() == 2 );
    REQUIRE( Upwind5::requiredNumGhost() == 3 );
    REQUIRE( Weno1::requiredNumGhost() == 1 );
    REQUIRE( Weno3Z::requiredNumGhost() == 2 );
    REQUIRE( Weno3JS::requiredNumGhost() == 2 );
    REQUIRE( Weno3N::requiredNumGhost() == 2 );
    REQUIRE( Weno3FP::requiredNumGhost() == 2 );
    REQUIRE( Weno5JS::requiredNumGhost() == 3 );
    REQUIRE( Weno5Z::requiredNumGhost() == 3 );
    REQUIRE( Weno6CU::requiredNumGhost() == 3 );
    REQUIRE( Weno6CUM1::requiredNumGhost() == 3 );
    REQUIRE( Weno6CUM2::requiredNumGhost() == 3 );
    REQUIRE( Weno7JS::requiredNumGhost() == 4 );
    REQUIRE( Weno7Z::requiredNumGhost() == 4 );
    REQUIRE( Weno9JS::requiredNumGhost() == 5 );
    REQUIRE( Teno5::requiredNumGhost() == 3 );
    REQUIRE( Teno5A::requiredNumGhost() == 3 );
    REQUIRE( Teno6::requiredNumGhost() == 3 );
    REQUIRE( Teno6A::requiredNumGhost() == 3 );
}

} // namespace face_reconstruction

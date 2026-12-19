//---------------------------------------------------------------------------//
/*!
  \file test_slope_limiter.cpp
  \brief Signed slopes of monotone, constant and turning stencils.
*/
#include <catch2/catch_test_macros.hpp>

#include "math/slope_limiter.hpp"

namespace heliosk
{
namespace math
{
//---------------------------------------------------------------------------//
TEST_CASE( "Minmod retains a common slope and flattens extrema",
           "[math][minmod]" )
{
    CHECK( minmod( 1.5, 3 ) == 1.5 );
    CHECK( minmod( -3, -1.5 ) == -1.5 );
    CHECK( minmod( 2, -2 ) == 0 );
    CHECK( minmod( 0, 2 ) == 0 );
    CHECK( minmod( 3, 3 ) == 3 );
    CHECK( minmod( 0.5, 1, 2 ) == 0.5 );
    CHECK( minmod( -3, -1, -2 ) == -1 );
    CHECK( minmod( -3, -2, -1 ) == -1 );
    CHECK( minmod( -3, 2, -1 ) == 0 );
    CHECK( minmod( 3, 2, -1 ) == 0 );
    CHECK( minmod( 3, 0, 1 ) == 0 );
}

} // namespace math
} // namespace heliosk

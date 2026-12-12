/*! \file test_metal_optics.cpp
    \brief Reference liquid-metal reflectance and angular limits.
*/
#include "laser/metal_optics.hpp"
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <cmath>

using namespace heliosk;

TEST_CASE( "Liquid-tin Fresnel optics recovers reference normal absorptance",
           "[laser][multiphase][metal_optics]" )
{
    const Scalar n = 3.92, k = 8.65;
    const Scalar normal = ( ( n - 1.0 ) * ( n - 1.0 ) + k * k ) /
                          ( ( n + 1.0 ) * ( n + 1.0 ) + k * k );
    CHECK( laser::metalReflectance( 1.0, n, k ) == Catch::Approx( normal ) );
    CHECK( 1.0 - normal == Catch::Approx( 0.1583376165947517 ) );
    CHECK( laser::metalReflectance( 0.0, n, k ) == 1.0 );
    for ( int i = 0; i <= 100; ++i )
    {
        const Scalar reflectance = laser::metalReflectance( i / 100.0, n, k );
        CHECK( std::isfinite( reflectance ) );
        CHECK( reflectance >= 0.0 );
        CHECK( reflectance <= 1.0 );
    }
}

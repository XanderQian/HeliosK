//---------------------------------------------------------------------------//
/*!
  \file test_vector.cpp
  \brief Cartesian displacements, projections and oriented normals.
*/
#include <array>

#include <catch2/catch_test_macros.hpp>

#include "math/precision.hpp"
#include "math/vector.hpp"

namespace heliosk
{
namespace math
{
//---------------------------------------------------------------------------//
TEST_CASE( "Planar distance and signed projections", "[math][vector]" )
{
    constexpr std::array<Scalar, 2> a{ 1, 2 }, b{ 4, 6 };
    constexpr auto delta = difference( b, a );
    static_assert( delta[0] == 3 && delta[1] == 4 );
    static_assert( dot( delta, a ) == 11 );
    CHECK( norm( delta ) == 5 );
    CHECK( norm( difference( b, b ) ) == 0 );
}

//---------------------------------------------------------------------------//
TEST_CASE( "Oriented area is normal to both edges on device", "[math][vector]" )
{
    Kokkos::View<Scalar[6]> products( "triangle_products" );
    Kokkos::parallel_for(
        "oriented_area", 1, KOKKOS_LAMBDA( int ) {
            const Kokkos::Array<Scalar, 3> origin{ 3, 2, 1 };
            const Kokkos::Array<Scalar, 3> vertex{ 6, 6, 1 };
            const Kokkos::Array<Scalar, 3> height{ 0, 0, 2 };
            const auto edge = difference( vertex, origin );
            const auto area = cross( edge, height );
            products( 0 ) = area[0];
            products( 1 ) = area[1];
            products( 2 ) = area[2];
            products( 3 ) = norm( area );
            products( 4 ) = dot( area, edge );
            products( 5 ) = dot( area, height );
        } );
    const auto values =
        Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace{}, products );
    CHECK( values( 0 ) == 8 );
    CHECK( values( 1 ) == -6 );
    CHECK( values( 2 ) == 0 );
    CHECK( values( 3 ) == 10 );
    CHECK( values( 4 ) == 0 );
    CHECK( values( 5 ) == 0 );
}

} // namespace math
} // namespace heliosk

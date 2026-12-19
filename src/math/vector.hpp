//---------------------------------------------------------------------------//
/*!
  \file vector.hpp
  \brief Cartesian vector algebra for fixed-size host and device arrays.
*/
#ifndef HELIOSK_MATH_VECTOR_HPP
#define HELIOSK_MATH_VECTOR_HPP

#include <cstddef>
#include <tuple>

#include <Kokkos_Core.hpp>

namespace heliosk
{
namespace math
{
//---------------------------------------------------------------------------//
//! Displacement from the second point to the first.
template <class Vector>
KOKKOS_INLINE_FUNCTION constexpr Vector difference( const Vector& a,
                                                    const Vector& b )
{
    Vector delta{};
    for ( std::size_t d = 0; d < std::tuple_size_v<Vector>; ++d )
        delta[d] = a[d] - b[d];
    return delta;
}

//! Euclidean inner product in Cartesian coordinates.
template <class Vector>
KOKKOS_INLINE_FUNCTION constexpr auto dot( const Vector& a, const Vector& b )
{
    typename Vector::value_type sum{};
    for ( std::size_t d = 0; d < std::tuple_size_v<Vector>; ++d )
        sum += a[d] * b[d];
    return sum;
}

//! Euclidean length. Each physical model chooses its own degeneracy threshold.
template <class Vector>
KOKKOS_INLINE_FUNCTION auto norm( const Vector& a )
{
    return Kokkos::sqrt( dot( a, a ) );
}

//! Right-handed vector product in three dimensions.
template <class Vector>
    requires( std::tuple_size_v<Vector> == 3 )
KOKKOS_INLINE_FUNCTION constexpr Vector cross( const Vector& a,
                                               const Vector& b )
{
    return { a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2],
             a[0] * b[1] - a[1] * b[0] };
}

} // namespace math
} // namespace heliosk

#endif // end HELIOSK_MATH_VECTOR_HPP

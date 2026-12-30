//---------------------------------------------------------------------------//
/*!
  \file compensated_sum.hpp
  \brief Rounded sum and its signed floating-point remainder.
*/
#ifndef HELIOSK_MATH_COMPENSATED_SUM_HPP
#define HELIOSK_MATH_COMPENSATED_SUM_HPP

#include <Kokkos_Core.hpp>

#include "math/precision.hpp"

namespace heliosk
{
namespace math
{
//! TwoSum. The second component retains the part of a+b lost on rounding.
//! Neither argument needs to dominate the other.
KOKKOS_INLINE_FUNCTION Kokkos::pair<Scalar, Scalar> twoSum( Scalar a, Scalar b )
{
    const Scalar sum = a + b;
    const Scalar high_b = sum - a;
    const Scalar high_a = sum - high_b;
    return { sum, ( a - high_a ) + ( b - high_b ) };
}

} // namespace math
} // namespace heliosk

#endif // end HELIOSK_MATH_COMPENSATED_SUM_HPP

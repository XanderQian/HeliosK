//---------------------------------------------------------------------------//
/*!
  \file slope_limiter.hpp
  \brief Minmod limiting of one-sided and centred differences.
*/
#ifndef HELIOSK_MATH_SLOPE_LIMITER_HPP
#define HELIOSK_MATH_SLOPE_LIMITER_HPP

#include <Kokkos_Core.hpp>

#include "math/precision.hpp"

namespace heliosk
{
namespace math
{
//---------------------------------------------------------------------------//
//! Keep the smaller signed difference on a monotone stencil.
KOKKOS_INLINE_FUNCTION Scalar minmod( Scalar a, Scalar b )
{
    if ( a * b <= 0 )
        return 0;
    return ( a > 0 ? 1 : -1 ) *
           Kokkos::fmin( Kokkos::abs( a ), Kokkos::abs( b ) );
}

//! Limit a centred difference against both one-sided differences.
KOKKOS_INLINE_FUNCTION Scalar minmod( Scalar center, Scalar left, Scalar right )
{
    if ( center * left <= 0 || center * right <= 0 )
        return 0;
    return Kokkos::copysign(
        Kokkos::fmin(
            Kokkos::abs( center ),
            Kokkos::fmin( Kokkos::abs( left ), Kokkos::abs( right ) ) ),
        center );
}

} // namespace math
} // namespace heliosk

#endif // end HELIOSK_MATH_SLOPE_LIMITER_HPP

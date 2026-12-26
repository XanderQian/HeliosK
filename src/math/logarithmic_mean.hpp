//---------------------------------------------------------------------------//
/*! \file logarithmic_mean.hpp
    \brief Logarithmic mean of positive scalars.
*/
#ifndef HELIOSK_MATH_LOGARITHMIC_MEAN_HPP
#define HELIOSK_MATH_LOGARITHMIC_MEAN_HPP

#include <Kokkos_Core.hpp>

#include "math/precision.hpp"

namespace heliosk
{
namespace math
{
//! Positive logarithmic mean. Expand atanh(z)/z near equal states.
KOKKOS_INLINE_FUNCTION Scalar logarithmicMean( Scalar a, Scalar b )
{
    const Scalar z = ( b - a ) / ( a + b );
    const Scalar z2 = z * z;
    if ( z2 < 1.e-4 )
        return 0.5 * ( a + b ) /
               ( 1 + z2 * ( 1.0 / 3 + z2 * ( 1.0 / 5 + z2 / 7 ) ) );
    return ( b - a ) / ( Kokkos::log( b ) - Kokkos::log( a ) );
}

} // namespace math
} // namespace heliosk

#endif // end HELIOSK_MATH_LOGARITHMIC_MEAN_HPP

//---------------------------------------------------------------------------//
/*!
  \file precision.hpp
  \brief Project-wide scalar precision and spatial dimension configuration.

  All physics and discretizations use the same precision and dimension.
*/
#ifndef HELIOSK_MATH_PRECISION_HPP
#define HELIOSK_MATH_PRECISION_HPP

#include <cstddef>

#ifndef HELIOSK_DIM
#define HELIOSK_DIM 3
#endif

static_assert( HELIOSK_DIM == 2 || HELIOSK_DIM == 3,
               "HELIOSK_DIM must be 2 or 3" );

namespace heliosk
{

//! Floating-point type of all field data and physics computation.
using Scalar = double;

//! A two-dimensional build omits the third flux and halo directions.
inline constexpr std::size_t Dim = HELIOSK_DIM;

} // namespace heliosk

#endif // end HELIOSK_MATH_PRECISION_HPP

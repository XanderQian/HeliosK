#ifndef HELIOSK_TYPES_HPP
#define HELIOSK_TYPES_HPP

//---------------------------------------------------------------------------//
/*!
  \file types.hpp
  \brief Project-wide scalar precision and spatial dimension configuration.

  Scalar and Dim are fixed at compile time here so high-level driver classes
  (Solver) stay non-templated with clean header/source separation. As a pure
  leaf header with no project includes, any module may include it without
  creating include cycles; changing either option requires recompiling.
*/
#include <cstddef>

namespace heliosk
{

//! Floating-point type of all field data and physics computation.
using Scalar = double;

//! Spatial dimension of the solver: 2 or 3.
inline constexpr std::size_t Dim = 3;

} // namespace heliosk

#endif // end HELIOSK_TYPES_HPP

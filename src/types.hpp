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

#ifndef HELIOSK_DIM
#define HELIOSK_DIM 3
#endif

static_assert( HELIOSK_DIM == 2 || HELIOSK_DIM == 3,
               "HELIOSK_DIM must be 2 or 3" );

namespace heliosk
{

//! Floating-point type of all field data and physics computation.
using Scalar = double;

//! Spatial dimension of the solver: 2 or 3, injected as the HELIOSK_DIM
//! compile definition (AMREX_SPACEDIM style) - a 2d binary has no z
//! direction anywhere: no z flux pass, no z halo, no z ghost memory.
inline constexpr std::size_t Dim = HELIOSK_DIM;

// Extended device-only lambda for callbacks that execute exclusively on
// device (e.g. ArborX query callbacks). nvcc forbids generic
// __host__ __device__ extended lambdas, so KOKKOS_LAMBDA cannot be used
// with auto parameters; the host annotation is unnecessary here anyway.
#if defined( KOKKOS_ENABLE_CUDA ) || defined( KOKKOS_ENABLE_HIP )
#define HELIOSK_DEVICE_LAMBDA [=] __device__
#else
#define HELIOSK_DEVICE_LAMBDA [=]
#endif

} // namespace heliosk

#endif // end HELIOSK_TYPES_HPP

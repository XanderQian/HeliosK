//---------------------------------------------------------------------------//
/*!
  \file weno1.hpp
  \brief First-order upwind (piecewise-constant) reconstruction.

  q_left = u_{i-1}, q_right = u_i: the face states are the adjacent cell
  averages, degenerating the Riemann input to the Godunov first-order scheme.
*/
#ifndef HELIOSK_HYDRO_RECONSTRUCTION_WENO1_HPP
#define HELIOSK_HYDRO_RECONSTRUCTION_WENO1_HPP

#include "hydro/reconstruction/face_stencil.hpp"

namespace heliosk
{
namespace hydro
{

struct Weno1 final : FaceStencil<1>
{
    KOKKOS_INLINE_FUNCTION static void
    reconstructFace( const Scalar* s_left, const Scalar* s_right,
                     Scalar& q_left, Scalar& q_right ) noexcept
    {
        q_left = s_left[0];
        q_right = s_right[0];
    }
};

} // namespace hydro
} // namespace heliosk

#endif // end HELIOSK_HYDRO_RECONSTRUCTION_WENO1_HPP

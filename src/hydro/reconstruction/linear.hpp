//---------------------------------------------------------------------------//
/*!
  \file linear.hpp
  \brief Unlimited and slope-limited linear face reconstruction.
*/
#ifndef HELIOSK_HYDRO_RECONSTRUCTION_LINEAR_HPP
#define HELIOSK_HYDRO_RECONSTRUCTION_LINEAR_HPP

#include "hydro/reconstruction/face_stencil.hpp"
#include "math/slope_limiter.hpp"

namespace heliosk
{
namespace hydro
{

struct Linear final : FaceStencil<3>
{
    //! The right stencil is traversed in increasing cell order.
    static consteval std::array<int, 3> offsetsR() noexcept
    {
        return { -1, 0, 1 };
    }

    KOKKOS_INLINE_FUNCTION static void
    reconstructFace( const Scalar* s_left, const Scalar* s_right,
                     Scalar& q_left, Scalar& q_right ) noexcept
    {
        q_left = 0.5 * ( s_left[1] + s_left[2] );
        q_right = 0.5 * ( s_right[0] + s_right[1] );
    }
};

//! Monotonized central MUSCL slopes. Both stencils point towards the face.
struct MusclMC final : FaceStencil<3>
{
    KOKKOS_INLINE_FUNCTION static Scalar trace( const Scalar* s ) noexcept
    {
        const Scalar dl = s[1] - s[0], dr = s[2] - s[1];
        return s[1] + 0.5 * math::minmod( 0.5 * ( dl + dr ), 2 * dl, 2 * dr );
    }

    KOKKOS_INLINE_FUNCTION static void
    reconstructFace( const Scalar* s_left, const Scalar* s_right,
                     Scalar& q_left, Scalar& q_right ) noexcept
    {
        q_left = trace( s_left );
        q_right = trace( s_right );
    }
};

} // namespace hydro
} // namespace heliosk

#endif // end HELIOSK_HYDRO_RECONSTRUCTION_LINEAR_HPP

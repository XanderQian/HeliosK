#ifndef HELIOSK_HYDRO_RECONSTRUCTION_LINEAR_HPP
#define HELIOSK_HYDRO_RECONSTRUCTION_LINEAR_HPP

#include "reconstruction.hpp"

namespace heliosk
{
namespace hydro
{

//---------------------------------------------------------------------------//
/*!
  \file linear.hpp
  \brief Second-order linear reconstruction, unlimited.

  Left state centered on cell (i-1), right state centered on cell (i):
  qL = ( -u_{i-2} + 5 u_{i-1} + 2 u_i ) / 6 is NOT used here; the scheme is
  plain central linear interpolation to the face.
*/
struct Linear final : Interpolator<Linear>
{
    static constexpr int S = 3;

    KOKKOS_INLINE_FUNCTION static constexpr int stencilSize_impl() noexcept
    {
        return S;
    }

    KOKKOS_INLINE_FUNCTION static constexpr std::array<int, S>
    offsetsL_impl() noexcept
    {
        // Left state from cell (i-1): {i-2, i-1, i}.
        return { -2, -1, 0 };
    }

    KOKKOS_INLINE_FUNCTION static constexpr std::array<int, S>
    offsetsR_impl() noexcept
    {
        // Right state from cell (i): {i-1, i, i+1}.
        return { -1, 0, +1 };
    }

    KOKKOS_INLINE_FUNCTION static constexpr int requiredNumGhost_impl() noexcept
    {
        return 2;
    }

    KOKKOS_INLINE_FUNCTION static void
    impl_face( const Scalar* sL, const Scalar* sR, Scalar& qL,
               Scalar& qR ) noexcept
    {
        // Central linear interpolation within the centered three-point
        // stencil: the face value is the average of the two middle-edge
        // cells, corrected by the centered slope.
        qL = 0.5 * ( sL[1] + sL[2] );
        qR = 0.5 * ( sR[0] + sR[1] );
    }
};

} // namespace hydro
} // namespace heliosk

#endif // end HELIOSK_HYDRO_RECONSTRUCTION_LINEAR_HPP

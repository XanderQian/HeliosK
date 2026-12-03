#ifndef HELIOSK_HYDRO_RECONSTRUCTION_WENO1_HPP
#define HELIOSK_HYDRO_RECONSTRUCTION_WENO1_HPP

#include "reconstruction.hpp"

namespace heliosk
{
namespace hydro
{

//---------------------------------------------------------------------------//
/*!
  \file weno1.hpp
  \brief First-order upwind (piecewise-constant) reconstruction.

  qL = u_{i-1}, qR = u_i: the face states are the adjacent cell averages,
  degenerating the Riemann input to the Godunov first-order scheme.
*/
struct Weno1 final : Interpolator<Weno1>
{
    static constexpr int S = 1;

    KOKKOS_INLINE_FUNCTION static constexpr int stencilSize_impl() noexcept
    {
        return S;
    }

    KOKKOS_INLINE_FUNCTION static constexpr std::array<int, S>
    offsetsL_impl() noexcept
    {
        return { -1 };
    }

    KOKKOS_INLINE_FUNCTION static constexpr std::array<int, S>
    offsetsR_impl() noexcept
    {
        return { 0 };
    }

    KOKKOS_INLINE_FUNCTION static constexpr int requiredNumGhost_impl() noexcept
    {
        return 1;
    }

    KOKKOS_INLINE_FUNCTION static void impl_face( const Scalar* sL,
                                                  const Scalar* sR, Scalar& qL,
                                                  Scalar& qR ) noexcept
    {
        qL = sL[0];
        qR = sR[0];
    }
};

} // namespace hydro
} // namespace heliosk

#endif // end HELIOSK_HYDRO_RECONSTRUCTION_WENO1_HPP

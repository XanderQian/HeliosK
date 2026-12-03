#ifndef HELIOSK_HYDRO_RECONSTRUCTION_UPWIND_HPP
#define HELIOSK_HYDRO_RECONSTRUCTION_UPWIND_HPP

#include "reconstruction.hpp"

namespace heliosk
{
namespace hydro
{

//---------------------------------------------------------------------------//
/*!
  \file upwind.hpp
  \brief Linear upwind reconstruction of order 3 or 5.

  Order 3: qL = (1/3) P0 + (2/3) P1 with
      P0 = (3 u_{i-1} - u_{i-2})/2, P1 = (u_{i-1} + u_i)/2.
  Order 5: qL = (1/10) P0 + (6/10) P1 + (3/10) P2 with the standard
  three-substencil linear polynomials. Right state uses the mirrored
  stencil, so identical coefficient formulas apply to both sides.
  Coefficients are exact fractions - do not modify.
*/
template <int Order>
struct UpwindLinear final : Interpolator<UpwindLinear<Order>>
{
    static constexpr int S = Order;

    KOKKOS_INLINE_FUNCTION static constexpr int stencilSize_impl() noexcept
    {
        return S;
    }

    KOKKOS_INLINE_FUNCTION static constexpr auto offsetsL_impl() noexcept
    {
        if constexpr ( Order == 3 )
            return std::array<int, S>{ -2, -1, 0 };
        else
            return std::array<int, S>{ -3, -2, -1, 0, +1 };
    }

    KOKKOS_INLINE_FUNCTION static constexpr auto offsetsR_impl() noexcept
    {
        if constexpr ( Order == 3 )
            return std::array<int, S>{ +1, 0, -1 };
        else
            return std::array<int, S>{ +2, +1, 0, -1, -2 };
    }

    KOKKOS_INLINE_FUNCTION static constexpr int requiredNumGhost_impl() noexcept
    {
        return ( Order + 1 ) / 2;
    }

    KOKKOS_INLINE_FUNCTION static void
    impl_face( const Scalar* sL, const Scalar* sR, Scalar& qL,
               Scalar& qR ) noexcept
    {
        if constexpr ( Order == 3 )
        {
            const Scalar p0L = -0.5 * sL[0] + 1.5 * sL[1];
            const Scalar p1L = 0.5 * sL[1] + 0.5 * sL[2];
            qL = ( 1.0 / 3.0 ) * p0L + ( 2.0 / 3.0 ) * p1L;
            const Scalar p0R = -0.5 * sR[0] + 1.5 * sR[1];
            const Scalar p1R = 0.5 * sR[1] + 0.5 * sR[2];
            qR = ( 1.0 / 3.0 ) * p0R + ( 2.0 / 3.0 ) * p1R;
        }
        else
        {
            const Scalar p0L = ( 1.0 / 3.0 ) * sL[0] - ( 7.0 / 6.0 ) * sL[1] +
                               ( 11.0 / 6.0 ) * sL[2];
            const Scalar p1L = -( 1.0 / 6.0 ) * sL[1] + ( 5.0 / 6.0 ) * sL[2] +
                               ( 1.0 / 3.0 ) * sL[3];
            const Scalar p2L = ( 1.0 / 3.0 ) * sL[2] + ( 5.0 / 6.0 ) * sL[3] -
                               ( 1.0 / 6.0 ) * sL[4];
            qL = 0.1 * p0L + 0.6 * p1L + 0.3 * p2L;
            const Scalar p0R = ( 1.0 / 3.0 ) * sR[0] - ( 7.0 / 6.0 ) * sR[1] +
                               ( 11.0 / 6.0 ) * sR[2];
            const Scalar p1R = -( 1.0 / 6.0 ) * sR[1] + ( 5.0 / 6.0 ) * sR[2] +
                               ( 1.0 / 3.0 ) * sR[3];
            const Scalar p2R = ( 1.0 / 3.0 ) * sR[2] + ( 5.0 / 6.0 ) * sR[3] -
                               ( 1.0 / 6.0 ) * sR[4];
            qR = 0.1 * p0R + 0.6 * p1R + 0.3 * p2R;
        }
    }
};

using Upwind3 = UpwindLinear<3>;
using Upwind5 = UpwindLinear<5>;

} // namespace hydro
} // namespace heliosk

#endif // end HELIOSK_HYDRO_RECONSTRUCTION_UPWIND_HPP

//---------------------------------------------------------------------------//
/*!
  \file upwind.hpp
  \brief Linear upwind reconstruction of order 3 or 5.

  Order 3: q_left = (1/3) P0 + (2/3) P1 with
      P0 = (3 u_{i-1} - u_{i-2})/2, P1 = (u_{i-1} + u_i)/2.
  Order 5: q_left = (1/10) P0 + (6/10) P1 + (3/10) P2 with the standard
  three-substencil linear polynomials. Right state uses the mirrored
  stencil, so identical coefficient formulas apply to both sides.
  Coefficients are exact fractions - do not modify.
*/
#ifndef HELIOSK_HYDRO_RECONSTRUCTION_UPWIND_HPP
#define HELIOSK_HYDRO_RECONSTRUCTION_UPWIND_HPP

#include "hydro/reconstruction/face_stencil.hpp"

namespace heliosk
{
namespace hydro
{

template <int Order>
    requires( Order == 3 || Order == 5 )
struct UpwindLinear final : FaceStencil<Order>
{
    KOKKOS_INLINE_FUNCTION static void
    reconstructFace( const Scalar* s_left, const Scalar* s_right,
                     Scalar& q_left, Scalar& q_right ) noexcept
    {
        q_left = reconstructSide( s_left );
        q_right = reconstructSide( s_right );
    }

  private:
    KOKKOS_INLINE_FUNCTION static Scalar
    reconstructSide( const Scalar* s ) noexcept
    {
        if constexpr ( Order == 3 )
        {
            const Scalar p0 = -0.5 * s[0] + 1.5 * s[1];
            const Scalar p1 = 0.5 * s[1] + 0.5 * s[2];
            return ( 1.0 / 3.0 ) * p0 + ( 2.0 / 3.0 ) * p1;
        }
        else
        {
            const Scalar p0 = ( 1.0 / 3.0 ) * s[0] - ( 7.0 / 6.0 ) * s[1] +
                              ( 11.0 / 6.0 ) * s[2];
            const Scalar p1 = -( 1.0 / 6.0 ) * s[1] + ( 5.0 / 6.0 ) * s[2] +
                              ( 1.0 / 3.0 ) * s[3];
            const Scalar p2 = ( 1.0 / 3.0 ) * s[2] + ( 5.0 / 6.0 ) * s[3] -
                              ( 1.0 / 6.0 ) * s[4];
            return 0.1 * p0 + 0.6 * p1 + 0.3 * p2;
        }
    }
};

using Upwind3 = UpwindLinear<3>;
using Upwind5 = UpwindLinear<5>;

} // namespace hydro
} // namespace heliosk

#endif // end HELIOSK_HYDRO_RECONSTRUCTION_UPWIND_HPP

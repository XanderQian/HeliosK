//---------------------------------------------------------------------------//
/*!
  \file weno7.hpp
  \brief Seventh-order WENO reconstruction: Weno7JS and Weno7Z.

  Both variants share the seven-point stencil, the four four-point
  substencil polynomials, and the Jiang-Shu smoothness indicators beta_k
  (large quartic forms of the substencil data), with optimal linear
  weights d = {1/35, 12/35, 18/35, 4/35}. They differ only in the
  nonlinear weighting:

    - Weno7JS: alpha_k = d_k / (beta_k^2 + eps)
    - Weno7Z:  tau = |beta_3 - beta_0|,
      alpha_k = d_k (1 + (tau / (eps + beta_k))^2)

  The mirrored right stencil reuses identical coefficient formulas, so a
  single one-sided procedure reconstructs both face states.
*/
#ifndef HELIOSK_HYDRO_RECONSTRUCTION_WENO7_HPP
#define HELIOSK_HYDRO_RECONSTRUCTION_WENO7_HPP

#include "hydro/reconstruction/face_stencil.hpp"

namespace heliosk
{
namespace hydro
{

//! The four cubic candidates are common to the JS and Z weights.
template <bool UseZWeights>
struct Weno7 final : FaceStencil<7>
{
    static constexpr Scalar eps = UseZWeights ? 1.0e-6 : 1.0e-30;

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
        const Scalar b0 =
            s[0] * ( 547.0 * s[0] - 3882.0 * s[1] + 4642.0 * s[2] -
                     1854.0 * s[3] ) +
            s[1] * ( 7043.0 * s[1] - 17246.0 * s[2] + 7042.0 * s[3] ) +
            s[2] * ( 11003.0 * s[2] - 9402.0 * s[3] ) + 2107.0 * s[3] * s[3];
        const Scalar b1 =
            s[1] * ( 267.0 * s[1] - 1642.0 * s[2] + 1602.0 * s[3] -
                     494.0 * s[4] ) +
            s[2] * ( 2843.0 * s[2] - 5966.0 * s[3] + 1922.0 * s[4] ) +
            s[3] * ( 3443.0 * s[3] - 2522.0 * s[4] ) + 547.0 * s[4] * s[4];
        const Scalar b2 =
            s[2] * ( 547.0 * s[2] - 2522.0 * s[3] + 1922.0 * s[4] -
                     494.0 * s[5] ) +
            s[3] * ( 3443.0 * s[3] - 5966.0 * s[4] + 1602.0 * s[5] ) +
            s[4] * ( 2843.0 * s[4] - 1642.0 * s[5] ) + 267.0 * s[5] * s[5];
        const Scalar b3 =
            s[3] * ( 2107.0 * s[3] - 9402.0 * s[4] + 7042.0 * s[5] -
                     1854.0 * s[6] ) +
            s[4] * ( 11003.0 * s[4] - 17246.0 * s[5] + 4642.0 * s[6] ) +
            s[5] * ( 7043.0 * s[5] - 3882.0 * s[6] ) + 547.0 * s[6] * s[6];

        const Scalar p0 = -0.25 * s[0] + ( 13.0 / 12.0 ) * s[1] -
                          ( 23.0 / 12.0 ) * s[2] + ( 25.0 / 12.0 ) * s[3];
        const Scalar p1 = ( 1.0 / 12.0 ) * s[1] - ( 5.0 / 12.0 ) * s[2] +
                          ( 13.0 / 12.0 ) * s[3] + 0.25 * s[4];
        const Scalar p2 = -( 1.0 / 12.0 ) * s[2] + ( 7.0 / 12.0 ) * s[3] +
                          ( 7.0 / 12.0 ) * s[4] - ( 1.0 / 12.0 ) * s[5];
        const Scalar p3 = 0.25 * s[3] + ( 13.0 / 12.0 ) * s[4] -
                          ( 5.0 / 12.0 ) * s[5] + ( 1.0 / 12.0 ) * s[6];

        Scalar a0, a1, a2, a3;
        if constexpr ( UseZWeights )
        {
            const Scalar tau = Kokkos::abs( b3 - b0 );

            const Scalar z0 = tau / ( eps + b0 );
            const Scalar z1 = tau / ( eps + b1 );
            const Scalar z2 = tau / ( eps + b2 );
            const Scalar z3 = tau / ( eps + b3 );
            a0 = ( 1.0 / 35.0 ) * ( 1.0 + z0 * z0 );
            a1 = ( 12.0 / 35.0 ) * ( 1.0 + z1 * z1 );
            a2 = ( 18.0 / 35.0 ) * ( 1.0 + z2 * z2 );
            a3 = ( 4.0 / 35.0 ) * ( 1.0 + z3 * z3 );
        }
        else
        {
            a0 = ( 1.0 / 35.0 ) / ( b0 * b0 + eps );
            a1 = ( 12.0 / 35.0 ) / ( b1 * b1 + eps );
            a2 = ( 18.0 / 35.0 ) / ( b2 * b2 + eps );
            a3 = ( 4.0 / 35.0 ) / ( b3 * b3 + eps );
        }
        const Scalar inv_sum = 1.0 / ( a0 + a1 + a2 + a3 );
        return inv_sum * ( a0 * p0 + a1 * p1 + a2 * p2 + a3 * p3 );
    }
};

using Weno7JS = Weno7<false>;
using Weno7Z = Weno7<true>;

} // namespace hydro
} // namespace heliosk

#endif // end HELIOSK_HYDRO_RECONSTRUCTION_WENO7_HPP

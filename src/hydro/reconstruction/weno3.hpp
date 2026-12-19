//---------------------------------------------------------------------------//
/*!
  \file weno3.hpp
  \brief Third-order WENO reconstruction with two linear substencils.

  All variants share the three-point stencil, the two two-point substencil
  polynomials, and the quadratic smoothness indicators

      beta_0 = (u_{i-2} - u_{i-1})^2,  beta_1 = (u_{i-1} - u_i)^2
      P_0 = (3 u_{i-1} - u_{i-2}) / 2, P_1 = (u_{i-1} + u_i) / 2

  with optimal linear weights d = {1/3, 2/3}. They differ in the nonlinear
  weighting:

    - Weno3JS: alpha_k = d_k / (beta_k^2 + eps)
    - Weno3Z:  tau = |beta_0 - beta_1|,
      alpha_k = d_k (1 + (tau / (eps + beta_k))^2)
    - Weno3N:  beta_s = (13/12)(u_{i-2} - 2u_{i-1} + u_i)^2
                      + (1/4)(u_{i-2} - u_i)^2,
      tau = |(beta_0 + beta_1)/2 - beta_s|,
      alpha_k = d_k (1 + tau / (beta_k + eps))
    - Weno3FP: beta_s with the 1/12 leading coefficient,
      alpha_k = d_k (1 + (tau + eps)/(beta_k + eps)
                     + (beta_k + eps)/(tau + eps))

  The mirrored right stencil reuses identical coefficient formulas, so a
  single one-sided procedure reconstructs both face states.
*/
#ifndef HELIOSK_HYDRO_RECONSTRUCTION_WENO3_HPP
#define HELIOSK_HYDRO_RECONSTRUCTION_WENO3_HPP

#include "hydro/reconstruction/face_stencil.hpp"

namespace heliosk
{
namespace hydro
{

enum class Weno3Weights
{
    JiangShu,
    Z,
    LinearZ,
    N,
    FP
};

//! Three-point WENO reconstruction with a compile-time choice of weights.
template <Weno3Weights Weights>
struct Weno3 final : FaceStencil<3>
{
    static constexpr Scalar eps = Weights == Weno3Weights::Z ? 1.0e-6 : 1.0e-30;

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
        const Scalar b0 = ( s[0] - s[1] ) * ( s[0] - s[1] );
        const Scalar b1 = ( s[1] - s[2] ) * ( s[1] - s[2] );
        const Scalar p0 = -0.5 * s[0] + 1.5 * s[1];
        const Scalar p1 = 0.5 * s[1] + 0.5 * s[2];
        Scalar a0 = 1.0 / 3.0;
        Scalar a1 = 2.0 / 3.0;
        if constexpr ( Weights == Weno3Weights::JiangShu )
        {
            a0 *= 1.0 / ( b0 * b0 + eps );
            a1 *= 1.0 / ( b1 * b1 + eps );
        }
        else if constexpr ( Weights == Weno3Weights::Z )
        {
            const Scalar tau = Kokkos::abs( b0 - b1 );
            const Scalar z0 = tau / ( eps + b0 );
            const Scalar z1 = tau / ( eps + b1 );
            a0 *= 1.0 + z0 * z0;
            a1 *= 1.0 + z1 * z1;
        }
        else if constexpr ( Weights == Weno3Weights::LinearZ )
        {
            const Scalar tau = Kokkos::abs( b0 - b1 );
            a0 *= 1.0 + tau / ( b0 + eps );
            a1 *= 1.0 + tau / ( b1 + eps );
        }
        else
        {
            constexpr Scalar coeff =
                Weights == Weno3Weights::N ? 13.0 / 12.0 : 1.0 / 12.0;
            const Scalar d2nd = s[0] - 2.0 * s[1] + s[2];
            const Scalar d1st = s[0] - s[2];
            const Scalar bs = coeff * d2nd * d2nd + 0.25 * d1st * d1st;
            const Scalar tau = Kokkos::abs( 0.5 * ( b0 + b1 ) - bs );
            if constexpr ( Weights == Weno3Weights::N )
            {
                a0 *= 1.0 + tau / ( b0 + eps );
                a1 *= 1.0 + tau / ( b1 + eps );
            }
            else
            {
                a0 *= 1.0 + ( tau + eps ) / ( b0 + eps ) +
                      ( b0 + eps ) / ( tau + eps );
                a1 *= 1.0 + ( tau + eps ) / ( b1 + eps ) +
                      ( b1 + eps ) / ( tau + eps );
            }
        }
        const Scalar inv_sum = 1.0 / ( a0 + a1 );
        return inv_sum * ( a0 * p0 + a1 * p1 );
    }
};

using Weno3JS = Weno3<Weno3Weights::JiangShu>;
using Weno3Z = Weno3<Weno3Weights::Z>;
using Weno3N = Weno3<Weno3Weights::N>;
using Weno3FP = Weno3<Weno3Weights::FP>;

} // namespace hydro
} // namespace heliosk

#endif // end HELIOSK_HYDRO_RECONSTRUCTION_WENO3_HPP

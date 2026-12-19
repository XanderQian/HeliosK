//---------------------------------------------------------------------------//
/*!
  \file weno6cu.hpp
  \brief Sixth-order-stencil central-upwind WENO: the Weno6CU family.

  Six-point stencil with three Jiang-Shu substencil indicators beta_0..2,
  a whole-stencil smoothness indicator beta_3 (the large quadratic form of
  Hu et al.), and four candidate polynomials

      P_0 = (1/3)u_{i-3} - (7/6)u_{i-2} + (11/6)u_{i-1}
      P_1 = -(1/6)u_{i-2} + (5/6)u_{i-1} + (1/3)u_i
      P_2 = (1/3)u_{i-1} + (5/6)u_i - (1/6)u_{i+1}
      P_3 = (11/6)u_i - (7/6)u_{i+1} + (1/3)u_{i+2}

      beta_ave = (beta_0 + 4 beta_1 + beta_2) / 6
      tau      = beta_3 - beta_ave   (signed, not absolute)

  with linear weights d = {0.05, 0.45, 0.45, 0.05}. The variants differ in
  the nonlinear weighting:

    - Weno6CU (Variant 0):  alpha_k = d_k (20 + tau/(beta_k + eps))
    - Weno6CUM1 (Variant 1): f_k = tau/(beta_k + 1e-8),
      alpha_k = d_k (1000 + f_k)^4
    - Weno6CUM2 (Variant 2): as CUM1 but f_k scaled by
      (beta_ave + 1e8)/(beta_k + 1e8)

  The grid-spacing normalization of the reference implementation is unity
  (dx2 = 1), matching the original central-upwind formulation on uniform
  grids. The mirrored right stencil reuses identical coefficient formulas.
*/
#ifndef HELIOSK_HYDRO_RECONSTRUCTION_WENO6CU_HPP
#define HELIOSK_HYDRO_RECONSTRUCTION_WENO6CU_HPP

#include "hydro/reconstruction/weno5.hpp"

namespace heliosk
{
namespace hydro
{

//! Whole-stencil smoothness used by TENO6 and central-upwind WENO.
KOKKOS_INLINE_FUNCTION Scalar sixPointSmoothness( const Scalar* s ) noexcept
{
    return ( 1.0 / 10080.0 / 12.0 ) *
           ( 271779.0 * s[0] * s[0] +
             s[0] * ( -2380800.0 * s[1] + 4086352.0 * s[2] - 3462252.0 * s[3] +
                      1458762.0 * s[4] - 245620.0 * s[5] ) +
             s[1] * ( 5653317.0 * s[1] - 20427884.0 * s[2] + 17905032.0 * s[3] -
                      7727988.0 * s[4] + 1325006.0 * s[5] ) +
             s[2] * ( 19510972.0 * s[2] - 35817664.0 * s[3] +
                      15929912.0 * s[4] - 2792660.0 * s[5] ) +
             s[3] *
                 ( 17195652.0 * s[3] - 15880404.0 * s[4] + 2863984.0 * s[5] ) +
             s[4] * ( 3824847.0 * s[4] - 1429976.0 * s[5] ) +
             139633.0 * s[5] * s[5] );
}

//---------------------------------------------------------------------------//
template <int Variant>
    requires( Variant >= 0 && Variant <= 2 )
struct Weno6CUFamily final : FaceStencil<6>
{
    static constexpr Scalar eps = 1.0e-30;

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
        const auto [b0, b1, b2, p0, p1, p2] = QuadraticSubstencils( s );
        const Scalar b3 = sixPointSmoothness( s );
        const Scalar p3 =
            ( 11.0 / 6.0 ) * s[3] - ( 7.0 / 6.0 ) * s[4] + ( 1.0 / 3.0 ) * s[5];

        const Scalar bave = ( b0 + 4.0 * b1 + b2 ) / 6.0;
        const Scalar tau = b3 - bave;

        Scalar a0, a1, a2, a3;
        if constexpr ( Variant == 0 )
        {
            constexpr Scalar c = 20.0;
            a0 = 0.05 * ( c + tau / ( b0 + eps ) );
            a1 = 0.45 * ( c + tau / ( b1 + eps ) );
            a2 = 0.45 * ( c + tau / ( b2 + eps ) );
            a3 = 0.05 * ( c + tau / ( b3 + eps ) );
        }
        else
        {
            constexpr Scalar cq = 1000.0;
            constexpr Scalar epsm = 1.0e-8;
            constexpr Scalar chi = 1.0e8;
            constexpr Scalar dx2 = 1.0;
            Scalar f0 = tau / ( b0 + epsm * dx2 );
            Scalar f1 = tau / ( b1 + epsm * dx2 );
            Scalar f2 = tau / ( b2 + epsm * dx2 );
            Scalar f3 = tau / ( b3 + epsm * dx2 );
            if constexpr ( Variant == 2 )
            {
                f0 *= ( bave + chi * dx2 ) / ( b0 + chi * dx2 );
                f1 *= ( bave + chi * dx2 ) / ( b1 + chi * dx2 );
                f2 *= ( bave + chi * dx2 ) / ( b2 + chi * dx2 );
                f3 *= ( bave + chi * dx2 ) / ( b3 + chi * dx2 );
            }
            const Scalar q0 = cq + f0;
            const Scalar q1 = cq + f1;
            const Scalar q2 = cq + f2;
            const Scalar q3 = cq + f3;
            a0 = 0.05 * ( q0 * q0 ) * ( q0 * q0 );
            a1 = 0.45 * ( q1 * q1 ) * ( q1 * q1 );
            a2 = 0.45 * ( q2 * q2 ) * ( q2 * q2 );
            a3 = 0.05 * ( q3 * q3 ) * ( q3 * q3 );
        }

        const Scalar inv_sum = 1.0 / ( a0 + a1 + a2 + a3 );
        return inv_sum * ( a0 * p0 + a1 * p1 + a2 * p2 + a3 * p3 );
    }
};

//! Central-upwind WENO on the six-point stencil.
using Weno6CU = Weno6CUFamily<0>;
//! Modified central-upwind WENO, first variant.
using Weno6CUM1 = Weno6CUFamily<1>;
//! Modified central-upwind WENO, second variant.
using Weno6CUM2 = Weno6CUFamily<2>;

} // namespace hydro
} // namespace heliosk

#endif // end HELIOSK_HYDRO_RECONSTRUCTION_WENO6CU_HPP

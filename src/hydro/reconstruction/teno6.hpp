#ifndef HELIOSK_HYDRO_RECONSTRUCTION_TENO6_HPP
#define HELIOSK_HYDRO_RECONSTRUCTION_TENO6_HPP

#include "reconstruction.hpp"

namespace heliosk
{
namespace hydro
{

//---------------------------------------------------------------------------//
/*!
  \file teno6.hpp
  \brief Sixth-order-stencil TENO adaptive family: Teno6 and Teno6A.

  Six-point stencil with three Jiang-Shu substencil indicators beta_0..2,
  the whole-stencil quadratic form beta_full, a four-point indicator
  beta_3, and four candidate polynomials (three parabolic, one cubic):

      beta_ave = (beta_0 + 4 beta_1 + beta_2) / 6
      tau      = |beta_full - beta_ave|
      gamma_k  = (1 + tau/(eps + beta_k))^6,  gamma_3 uses |beta_3|
      delta_k  = 1 if gamma_k / sum(gamma) >= ct else 0

  with ct = 1e-7 and plain weights d = {0.05, 0.45, 0.30, 0.20} for
  Teno6, or ct = 1e-5 and the optimized adaptive weights

      d = {0.0855682281039113, 0.4294317718960898,
           0.1727270875843552, 0.3122729124156450}

  for Teno6A. The normalization is regularized by eps rather than by an
  all-cutoff rescue. The mirrored right stencil reuses identical
  coefficient formulas, so a single one-sided procedure reconstructs both
  face states.
*/
template <bool Adaptive>
struct Teno6Family final : Interpolator<Teno6Family<Adaptive>>
{
    static constexpr int S = 6;
    static constexpr Scalar eps = 1.0e-30;

    KOKKOS_INLINE_FUNCTION static constexpr int stencilSize_impl() noexcept
    {
        return S;
    }

    KOKKOS_INLINE_FUNCTION static constexpr std::array<int, S>
    offsetsL_impl() noexcept
    {
        return { -3, -2, -1, 0, +1, +2 };
    }

    KOKKOS_INLINE_FUNCTION static constexpr std::array<int, S>
    offsetsR_impl() noexcept
    {
        return { +2, +1, 0, -1, -2, -3 };
    }

    KOKKOS_INLINE_FUNCTION static constexpr int requiredNumGhost_impl() noexcept
    {
        return 3;
    }

    KOKKOS_INLINE_FUNCTION static void impl_face( const Scalar* sL,
                                                  const Scalar* sR, Scalar& qL,
                                                  Scalar& qR ) noexcept
    {
        qL = side( sL );
        qR = side( sR );
    }

  private:
    KOKKOS_INLINE_FUNCTION static Scalar side( const Scalar* s ) noexcept
    {
        constexpr Scalar ct = Adaptive ? 1.0e-5 : 1.0e-7;
        constexpr Scalar d0 = Adaptive ? 0.0855682281039113 : 0.050;
        constexpr Scalar d1 = Adaptive ? 0.4294317718960898 : 0.450;
        constexpr Scalar d2 = Adaptive ? 0.1727270875843552 : 0.300;
        constexpr Scalar d3 = Adaptive ? 0.3122729124156450 : 0.200;

        Scalar b0, b1, b2;
        {
            const Scalar d2nd = s[0] - 2.0 * s[1] + s[2];
            const Scalar d1st = s[0] - 4.0 * s[1] + 3.0 * s[2];
            b0 = ( 13.0 / 12.0 ) * d2nd * d2nd + 0.25 * d1st * d1st;
        }
        {
            const Scalar d2nd = s[1] - 2.0 * s[2] + s[3];
            const Scalar d1st = s[1] - s[3];
            b1 = ( 13.0 / 12.0 ) * d2nd * d2nd + 0.25 * d1st * d1st;
        }
        {
            const Scalar d2nd = s[2] - 2.0 * s[3] + s[4];
            const Scalar d1st = 3.0 * s[2] - 4.0 * s[3] + s[4];
            b2 = ( 13.0 / 12.0 ) * d2nd * d2nd + 0.25 * d1st * d1st;
        }
        const Scalar bfull =
            ( 1.0 / 10080.0 / 12.0 ) *
            ( 271779.0 * s[0] * s[0] +
              s[0] * ( -2380800.0 * s[1] + 4086352.0 * s[2] - 3462252.0 * s[3] +
                       1458762.0 * s[4] - 245620.0 * s[5] ) +
              s[1] *
                  ( 5653317.0 * s[1] - 20427884.0 * s[2] + 17905032.0 * s[3] -
                    7727988.0 * s[4] + 1325006.0 * s[5] ) +
              s[2] * ( 19510972.0 * s[2] - 35817664.0 * s[3] +
                       15929912.0 * s[4] - 2792660.0 * s[5] ) +
              s[3] *
                  ( 17195652.0 * s[3] - 15880404.0 * s[4] + 2863984.0 * s[5] ) +
              s[4] * ( 3824847.0 * s[4] - 1429976.0 * s[5] ) +
              139633.0 * s[5] * s[5] );

        const Scalar b3 =
            ( 1.0 / 240.0 ) *
            ( s[2] * ( 2107.0 * s[2] - 9402.0 * s[3] + 7042.0 * s[4] -
                       1854.0 * s[5] ) +
              s[3] * ( 11003.0 * s[3] - 17246.0 * s[4] + 4642.0 * s[5] ) +
              s[4] * ( 7043.0 * s[4] - 3882.0 * s[5] ) + 547.0 * s[5] * s[5] );

        const Scalar p0 =
            ( 1.0 / 3.0 ) * s[0] - ( 7.0 / 6.0 ) * s[1] + ( 11.0 / 6.0 ) * s[2];
        const Scalar p1 =
            -( 1.0 / 6.0 ) * s[1] + ( 5.0 / 6.0 ) * s[2] + ( 1.0 / 3.0 ) * s[3];
        const Scalar p2 =
            ( 1.0 / 3.0 ) * s[2] + ( 5.0 / 6.0 ) * s[3] - ( 1.0 / 6.0 ) * s[4];
        const Scalar p3 = 0.25 * s[2] + ( 13.0 / 12.0 ) * s[3] -
                          ( 5.0 / 12.0 ) * s[4] + ( 1.0 / 12.0 ) * s[5];

        const Scalar tau = Kokkos::abs( bfull - ( b0 + 4.0 * b1 + b2 ) / 6.0 );

        const Scalar r0 = 1.0 + tau / ( b0 + eps );
        const Scalar r1 = 1.0 + tau / ( b1 + eps );
        const Scalar r2 = 1.0 + tau / ( b2 + eps );
        const Scalar r3 = 1.0 + tau / ( Kokkos::abs( b3 ) + eps );
        const Scalar g0 = ( r0 * r0 ) * ( r0 * r0 ) * ( r0 * r0 );
        const Scalar g1 = ( r1 * r1 ) * ( r1 * r1 ) * ( r1 * r1 );
        const Scalar g2 = ( r2 * r2 ) * ( r2 * r2 ) * ( r2 * r2 );
        const Scalar g3 = ( r3 * r3 ) * ( r3 * r3 ) * ( r3 * r3 );
        const Scalar invg = 1.0 / ( g0 + g1 + g2 + g3 );

        const Scalar w0 = d0 * ( ( g0 * invg < ct ) ? 0.0 : 1.0 );
        const Scalar w1 = d1 * ( ( g1 * invg < ct ) ? 0.0 : 1.0 );
        const Scalar w2 = d2 * ( ( g2 * invg < ct ) ? 0.0 : 1.0 );
        const Scalar w3 = d3 * ( ( g3 * invg < ct ) ? 0.0 : 1.0 );
        const Scalar inv_sum = 1.0 / ( w0 + w1 + w2 + w3 + eps );

        return inv_sum * ( w0 * p0 + w1 * p1 + w2 * p2 + w3 * p3 );
    }
};

//! Sixth-order-stencil TENO with plain linear weights.
using Teno6 = Teno6Family<false>;
//! Sixth-order-stencil adaptive TENO with optimized linear weights.
using Teno6A = Teno6Family<true>;

} // namespace hydro
} // namespace heliosk

#endif // end HELIOSK_HYDRO_RECONSTRUCTION_TENO6_HPP

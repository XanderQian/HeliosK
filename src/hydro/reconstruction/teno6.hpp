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
#ifndef HELIOSK_HYDRO_RECONSTRUCTION_TENO6_HPP
#define HELIOSK_HYDRO_RECONSTRUCTION_TENO6_HPP

#include "hydro/reconstruction/weno6cu.hpp"

namespace heliosk
{
namespace hydro
{

template <bool Adaptive>
struct Teno6Family final : FaceStencil<6>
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
        constexpr Scalar ct = Adaptive ? 1.0e-5 : 1.0e-7;
        constexpr Scalar d0 = Adaptive ? 0.0855682281039113 : 0.050;
        constexpr Scalar d1 = Adaptive ? 0.4294317718960898 : 0.450;
        constexpr Scalar d2 = Adaptive ? 0.1727270875843552 : 0.300;
        constexpr Scalar d3 = Adaptive ? 0.3122729124156450 : 0.200;

        const auto [b0, b1, b2, p0, p1, p2] = QuadraticSubstencils( s );
        const Scalar bfull = sixPointSmoothness( s );
        const Scalar b3 =
            ( 1.0 / 240.0 ) *
            ( s[2] * ( 2107.0 * s[2] - 9402.0 * s[3] + 7042.0 * s[4] -
                       1854.0 * s[5] ) +
              s[3] * ( 11003.0 * s[3] - 17246.0 * s[4] + 4642.0 * s[5] ) +
              s[4] * ( 7043.0 * s[4] - 3882.0 * s[5] ) + 547.0 * s[5] * s[5] );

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

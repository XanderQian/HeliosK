//---------------------------------------------------------------------------//
/*!
  \file teno5.hpp
  \brief Fifth-order TENO reconstruction: Teno5 and Teno5A.

  Both variants share the WENO5 five-point stencil, substencil polynomials,
  and Jiang-Shu smoothness indicators, but replace the continuous nonlinear
  weights by the targeted ENO cutoff mechanism of Fu et al.:

      tau     = |beta_2 - beta_0|
      gamma_k = (1 + tau / (eps + beta_k))^6
      chi_k   = gamma_k / (gamma_0 + gamma_1 + gamma_2)
      delta_k = 1 if chi_k >= ct else 0

  so genuinely smooth substencils contribute their full linear weight
  while nonsmooth ones are discarded exactly. They differ in the linear
  weights and cutoff rescue:

    - Teno5: classical optimal weights d = {1/10, 6/10, 3/10}, eps = 1e-12,
      and the all-cutoff rescue restoring delta_k = 1 everywhere when
      every substencil is rejected.
    - Teno5A: adaptive optimized weights
      d = {0.1235341937, 0.5065006634, 0.3699651429}, eps = 1e-30, and a
      division regularized by eps instead of the rescue.

  The mirrored right stencil reuses identical coefficient formulas, so a
  single one-sided procedure reconstructs both face states.
*/
#ifndef HELIOSK_HYDRO_RECONSTRUCTION_TENO5_HPP
#define HELIOSK_HYDRO_RECONSTRUCTION_TENO5_HPP

#include "hydro/reconstruction/face_stencil.hpp"
#include "hydro/reconstruction/weno5.hpp"

namespace heliosk
{
namespace hydro
{

//---------------------------------------------------------------------------//
//! Fifth-order TENO reconstruction with classical optimal weights.
struct Teno5 final : FaceStencil<5>
{
    static constexpr Scalar eps = 1.0e-12;
    static constexpr Scalar ct = 1.0e-5;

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
        const QuadraticSubstencils w( s );

        const Scalar tau = Kokkos::abs( w.b2 - w.b0 );

        const Scalar r0 = 1.0 + tau / ( eps + w.b0 );
        const Scalar r1 = 1.0 + tau / ( eps + w.b1 );
        const Scalar r2 = 1.0 + tau / ( eps + w.b2 );
        const Scalar g0 = ( r0 * r0 ) * ( r0 * r0 ) * ( r0 * r0 );
        const Scalar g1 = ( r1 * r1 ) * ( r1 * r1 ) * ( r1 * r1 );
        const Scalar g2 = ( r2 * r2 ) * ( r2 * r2 ) * ( r2 * r2 );
        const Scalar gsum = g0 + g1 + g2;

        Scalar d0 = ( g0 / gsum < ct ) ? 0.0 : 1.0;
        Scalar d1 = ( g1 / gsum < ct ) ? 0.0 : 1.0;
        Scalar d2 = ( g2 / gsum < ct ) ? 0.0 : 1.0;

        if ( d0 + d1 + d2 < 0.5 )
        {
            d0 = 1.0;
            d1 = 1.0;
            d2 = 1.0;
        }

        const Scalar a0 = 0.1 * d0;
        const Scalar a1 = 0.6 * d1;
        const Scalar a2 = 0.3 * d2;
        const Scalar inv_sum = 1.0 / ( a0 + a1 + a2 );

        return inv_sum * ( a0 * w.p0 + a1 * w.p1 + a2 * w.p2 );
    }
};

//---------------------------------------------------------------------------//
/*!
  \brief Fifth-order TENO adaptive family, selected by the Adaptive flag.

  Adaptive = true reproduces Teno5A with the optimized linear weights of
  the reference implementation; Adaptive = false falls back to the plain
  weights d = {0.05, 0.55, 0.40}.
*/
template <bool Adaptive>
struct Teno5Family final : FaceStencil<5>
{
    static constexpr Scalar eps = 1.0e-30;
    static constexpr Scalar ct = 1.0e-5;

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
        constexpr Scalar d0 = Adaptive ? 0.1235341937 : 0.05;
        constexpr Scalar d1 = Adaptive ? 0.5065006634 : 0.55;
        constexpr Scalar d2 = Adaptive ? 0.3699651429 : 0.40;

        const QuadraticSubstencils w( s );

        const Scalar tau = Kokkos::abs( w.b0 - w.b2 );

        const Scalar r0 = 1.0 + tau / ( w.b0 + eps );
        const Scalar r1 = 1.0 + tau / ( w.b1 + eps );
        const Scalar r2 = 1.0 + tau / ( w.b2 + eps );
        const Scalar g0 = ( r0 * r0 ) * ( r0 * r0 ) * ( r0 * r0 );
        const Scalar g1 = ( r1 * r1 ) * ( r1 * r1 ) * ( r1 * r1 );
        const Scalar g2 = ( r2 * r2 ) * ( r2 * r2 ) * ( r2 * r2 );
        const Scalar invg = 1.0 / ( g0 + g1 + g2 );

        const Scalar w0 = d0 * ( ( g0 * invg < ct ) ? 0.0 : 1.0 );
        const Scalar w1 = d1 * ( ( g1 * invg < ct ) ? 0.0 : 1.0 );
        const Scalar w2 = d2 * ( ( g2 * invg < ct ) ? 0.0 : 1.0 );
        const Scalar inv_sum = 1.0 / ( w0 + w1 + w2 + eps );

        return inv_sum * ( w0 * w.p0 + w1 * w.p1 + w2 * w.p2 );
    }
};

//! Fifth-order adaptive TENO with optimized linear weights.
using Teno5A = Teno5Family<true>;

} // namespace hydro
} // namespace heliosk

#endif // end HELIOSK_HYDRO_RECONSTRUCTION_TENO5_HPP

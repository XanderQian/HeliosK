#ifndef HELIOSK_HYDRO_RECONSTRUCTION_WENO_HPP
#define HELIOSK_HYDRO_RECONSTRUCTION_WENO_HPP

#include "reconstruction.hpp"

namespace heliosk
{
namespace hydro
{

//---------------------------------------------------------------------------//
/*!
  \file weno.hpp
  \brief Fifth-order WENO-JS reconstruction.

  Same five-point stencil and substencil polynomials as UpwindLinear<5>,
  but the linear optimal weights (1/10, 6/10, 3/10) are replaced by
  Jiang-Shu nonlinear weights

      beta_k smoothness indicators, alpha_k = d_k / (eps + beta_k)^2,
      omega_k = alpha_k / sum(alpha),

  so smooth regions recover fifth order while discontinuities revert to
  the smoothest substencil. The mirrored right stencil reuses identical
  coefficient formulas.
*/
struct Weno5 final : Interpolator<Weno5>
{
    static constexpr int S = 5;

    KOKKOS_INLINE_FUNCTION static constexpr int stencilSize_impl() noexcept
    {
        return S;
    }

    KOKKOS_INLINE_FUNCTION static constexpr std::array<int, S>
    offsetsL_impl() noexcept
    {
        return { -3, -2, -1, 0, +1 };
    }

    KOKKOS_INLINE_FUNCTION static constexpr std::array<int, S>
    offsetsR_impl() noexcept
    {
        return { +2, +1, 0, -1, -2 };
    }

    KOKKOS_INLINE_FUNCTION static constexpr int requiredNumGhost_impl() noexcept
    {
        return 3;
    }

    KOKKOS_INLINE_FUNCTION static void
    impl_face( const Scalar* sL, const Scalar* sR, Scalar& qL,
               Scalar& qR ) noexcept
    {
        qL = side( sL );
        qR = side( sR );
    }

  private:
    // One-sided nonlinear reconstruction. The three consecutive triplets
    // of s[0..4] are the substencils; the shift-invariant Jiang-Shu
    // smoothness indicators apply to each triplet alike.
    KOKKOS_INLINE_FUNCTION static Scalar side( const Scalar* s ) noexcept
    {
        constexpr Scalar eps = 1.e-6;

        const Scalar b0 = ( 13.0 / 12.0 ) * sq( s[0] - 2.0 * s[1] + s[2] ) +
                          0.25 * sq( s[0] - 4.0 * s[1] + 3.0 * s[2] );
        const Scalar b1 = ( 13.0 / 12.0 ) * sq( s[1] - 2.0 * s[2] + s[3] ) +
                          0.25 * sq( s[1] - s[3] );
        const Scalar b2 = ( 13.0 / 12.0 ) * sq( s[2] - 2.0 * s[3] + s[4] ) +
                          0.25 * sq( 3.0 * s[2] - 4.0 * s[3] + s[4] );

        const Scalar a0 = 0.1 / sq( eps + b0 );
        const Scalar a1 = 0.6 / sq( eps + b1 );
        const Scalar a2 = 0.3 / sq( eps + b2 );
        const Scalar inv_sum = 1.0 / ( a0 + a1 + a2 );
        const Scalar w0 = a0 * inv_sum;
        const Scalar w1 = a1 * inv_sum;
        const Scalar w2 = a2 * inv_sum;

        const Scalar p0 = ( 1.0 / 3.0 ) * s[0] - ( 7.0 / 6.0 ) * s[1] +
                          ( 11.0 / 6.0 ) * s[2];
        const Scalar p1 = -( 1.0 / 6.0 ) * s[1] + ( 5.0 / 6.0 ) * s[2] +
                          ( 1.0 / 3.0 ) * s[3];
        const Scalar p2 = ( 1.0 / 3.0 ) * s[2] + ( 5.0 / 6.0 ) * s[3] -
                          ( 1.0 / 6.0 ) * s[4];

        return w0 * p0 + w1 * p1 + w2 * p2;
    }

    KOKKOS_INLINE_FUNCTION static constexpr Scalar sq( Scalar x ) noexcept
    {
        return x * x;
    }
};

} // namespace hydro
} // namespace heliosk

#endif // end HELIOSK_HYDRO_RECONSTRUCTION_WENO_HPP

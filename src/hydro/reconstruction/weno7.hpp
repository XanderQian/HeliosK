#ifndef HELIOSK_HYDRO_RECONSTRUCTION_WENO7_HPP
#define HELIOSK_HYDRO_RECONSTRUCTION_WENO7_HPP

#include "reconstruction.hpp"

namespace heliosk
{
namespace hydro
{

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

namespace detail
{

//! Four-point substencil analysis shared by the seventh-order variants:
//! Jiang-Shu indicators b0..b3 (leftmost to rightmost) and substencil
//! polynomials p0..p3 of s[0..6].
struct Weno7Analysis
{
    Scalar b0, b1, b2, b3;
    Scalar p0, p1, p2, p3;
};

KOKKOS_INLINE_FUNCTION static Weno7Analysis
weno7_analysis( const Scalar* s ) noexcept
{
    Weno7Analysis w;
    w.b0 = s[0] * ( 547.0 * s[0] - 3882.0 * s[1] + 4642.0 * s[2] -
                    1854.0 * s[3] ) +
           s[1] * ( 7043.0 * s[1] - 17246.0 * s[2] + 7042.0 * s[3] ) +
           s[2] * ( 11003.0 * s[2] - 9402.0 * s[3] ) + 2107.0 * s[3] * s[3];
    w.b1 =
        s[1] * ( 267.0 * s[1] - 1642.0 * s[2] + 1602.0 * s[3] - 494.0 * s[4] ) +
        s[2] * ( 2843.0 * s[2] - 5966.0 * s[3] + 1922.0 * s[4] ) +
        s[3] * ( 3443.0 * s[3] - 2522.0 * s[4] ) + 547.0 * s[4] * s[4];
    w.b2 =
        s[2] * ( 547.0 * s[2] - 2522.0 * s[3] + 1922.0 * s[4] - 494.0 * s[5] ) +
        s[3] * ( 3443.0 * s[3] - 5966.0 * s[4] + 1602.0 * s[5] ) +
        s[4] * ( 2843.0 * s[4] - 1642.0 * s[5] ) + 267.0 * s[5] * s[5];
    w.b3 = s[3] * ( 2107.0 * s[3] - 9402.0 * s[4] + 7042.0 * s[5] -
                    1854.0 * s[6] ) +
           s[4] * ( 11003.0 * s[4] - 17246.0 * s[5] + 4642.0 * s[6] ) +
           s[5] * ( 7043.0 * s[5] - 3882.0 * s[6] ) + 547.0 * s[6] * s[6];

    w.p0 = -0.25 * s[0] + ( 13.0 / 12.0 ) * s[1] - ( 23.0 / 12.0 ) * s[2] +
           ( 25.0 / 12.0 ) * s[3];
    w.p1 = ( 1.0 / 12.0 ) * s[1] - ( 5.0 / 12.0 ) * s[2] +
           ( 13.0 / 12.0 ) * s[3] + 0.25 * s[4];
    w.p2 = -( 1.0 / 12.0 ) * s[2] + ( 7.0 / 12.0 ) * s[3] +
           ( 7.0 / 12.0 ) * s[4] - ( 1.0 / 12.0 ) * s[5];
    w.p3 = 0.25 * s[3] + ( 13.0 / 12.0 ) * s[4] - ( 5.0 / 12.0 ) * s[5] +
           ( 1.0 / 12.0 ) * s[6];
    return w;
}

} // namespace detail

//---------------------------------------------------------------------------//
//! Seventh-order WENO-JS reconstruction.
struct Weno7JS final : Interpolator<Weno7JS>
{
    static constexpr int S = 7;
    static constexpr Scalar eps = 1.0e-30;

    KOKKOS_INLINE_FUNCTION static constexpr int stencilSize_impl() noexcept
    {
        return S;
    }

    KOKKOS_INLINE_FUNCTION static constexpr std::array<int, S>
    offsetsL_impl() noexcept
    {
        return { -4, -3, -2, -1, 0, +1, +2 };
    }

    KOKKOS_INLINE_FUNCTION static constexpr std::array<int, S>
    offsetsR_impl() noexcept
    {
        return { +3, +2, +1, 0, -1, -2, -3 };
    }

    KOKKOS_INLINE_FUNCTION static constexpr int requiredNumGhost_impl() noexcept
    {
        return 4;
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
        const detail::Weno7Analysis w = detail::weno7_analysis( s );

        const Scalar a0 = ( 1.0 / 35.0 ) / ( w.b0 * w.b0 + eps );
        const Scalar a1 = ( 12.0 / 35.0 ) / ( w.b1 * w.b1 + eps );
        const Scalar a2 = ( 18.0 / 35.0 ) / ( w.b2 * w.b2 + eps );
        const Scalar a3 = ( 4.0 / 35.0 ) / ( w.b3 * w.b3 + eps );
        const Scalar inv_sum = 1.0 / ( a0 + a1 + a2 + a3 );

        return inv_sum * ( a0 * w.p0 + a1 * w.p1 + a2 * w.p2 + a3 * w.p3 );
    }
};

//---------------------------------------------------------------------------//
//! Seventh-order WENO-Z reconstruction.
struct Weno7Z final : Interpolator<Weno7Z>
{
    static constexpr int S = 7;
    static constexpr Scalar eps = 1.0e-6;

    KOKKOS_INLINE_FUNCTION static constexpr int stencilSize_impl() noexcept
    {
        return S;
    }

    KOKKOS_INLINE_FUNCTION static constexpr std::array<int, S>
    offsetsL_impl() noexcept
    {
        return { -4, -3, -2, -1, 0, +1, +2 };
    }

    KOKKOS_INLINE_FUNCTION static constexpr std::array<int, S>
    offsetsR_impl() noexcept
    {
        return { +3, +2, +1, 0, -1, -2, -3 };
    }

    KOKKOS_INLINE_FUNCTION static constexpr int requiredNumGhost_impl() noexcept
    {
        return 4;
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
        const detail::Weno7Analysis w = detail::weno7_analysis( s );

        const Scalar tau = Kokkos::abs( w.b3 - w.b0 );

        const Scalar z0 = tau / ( eps + w.b0 );
        const Scalar z1 = tau / ( eps + w.b1 );
        const Scalar z2 = tau / ( eps + w.b2 );
        const Scalar z3 = tau / ( eps + w.b3 );
        const Scalar a0 = ( 1.0 / 35.0 ) * ( 1.0 + z0 * z0 );
        const Scalar a1 = ( 12.0 / 35.0 ) * ( 1.0 + z1 * z1 );
        const Scalar a2 = ( 18.0 / 35.0 ) * ( 1.0 + z2 * z2 );
        const Scalar a3 = ( 4.0 / 35.0 ) * ( 1.0 + z3 * z3 );
        const Scalar inv_sum = 1.0 / ( a0 + a1 + a2 + a3 );

        return inv_sum * ( a0 * w.p0 + a1 * w.p1 + a2 * w.p2 + a3 * w.p3 );
    }
};

} // namespace hydro
} // namespace heliosk

#endif // end HELIOSK_HYDRO_RECONSTRUCTION_WENO7_HPP

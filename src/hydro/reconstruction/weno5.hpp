#ifndef HELIOSK_HYDRO_RECONSTRUCTION_WENO5_HPP
#define HELIOSK_HYDRO_RECONSTRUCTION_WENO5_HPP

#include "reconstruction.hpp"

namespace heliosk
{
namespace hydro
{

//---------------------------------------------------------------------------//
/*!
  \file weno5.hpp
  \brief Fifth-order WENO reconstruction: Weno5JS (Jiang-Shu) and Weno5Z.

  Both variants share the five-point stencil, the three substencil
  polynomials, and the Jiang-Shu smoothness indicators:

      beta_0 = (13/12)(u_{i-3} - 2u_{i-2} + u_{i-1})^2
             + (1/4)(u_{i-3} - 4u_{i-2} + 3u_{i-1})^2
      beta_1 = (13/12)(u_{i-2} - 2u_{i-1} + u_i)^2
             + (1/4)(u_{i-2} - u_i)^2
      beta_2 = (13/12)(u_{i-1} - 2u_i + u_{i+1})^2
             + (1/4)(3u_{i-1} - 4u_i + u_{i+1})^2

      P_0 = (1/3)u_{i-3} - (7/6)u_{i-2} + (11/6)u_{i-1}
      P_1 = -(1/6)u_{i-2} + (5/6)u_{i-1} + (1/3)u_i
      P_2 = (1/3)u_{i-1} + (5/6)u_i - (1/6)u_{i+1}

  with optimal linear weights d = {1/10, 6/10, 3/10}. They differ only in
  the nonlinear weighting:

    - Weno5JS (Jiang & Shu 1996): alpha_k = d_k / (eps + beta_k)^2
    - Weno5Z (Borges et al. 2008): tau = |beta_2 - beta_0|,
      alpha_k = d_k (1 + (tau / (eps + beta_k))^2)

  The mirrored right stencil reuses identical coefficient formulas, so a
  single one-sided procedure reconstructs both face states.
*/

namespace detail
{

//! Jiang-Shu smoothness indicators (b) and substencil polynomials (p) of
//! the five-point third-order substencils of s[0..4].
struct Weno5Analysis
{
    Scalar b0, b1, b2;
    Scalar p0, p1, p2;
};

KOKKOS_INLINE_FUNCTION static Weno5Analysis
weno5_analysis( const Scalar* s ) noexcept
{
    Weno5Analysis w;
    w.b0 = ( 13.0 / 12.0 ) * ( s[0] - 2.0 * s[1] + s[2] ) *
               ( s[0] - 2.0 * s[1] + s[2] ) +
           0.25 * ( s[0] - 4.0 * s[1] + 3.0 * s[2] ) *
               ( s[0] - 4.0 * s[1] + 3.0 * s[2] );
    w.b1 = ( 13.0 / 12.0 ) * ( s[1] - 2.0 * s[2] + s[3] ) *
               ( s[1] - 2.0 * s[2] + s[3] ) +
           0.25 * ( s[1] - s[3] ) * ( s[1] - s[3] );
    w.b2 = ( 13.0 / 12.0 ) * ( s[2] - 2.0 * s[3] + s[4] ) *
               ( s[2] - 2.0 * s[3] + s[4] ) +
           0.25 * ( 3.0 * s[2] - 4.0 * s[3] + s[4] ) *
               ( 3.0 * s[2] - 4.0 * s[3] + s[4] );

    w.p0 = ( 1.0 / 3.0 ) * s[0] - ( 7.0 / 6.0 ) * s[1] + ( 11.0 / 6.0 ) * s[2];
    w.p1 = -( 1.0 / 6.0 ) * s[1] + ( 5.0 / 6.0 ) * s[2] + ( 1.0 / 3.0 ) * s[3];
    w.p2 = ( 1.0 / 3.0 ) * s[2] + ( 5.0 / 6.0 ) * s[3] - ( 1.0 / 6.0 ) * s[4];
    return w;
}

} // namespace detail

//---------------------------------------------------------------------------//
//! Fifth-order WENO-JS reconstruction (Jiang & Shu 1996).
struct Weno5JS final : Interpolator<Weno5JS>
{
    static constexpr int S = 5;
    static constexpr Scalar eps = 1.0e-6;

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

    KOKKOS_INLINE_FUNCTION static void impl_face( const Scalar* sL,
                                                  const Scalar* sR, Scalar& qL,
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
        const detail::Weno5Analysis w = detail::weno5_analysis( s );

        const Scalar a0 = 0.1 / ( ( eps + w.b0 ) * ( eps + w.b0 ) );
        const Scalar a1 = 0.6 / ( ( eps + w.b1 ) * ( eps + w.b1 ) );
        const Scalar a2 = 0.3 / ( ( eps + w.b2 ) * ( eps + w.b2 ) );
        const Scalar inv_sum = 1.0 / ( a0 + a1 + a2 );

        return inv_sum * ( a0 * w.p0 + a1 * w.p1 + a2 * w.p2 );
    }
};

//---------------------------------------------------------------------------//
//! Fifth-order WENO-Z reconstruction (Borges et al. 2008).
struct Weno5Z final : Interpolator<Weno5Z>
{
    static constexpr int S = 5;
    static constexpr Scalar eps = 1.0e-6;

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
        const detail::Weno5Analysis w = detail::weno5_analysis( s );

        const Scalar tau = Kokkos::abs( w.b2 - w.b0 );

        const Scalar z0 = tau / ( eps + w.b0 );
        const Scalar z1 = tau / ( eps + w.b1 );
        const Scalar z2 = tau / ( eps + w.b2 );
        const Scalar a0 = 0.1 * ( 1.0 + z0 * z0 );
        const Scalar a1 = 0.6 * ( 1.0 + z1 * z1 );
        const Scalar a2 = 0.3 * ( 1.0 + z2 * z2 );
        const Scalar inv_sum = 1.0 / ( a0 + a1 + a2 );

        return inv_sum * ( a0 * w.p0 + a1 * w.p1 + a2 * w.p2 );
    }
};

} // namespace hydro
} // namespace heliosk

#endif // end HELIOSK_HYDRO_RECONSTRUCTION_WENO5_HPP

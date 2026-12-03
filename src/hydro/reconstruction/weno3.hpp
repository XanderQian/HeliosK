#ifndef HELIOSK_HYDRO_RECONSTRUCTION_WENO3_HPP
#define HELIOSK_HYDRO_RECONSTRUCTION_WENO3_HPP

#include "reconstruction.hpp"

namespace heliosk
{
namespace hydro
{

//---------------------------------------------------------------------------//
/*!
  \file weno3.hpp
  \brief Third-order WENO reconstruction: Weno3Z and the Weno3Extra variants.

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

namespace detail
{

//! Two-point substencil analysis shared by all third-order WENO variants.
struct Weno3Analysis
{
    Scalar b0, b1;
    Scalar p0, p1;
};

KOKKOS_INLINE_FUNCTION static Weno3Analysis
weno3_analysis( const Scalar* s ) noexcept
{
    Weno3Analysis w;
    w.b0 = ( s[0] - s[1] ) * ( s[0] - s[1] );
    w.b1 = ( s[1] - s[2] ) * ( s[1] - s[2] );
    w.p0 = -0.5 * s[0] + 1.5 * s[1];
    w.p1 = 0.5 * s[1] + 0.5 * s[2];
    return w;
}

} // namespace detail

//---------------------------------------------------------------------------//
//! Third-order WENO-Z reconstruction.
struct Weno3Z final : Interpolator<Weno3Z>
{
    static constexpr int S = 3;
    static constexpr Scalar eps = 1.0e-6;

    KOKKOS_INLINE_FUNCTION static constexpr int stencilSize_impl() noexcept
    {
        return S;
    }

    KOKKOS_INLINE_FUNCTION static constexpr std::array<int, S>
    offsetsL_impl() noexcept
    {
        return { -2, -1, 0 };
    }

    KOKKOS_INLINE_FUNCTION static constexpr std::array<int, S>
    offsetsR_impl() noexcept
    {
        return { +1, 0, -1 };
    }

    KOKKOS_INLINE_FUNCTION static constexpr int requiredNumGhost_impl() noexcept
    {
        return 2;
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
        const detail::Weno3Analysis w = detail::weno3_analysis( s );

        const Scalar tau = Kokkos::abs( w.b0 - w.b1 );

        const Scalar z0 = tau / ( eps + w.b0 );
        const Scalar z1 = tau / ( eps + w.b1 );
        const Scalar a0 = ( 1.0 / 3.0 ) * ( 1.0 + z0 * z0 );
        const Scalar a1 = ( 2.0 / 3.0 ) * ( 1.0 + z1 * z1 );
        const Scalar inv_sum = 1.0 / ( a0 + a1 );

        return inv_sum * ( a0 * w.p0 + a1 * w.p1 );
    }
};

//---------------------------------------------------------------------------//
/*!
  \brief Third-order WENO extra variants, selected by the Variant parameter.

  Variant 0 = classical Jiang-Shu weights (Weno3JS),
  Variant 1 = Z-type weights with unsquared tau ratio,
  Variant 2 = N-type weights with the whole-stencil indicator (Weno3N),
  Variant 3 = FP-type weights with the reciprocal penalty term (Weno3FP).
*/
template <int Variant>
struct Weno3Extra final : Interpolator<Weno3Extra<Variant>>
{
    static constexpr int S = 3;
    static constexpr Scalar eps = 1.0e-30;

    KOKKOS_INLINE_FUNCTION static constexpr int stencilSize_impl() noexcept
    {
        return S;
    }

    KOKKOS_INLINE_FUNCTION static constexpr std::array<int, S>
    offsetsL_impl() noexcept
    {
        return { -2, -1, 0 };
    }

    KOKKOS_INLINE_FUNCTION static constexpr std::array<int, S>
    offsetsR_impl() noexcept
    {
        return { +1, 0, -1 };
    }

    KOKKOS_INLINE_FUNCTION static constexpr int requiredNumGhost_impl() noexcept
    {
        return 2;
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
        const detail::Weno3Analysis w = detail::weno3_analysis( s );

        Scalar a0 = 1.0 / 3.0;
        Scalar a1 = 2.0 / 3.0;

        if constexpr ( Variant == 0 )
        {
            a0 *= 1.0 / ( w.b0 * w.b0 + eps );
            a1 *= 1.0 / ( w.b1 * w.b1 + eps );
        }
        else if constexpr ( Variant == 1 )
        {
            const Scalar tau = Kokkos::abs( w.b0 - w.b1 );
            a0 *= 1.0 + tau / ( w.b0 + eps );
            a1 *= 1.0 + tau / ( w.b1 + eps );
        }
        else if constexpr ( Variant == 2 )
        {
            const Scalar d2nd = s[0] - 2.0 * s[1] + s[2];
            const Scalar d1st = s[0] - s[2];
            const Scalar bs =
                ( 13.0 / 12.0 ) * d2nd * d2nd + 0.25 * d1st * d1st;
            const Scalar tau = Kokkos::abs( 0.5 * ( w.b0 + w.b1 ) - bs );
            a0 *= 1.0 + tau / ( w.b0 + eps );
            a1 *= 1.0 + tau / ( w.b1 + eps );
        }
        else
        {
            const Scalar d2nd = s[0] - 2.0 * s[1] + s[2];
            const Scalar d1st = s[0] - s[2];
            const Scalar bs = ( 1.0 / 12.0 ) * d2nd * d2nd + 0.25 * d1st * d1st;
            const Scalar tau = Kokkos::abs( 0.5 * ( w.b0 + w.b1 ) - bs );
            a0 *= 1.0 + ( tau + eps ) / ( w.b0 + eps ) +
                  ( w.b0 + eps ) / ( tau + eps );
            a1 *= 1.0 + ( tau + eps ) / ( w.b1 + eps ) +
                  ( w.b1 + eps ) / ( tau + eps );
        }

        const Scalar inv_sum = 1.0 / ( a0 + a1 );
        return inv_sum * ( a0 * w.p0 + a1 * w.p1 );
    }
};

//! Classical Jiang-Shu third-order WENO.
using Weno3JS = Weno3Extra<0>;
//! N-type third-order WENO with the whole-stencil smoothness indicator.
using Weno3N = Weno3Extra<2>;
//! FP-type third-order WENO with the reciprocal penalty term.
using Weno3FP = Weno3Extra<3>;

} // namespace hydro
} // namespace heliosk

#endif // end HELIOSK_HYDRO_RECONSTRUCTION_WENO3_HPP

#ifndef HELIOSK_HYDRO_RECONSTRUCTION_WENO9_HPP
#define HELIOSK_HYDRO_RECONSTRUCTION_WENO9_HPP

#include "reconstruction.hpp"

namespace heliosk
{
namespace hydro
{

//---------------------------------------------------------------------------//
/*!
  \file weno9.hpp
  \brief Ninth-order WENO-JS reconstruction.

  Nine-point stencil with five five-point substencils. beta_k is the
  Jiang-Shu smoothness indicator (large quintic quadratic form) and P_k
  the quartic face interpolation of substencil k, with classical weights

      alpha_k = d_k / (beta_k^2 + eps),
      d = {1/126, 10/63, 10/21, 20/63, 5/126}

  The mirrored right stencil reuses identical coefficient formulas, so a
  single one-sided procedure reconstructs both face states.
*/
struct Weno9JS final : Interpolator<Weno9JS>
{
    static constexpr int S = 9;
    static constexpr Scalar eps = 1.0e-30;

    KOKKOS_INLINE_FUNCTION static constexpr int stencilSize_impl() noexcept
    {
        return S;
    }

    KOKKOS_INLINE_FUNCTION static constexpr std::array<int, S>
    offsetsL_impl() noexcept
    {
        return { -5, -4, -3, -2, -1, 0, +1, +2, +3 };
    }

    KOKKOS_INLINE_FUNCTION static constexpr std::array<int, S>
    offsetsR_impl() noexcept
    {
        return { +4, +3, +2, +1, 0, -1, -2, -3, -4 };
    }

    KOKKOS_INLINE_FUNCTION static constexpr int requiredNumGhost_impl() noexcept
    {
        return 5;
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
        const Scalar b0 =
            s[0] * ( 22658.0 * s[0] - 208501.0 * s[1] + 364863.0 * s[2] -
                     288007.0 * s[3] + 86329.0 * s[4] ) +
            s[1] * ( 482963.0 * s[1] - 1704396.0 * s[2] + 1358458.0 * s[3] -
                     411487.0 * s[4] ) +
            s[2] * ( 1521393.0 * s[2] - 2462076.0 * s[3] + 758823.0 * s[4] ) +
            s[3] * ( 1020563.0 * s[3] - 649501.0 * s[4] ) +
            107918.0 * s[4] * s[4];

        const Scalar b1 =
            s[1] * ( 6908.0 * s[1] - 60871.0 * s[2] + 99213.0 * s[3] -
                     70237.0 * s[4] + 18079.0 * s[5] ) +
            s[2] * ( 138563.0 * s[2] - 464976.0 * s[3] + 337018.0 * s[4] -
                     88297.0 * s[5] ) +
            s[3] * ( 406293.0 * s[3] - 611976.0 * s[4] + 165153.0 * s[5] ) +
            s[4] * ( 242723.0 * s[4] - 140251.0 * s[5] ) +
            22658.0 * s[5] * s[5];

        const Scalar b2 =
            s[2] * ( 6908.0 * s[2] - 51001.0 * s[3] + 67923.0 * s[4] -
                     38947.0 * s[5] + 8209.0 * s[6] ) +
            s[3] * ( 104963.0 * s[3] - 299076.0 * s[4] + 179098.0 * s[5] -
                     38947.0 * s[6] ) +
            s[4] * ( 231153.0 * s[4] - 299076.0 * s[5] + 67923.0 * s[6] ) +
            s[5] * ( 104963.0 * s[5] - 51001.0 * s[6] ) + 6908.0 * s[6] * s[6];

        const Scalar b3 =
            s[3] * ( 22658.0 * s[3] - 140251.0 * s[4] + 165153.0 * s[5] -
                     88297.0 * s[6] + 18079.0 * s[7] ) +
            s[4] * ( 242723.0 * s[4] - 611976.0 * s[5] + 337018.0 * s[6] -
                     70237.0 * s[7] ) +
            s[5] * ( 406293.0 * s[5] - 464976.0 * s[6] + 99213.0 * s[7] ) +
            s[6] * ( 138563.0 * s[6] - 60871.0 * s[7] ) + 6908.0 * s[7] * s[7];

        const Scalar b4 =
            s[4] * ( 107918.0 * s[4] - 649501.0 * s[5] + 758823.0 * s[6] -
                     411487.0 * s[7] + 86329.0 * s[8] ) +
            s[5] * ( 1020563.0 * s[5] - 2462076.0 * s[6] + 1358458.0 * s[7] -
                     288007.0 * s[8] ) +
            s[6] * ( 1521393.0 * s[6] - 1704396.0 * s[7] + 364863.0 * s[8] ) +
            s[7] * ( 482963.0 * s[7] - 208501.0 * s[8] ) +
            22658.0 * s[8] * s[8];

        const Scalar a0 = ( 1.0 / 126.0 ) / ( b0 * b0 + eps );
        const Scalar a1 = ( 10.0 / 63.0 ) / ( b1 * b1 + eps );
        const Scalar a2 = ( 10.0 / 21.0 ) / ( b2 * b2 + eps );
        const Scalar a3 = ( 20.0 / 63.0 ) / ( b3 * b3 + eps );
        const Scalar a4 = ( 5.0 / 126.0 ) / ( b4 * b4 + eps );

        const Scalar p0 = 0.2 * s[0] - 1.05 * s[1] + ( 137.0 / 60.0 ) * s[2] -
                          ( 163.0 / 60.0 ) * s[3] + ( 137.0 / 60.0 ) * s[4];
        const Scalar p1 = -0.05 * s[1] + ( 17.0 / 60.0 ) * s[2] -
                          ( 43.0 / 60.0 ) * s[3] + ( 77.0 / 60.0 ) * s[4] +
                          0.2 * s[5];
        const Scalar p2 = ( 1.0 / 30.0 ) * s[2] - ( 13.0 / 60.0 ) * s[3] +
                          ( 47.0 / 60.0 ) * s[4] + 0.45 * s[5] - 0.05 * s[6];
        const Scalar p3 = -0.05 * s[3] + 0.45 * s[4] + ( 47.0 / 60.0 ) * s[5] -
                          ( 13.0 / 60.0 ) * s[6] + ( 1.0 / 30.0 ) * s[7];
        const Scalar p4 = 0.2 * s[4] + ( 77.0 / 60.0 ) * s[5] -
                          ( 43.0 / 60.0 ) * s[6] + ( 17.0 / 60.0 ) * s[7] -
                          0.05 * s[8];

        const Scalar inv_sum = 1.0 / ( a0 + a1 + a2 + a3 + a4 );
        return inv_sum * ( a0 * p0 + a1 * p1 + a2 * p2 + a3 * p3 + a4 * p4 );
    }
};

} // namespace hydro
} // namespace heliosk

#endif // end HELIOSK_HYDRO_RECONSTRUCTION_WENO9_HPP

#ifndef HELIOSK_RIEMANN_WAVESPEED_ROE_AVERAGE_HPP
#define HELIOSK_RIEMANN_WAVESPEED_ROE_AVERAGE_HPP

#include "types.hpp"
#include "../../../model/model.hpp"

namespace heliosk
{
namespace riemann
{

//---------------------------------------------------------------------------//
/*!
  \file roe_average.hpp
  \brief Toro wave-speed estimate with sqrt-rho (Roe-type) averages.

  u_bar and d_bar are density-weighted means of velocity and sound speed;
  SL/SR enclose both the mean fan and the incident acoustic waves. Only
  density, normal velocity and sound speed enter, so the estimate serves
  any model whose sound-speed strategy closes the acoustic speed.
*/
template <class M, class S>
struct RoeAverage
{
    using ModelType = M;
    using SoundSpeedType = S;
    using Params = typename M::Params;

    KOKKOS_INLINE_FUNCTION static void
    estimate( const Scalar* PL, const Scalar* PR, int dir, Scalar& SL,
              Scalar& SR, const Params& params ) noexcept
    {
        const Scalar rhoL = M::getDensity( PL );
        const Scalar rhoR = M::getDensity( PR );
        const Scalar uL = PL[M::PIdx::u + dir];
        const Scalar uR = PR[M::PIdx::u + dir];
        const Scalar aL = S::evaluate( PL, params );
        const Scalar aR = S::evaluate( PR, params );

        const Scalar sqL = Kokkos::sqrt( rhoL );
        const Scalar sqR = Kokkos::sqrt( rhoR );
        const Scalar inv_sum = Scalar( 1.0 ) / ( sqL + sqR );
        const Scalar u_bar = ( sqL * uL + sqR * uR ) * inv_sum;
        const Scalar eta2 = Scalar( 0.5 ) * sqL * sqR * inv_sum * inv_sum;
        const Scalar d_bar = Kokkos::sqrt(
            ( sqL * aL * aL + sqR * aR * aR ) * inv_sum +
            eta2 * ( uR - uL ) * ( uR - uL ) );

        SL = Kokkos::min( u_bar - d_bar, uL - aL );
        SR = Kokkos::max( u_bar + d_bar, uR + aR );
    }
};

} // namespace riemann
} // namespace heliosk

#endif // end HELIOSK_RIEMANN_WAVESPEED_ROE_AVERAGE_HPP

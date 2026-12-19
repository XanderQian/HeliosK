//---------------------------------------------------------------------------//
/*!
  \file pvrs.hpp
  \brief Primitive-variable Riemann solver wave-speed estimate.

  Linear acoustic matching with impedance Z = rho_bar c_bar gives star
  pressure and velocity; star-region sound speeds then bound the fan.
  Builds star-state densities in place and therefore needs a scalar
  density primitive.
*/
#ifndef HELIOSK_HYDRO_RIEMANN_WAVE_SPEED_PVRS_HPP
#define HELIOSK_HYDRO_RIEMANN_WAVE_SPEED_PVRS_HPP

#include <Kokkos_Core.hpp>

#include "hydro/acoustics/sound_speed.hpp"
#include "math/precision.hpp"

namespace heliosk
{
namespace riemann
{

template <class M, class S>
    requires hydro::SoundSpeedClosure<S, M> &&
             requires { M::PrimitiveIndex::rho; }
struct PVRS
{
    using ModelType = M;
    using SoundSpeedType = S;
    using Params = typename M::Params;

    KOKKOS_INLINE_FUNCTION static void estimate( const Scalar* PL,
                                                 const Scalar* PR, int dir,
                                                 Scalar& SL, Scalar& SR,
                                                 const Params& params ) noexcept
    {
        using PrimitiveIndex = typename M::PrimitiveIndex;
        const Scalar rhoL = PL[PrimitiveIndex::rho],
                     rhoR = PR[PrimitiveIndex::rho];
        const Scalar pL = PL[PrimitiveIndex::p], pR = PR[PrimitiveIndex::p];
        const Scalar vnL = PL[PrimitiveIndex::u + dir],
                     vnR = PR[PrimitiveIndex::u + dir];
        const Scalar aL = S::evaluate( PL, params );
        const Scalar aR = S::evaluate( PR, params );
        const Scalar a_ave = 0.5 * ( aL + aR );
        const Scalar rho_ave = 0.5 * ( rhoL + rhoR );

        // p* = (pL+pR)/2 - (uR-uL) Z/2, u* = (uL+uR)/2 - (pR-pL)/(2Z).
        // The floor keeps the star-state acoustic square positive.
        const Scalar p_star = Kokkos::max(
            Scalar( 1.e-12 ),
            0.5 * ( pL + pR ) - 0.5 * ( vnR - vnL ) * rho_ave * a_ave );
        const Scalar u_star =
            0.5 * ( vnL + vnR ) - 0.5 * ( pR - pL ) / ( rho_ave * a_ave );

        // rho*_L = rhoL + (uL-u*) rho_bar/c_bar and mirrored on the right.
        const Scalar rho_star_L = Kokkos::max(
            Scalar( 1.e-12 ), rhoL + ( vnL - u_star ) * rho_ave / a_ave );
        const Scalar rho_star_R = Kokkos::max(
            Scalar( 1.e-12 ), rhoR - ( vnR - u_star ) * rho_ave / a_ave );

        Scalar starL[M::nprim()], starR[M::nprim()];
        for ( int n = 0; n < M::nprim(); ++n )
        {
            starL[n] = PL[n];
            starR[n] = PR[n];
        }
        starL[PrimitiveIndex::rho] = rho_star_L;
        starR[PrimitiveIndex::rho] = rho_star_R;
        starL[PrimitiveIndex::p] = starR[PrimitiveIndex::p] = p_star;
        const Scalar a_star_L = S::evaluate( starL, params );
        const Scalar a_star_R = S::evaluate( starR, params );

        // Enclose the incident and the estimated star acoustic waves.
        SL = Kokkos::min( vnL - aL, u_star - a_star_L );
        SR = Kokkos::max( vnR + aR, u_star + a_star_R );
    }
};

} // namespace riemann
} // namespace heliosk

#endif // end HELIOSK_HYDRO_RIEMANN_WAVE_SPEED_PVRS_HPP

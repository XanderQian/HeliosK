#ifndef HELIOSK_RIEMANN_WAVESPEED_PVRS_HPP
#define HELIOSK_RIEMANN_WAVESPEED_PVRS_HPP

#include "types.hpp"
#include "../../../model/model.hpp"

namespace heliosk
{
namespace riemann
{

//---------------------------------------------------------------------------//
/*!
  \file pvrs.hpp
  \brief Primitive-variable Riemann solver wave-speed estimate.

  Linear acoustic matching with impedance Z = rho_bar c_bar gives star
  pressure and velocity; star-region sound speeds then bound the fan.
  Builds star-state densities in place and therefore needs a scalar
  density primitive.
*/
template <class M, class S>
    requires requires { M::PIdx::rho; }
struct PVRS
{
    using ModelType = M;
    using SoundSpeedType = S;
    using Params = typename M::Params;

    KOKKOS_INLINE_FUNCTION static void
    estimate( const Scalar* PL, const Scalar* PR, int dir, Scalar& SL,
              Scalar& SR, const Params& params ) noexcept
    {
        using PIdx = typename M::PIdx;
        const Scalar rhoL = PL[PIdx::rho], rhoR = PR[PIdx::rho];
        const Scalar pL = PL[PIdx::p], pR = PR[PIdx::p];
        const Scalar vnL = PL[PIdx::u + dir], vnR = PR[PIdx::u + dir];
        const Scalar aL = S::evaluate( PL, params );
        const Scalar aR = S::evaluate( PR, params );
        const Scalar a_ave = 0.5 * ( aL + aR );
        const Scalar rho_ave = 0.5 * ( rhoL + rhoR );

        // p* = (pL+pR)/2 - (uR-uL) Z/2, u* = (uL+uR)/2 - (pR-pL)/(2Z).
        // The floor keeps the star-state acoustic square positive.
        const Scalar p_star =
            Kokkos::max( Scalar( 1.e-12 ), 0.5 * ( pL + pR ) -
                                               0.5 * ( vnR - vnL ) * rho_ave *
                                                   a_ave );
        const Scalar u_star = 0.5 * ( vnL + vnR ) -
                              0.5 * ( pR - pL ) / ( rho_ave * a_ave );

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
        starL[PIdx::rho] = rho_star_L;
        starR[PIdx::rho] = rho_star_R;
        starL[PIdx::p] = starR[PIdx::p] = p_star;
        const Scalar a_star_L = S::evaluate( starL, params );
        const Scalar a_star_R = S::evaluate( starR, params );

        // Enclose the incident and the estimated star acoustic waves.
        SL = Kokkos::min( vnL - aL, u_star - a_star_L );
        SR = Kokkos::max( vnR + aR, u_star + a_star_R );
    }
};

} // namespace riemann
} // namespace heliosk

#endif // end HELIOSK_RIEMANN_WAVESPEED_PVRS_HPP

#ifndef HELIOSK_RIEMANN_HLLE_HPP
#define HELIOSK_RIEMANN_HLLE_HPP

#include <Kokkos_Core.hpp>

#include "../../model/model.hpp"
#include "lowmach.hpp"
#include "riemann.hpp"
#include "types.hpp"
#include "wavespeed/wavespeed.hpp"

namespace heliosk
{
namespace riemann
{

//---------------------------------------------------------------------------//
/*!
  \file hlle.hpp
  \brief HLLE Riemann solver.

  As HLL, with a fan-width floor regularizing nearly coincident waves and
  the face velocity taken as the in-fan weighted mean
  u_face = (SR uL - SL uR) / (SR - SL).

  The optional LowMach policy scales the dissipative jump term by its
  Mach-dependent factor phi, leaving the central weighted flux and the
  face velocity unchanged.
*/
template <model::PhysicalModel Model, class Wave, class LowMach = LowMachOff>
    requires WaveSpeedEstimate<Wave, Model>
struct HLLE final : Riemann<HLLE<Model, Wave, LowMach>>
{
    using ModelType = Model;
    using Params = typename Model::Params;
    using WaveSpeedType = Wave;

    KOKKOS_INLINE_FUNCTION static void impl( const Params& params,
                                             const Scalar* PL, const Scalar* PR,
                                             int dir, Scalar* F ) noexcept
    {
        Scalar un;
        impl( params, PL, PR, dir, F, un );
    }

    KOKKOS_INLINE_FUNCTION static void impl( const Params& params,
                                             const Scalar* PL, const Scalar* PR,
                                             int dir, Scalar* F,
                                             Scalar& un_face ) noexcept
    {
        constexpr int ncons = Model::ncons();
        Scalar UL[ncons], UR[ncons], FL[ncons], FR[ncons];
        Model::primToCons( PL, UL, params );
        Model::primToCons( PR, UR, params );
        Model::fluxFromPrim( PL, dir, FL, params );
        Model::fluxFromPrim( PR, dir, FR, params );
        Scalar SL, SR;
        Wave::estimate( PL, PR, dir, SL, SR, params );
        const Scalar vnL = PL[Model::PIdx::u + dir];
        const Scalar vnR = PR[Model::PIdx::u + dir];
        if ( SL >= 0.0 )
        {
            un_face = vnL;
            for ( int m = 0; m < ncons; ++m )
                F[m] = FL[m];
            return;
        }
        if ( SR <= 0.0 )
        {
            un_face = vnR;
            for ( int m = 0; m < ncons; ++m )
                F[m] = FR[m];
            return;
        }
        const Scalar denom = SR - SL;
        const Scalar inv =
            1.0 / ( Kokkos::fabs( denom ) > 1.e-14 ? denom : 1.e-14 );
        const Scalar phi =
            LowMach::template scaling<typename Wave::SoundSpeedType, Model>(
                PL, PR, dir, params );
        for ( int m = 0; m < ncons; ++m )
            F[m] = ( SR * FL[m] - SL * FR[m] +
                     phi * SL * SR * ( UR[m] - UL[m] ) ) *
                   inv;
        un_face = ( SR * vnL - SL * vnR ) * inv;
    }
};

} // namespace riemann
} // namespace heliosk

#endif // end HELIOSK_RIEMANN_HLLE_HPP

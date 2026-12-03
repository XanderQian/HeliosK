#ifndef HELIOSK_RIEMANN_HLL_HPP
#define HELIOSK_RIEMANN_HLL_HPP

#include "types.hpp"
#include "../../model/model.hpp"
#include "riemann.hpp"
#include "wavespeed/wavespeed.hpp"

namespace heliosk
{
namespace riemann
{

//---------------------------------------------------------------------------//
/*!
  \file hll.hpp
  \brief HLL two-wave Riemann solver.

  Integrating conservation over the two-wave fan gives
  F_HLL = (SR FL - SL FR + SL SR (UR-UL)) / (SR-SL), with pure upwinding
  outside the fan.
*/
template <model::PhysicalModel Model, class Wave>
    requires WaveSpeedEstimate<Wave, Model>
struct HLL final : Riemann<HLL<Model, Wave>>
{
    using ModelType = Model;
    using Params = typename Model::Params;
    using WaveSpeedType = Wave;

    KOKKOS_INLINE_FUNCTION static void
    impl( const Params& params, const Scalar* PL, const Scalar* PR, int dir,
          Scalar* F ) noexcept
    {
        Scalar un;
        impl( params, PL, PR, dir, F, un );
    }

    KOKKOS_INLINE_FUNCTION static void
    impl( const Params& params, const Scalar* PL, const Scalar* PR, int dir,
          Scalar* F, Scalar& un_face ) noexcept
    {
        constexpr int ncons = Model::ncons();
        Scalar qL[ncons], qR[ncons], FL[ncons], FR[ncons];
        Model::primToCons( PL, qL, params );
        Model::primToCons( PR, qR, params );
        Model::fluxFromPrim( PL, dir, FL, params );
        Model::fluxFromPrim( PR, dir, FR, params );
        Scalar SL, SR;
        Wave::estimate( PL, PR, dir, SL, SR, params );
        const Scalar vnL = PL[Model::PIdx::u + dir];
        const Scalar vnR = PR[Model::PIdx::u + dir];
        un_face = 0.5 * ( vnL + vnR );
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
        const Scalar inv = 1.0 / ( SR - SL );
        for ( int m = 0; m < ncons; ++m )
            F[m] = ( SR * FL[m] - SL * FR[m] + SR * SL * ( qR[m] - qL[m] ) ) *
                   inv;
    }
};

} // namespace riemann
} // namespace heliosk

#endif // end HELIOSK_RIEMANN_HLL_HPP

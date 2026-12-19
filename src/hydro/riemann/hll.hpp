//---------------------------------------------------------------------------//
/*! \file hll.hpp
    \brief HLL and HLLE two-wave Riemann fluxes.

    Inside the wave fan the HLL flux is
    F = (SR FL - SL FR + phi SL SR (UR - UL)) / (SR - SL).
    The optional low-Mach factor phi scales the dissipative jump only.
    HLLE bounds the fan width and uses the wave-weighted normal velocity.
*/
#ifndef HELIOSK_HYDRO_RIEMANN_HLL_HPP
#define HELIOSK_HYDRO_RIEMANN_HLL_HPP

#include <Kokkos_Core.hpp>

#include "hydro/riemann/low_mach.hpp"
#include "hydro/riemann/riemann_solver.hpp"
#include "hydro/riemann/wave_speed/signal_speeds.hpp"

namespace heliosk
{
namespace riemann
{

//---------------------------------------------------------------------------//
template <model::PhysicalModel Model, class Wave, class LowMach, bool Einfeldt>
    requires WaveSpeedEstimate<Wave, Model>
struct TwoWaveFlux final
{
    using ModelType = Model;
    using Params = typename Model::Params;
    using WaveSpeedType = Wave;

    KOKKOS_INLINE_FUNCTION static void solve( const Params& params,
                                              const Scalar* left,
                                              const Scalar* right, int dir,
                                              Scalar* flux ) noexcept
    {
        Scalar normal_velocity;
        solve( params, left, right, dir, flux, normal_velocity );
    }

    KOKKOS_INLINE_FUNCTION static void
    solve( const Params& params, const Scalar* left, const Scalar* right,
           int dir, Scalar* flux, Scalar& normal_velocity ) noexcept
    {
        Scalar speed_left, speed_right;
        Wave::estimate( left, right, dir, speed_left, speed_right, params );
        const Scalar u_left = left[Model::PrimitiveIndex::u + dir];
        const Scalar u_right = right[Model::PrimitiveIndex::u + dir];
        if ( speed_left >= 0.0 || speed_right <= 0.0 )
        {
            const bool from_left = speed_left >= 0.0;
            normal_velocity = from_left ? u_left : u_right;
            Model::fluxFromPrim( from_left ? left : right, dir, flux, params );
            return;
        }

        constexpr int ncons = Model::ncons();
        Scalar state_left[ncons], state_right[ncons];
        Scalar flux_left[ncons], flux_right[ncons];
        Model::primToCons( left, state_left, params );
        Model::primToCons( right, state_right, params );
        Model::fluxFromPrim( left, dir, flux_left, params );
        Model::fluxFromPrim( right, dir, flux_right, params );

        const Scalar width = speed_right - speed_left;
        const Scalar phi =
            LowMach::template scaling<typename Wave::SoundSpeedType, Model>(
                left, right, dir, params );
        Scalar inverse_width, dissipation;
        if constexpr ( Einfeldt )
        {
            inverse_width =
                1.0 / ( Kokkos::fabs( width ) > 1.e-14 ? width : 1.e-14 );
            dissipation = phi * speed_left * speed_right;
            normal_velocity =
                ( speed_right * u_left - speed_left * u_right ) * inverse_width;
        }
        else
        {
            inverse_width = 1.0 / width;
            dissipation = phi * speed_right * speed_left;
            normal_velocity = 0.5 * ( u_left + u_right );
        }
        for ( int m = 0; m < ncons; ++m )
            flux[m] =
                ( speed_right * flux_left[m] - speed_left * flux_right[m] +
                  dissipation * ( state_right[m] - state_left[m] ) ) *
                inverse_width;
    }
};

template <class Model, class Wave, class LowMach = LowMachOff>
using HLL = TwoWaveFlux<Model, Wave, LowMach, false>;

template <class Model, class Wave, class LowMach = LowMachOff>
using HLLE = TwoWaveFlux<Model, Wave, LowMach, true>;

} // namespace riemann
} // namespace heliosk

#endif // end HELIOSK_HYDRO_RIEMANN_HLL_HPP

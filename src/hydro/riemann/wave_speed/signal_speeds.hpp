//---------------------------------------------------------------------------//
/*!
  \file signal_speeds.hpp
  \brief Wave-speed estimate contract.

  A wave-speed estimate bounds the signal speeds of the Riemann fan:
  given primitive left/right states it produces SL and SR enclosing the
  slowest and fastest waves. Estimates are compile-time strategies of the
  Riemann solvers; each is templated on the model M and a sound-speed
  strategy S.
*/
#ifndef HELIOSK_HYDRO_RIEMANN_WAVE_SPEED_SIGNAL_SPEEDS_HPP
#define HELIOSK_HYDRO_RIEMANN_WAVE_SPEED_SIGNAL_SPEEDS_HPP

#include <concepts>

#include "hydro/acoustics/sound_speed.hpp"
#include "math/precision.hpp"

namespace heliosk
{
namespace riemann
{

template <class W, class M>
concept WaveSpeedEstimate =
    hydro::SoundSpeedClosure<typename W::SoundSpeedType, M> &&
    std::same_as<typename W::ModelType, M> &&
    std::same_as<typename W::Params, typename M::Params> &&
    requires( const Scalar* P, int dir, Scalar& SL, Scalar& SR,
              const typename M::Params& params ) {
        { W::estimate( P, P, dir, SL, SR, params ) } -> std::same_as<void>;
    };

} // namespace riemann
} // namespace heliosk

#endif // end HELIOSK_HYDRO_RIEMANN_WAVE_SPEED_SIGNAL_SPEEDS_HPP

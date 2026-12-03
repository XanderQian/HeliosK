#ifndef HELIOSK_RIEMANN_WAVESPEED_WAVESPEED_HPP
#define HELIOSK_RIEMANN_WAVESPEED_WAVESPEED_HPP

#include <concepts>
#include <type_traits>

#include "types.hpp"
#include "../../../model/model.hpp"

namespace heliosk
{
namespace riemann
{

//---------------------------------------------------------------------------//
/*!
  \file wavespeed.hpp
  \brief Wave-speed estimate contract.

  A wave-speed estimate bounds the signal speeds of the Riemann fan:
  given primitive left/right states it produces SL and SR enclosing the
  slowest and fastest waves. Estimates are compile-time strategies of the
  Riemann solvers; each is templated on the model M and a sound-speed
  strategy S.
*/
template <class W, class M>
concept WaveSpeedEstimate =
    model::PhysicalModel<M> && std::same_as<typename W::ModelType, M> &&
    std::same_as<typename W::Params, typename M::Params> &&
    requires( const Scalar* P, int dir, Scalar& SL, Scalar& SR,
              const typename M::Params& params ) {
        { W::estimate( P, P, dir, SL, SR, params ) } -> std::same_as<void>;
    };

} // namespace riemann
} // namespace heliosk

#endif // end HELIOSK_RIEMANN_WAVESPEED_WAVESPEED_HPP

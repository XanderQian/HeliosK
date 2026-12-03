#ifndef HELIOSK_HYDRO_SOUNDSPEED_SOUNDSPEED_HPP
#define HELIOSK_HYDRO_SOUNDSPEED_SOUNDSPEED_HPP

#include <Kokkos_Core.hpp>

#include "types.hpp"

namespace heliosk
{
namespace hydro
{

//---------------------------------------------------------------------------//
/*!
  \file soundspeed.hpp
  \brief CRTP base for sound-speed strategies.

  Sound-speed strategies dispatch on the physical model type M. The model
  supplies the primitive-state layout (PIdx), density access, and the EOS;
  the strategy supplies the acoustic closure

      c = evaluate( P, params )

  for a primitive state P. This is the acoustic speed of the hyperbolic
  system, consumed by Riemann solvers and the CFL time-step constraint -
  it is numerics-facing physics, hence its home in hydro rather than in
  the model module itself.
*/
template <class Derived, class M>
class SoundSpeed
{
  public:
    //! Model type whose state layout and EOS are used.
    using model_type = M;

    //! Sound speed of a primitive state.
    KOKKOS_INLINE_FUNCTION static Scalar
    evaluate( const Scalar* P, const typename M::Params& params ) noexcept
    {
        return Derived::evaluate_impl( P, params );
    }
};

} // namespace hydro
} // namespace heliosk

#endif // end HELIOSK_HYDRO_SOUNDSPEED_SOUNDSPEED_HPP

#ifndef HELIOSK_HYDRO_SOUNDSPEED_ADIABATIC_HPP
#define HELIOSK_HYDRO_SOUNDSPEED_ADIABATIC_HPP

#include <cmath>

#include <Kokkos_Core.hpp>

#include "soundspeed.hpp"
#include "types.hpp"

namespace heliosk
{
namespace hydro
{

//---------------------------------------------------------------------------//
/*!
  \file adiabatic.hpp
  \brief Adiabatic sound speed of a single-phase gas.

  c^2 = (dp/d rho)_s, evaluated by the model EOS. The state enters through
  the primitive array: rho = getDensity( P ), p = P[PIdx::p].
*/
template <class M>
class Adiabatic : public SoundSpeed<Adiabatic<M>, M>
{
  public:
    KOKKOS_INLINE_FUNCTION static Scalar
    evaluate_impl( const Scalar* P, const typename M::Params& params ) noexcept
    {
        if constexpr ( requires { M::soundSpeedSquared( P, params ); } )
            return Kokkos::sqrt( M::soundSpeedSquared( P, params ) );
        else
            return Kokkos::sqrt( M::EOSType::soundSpeedSquared(
                M::getDensity( P ), P[M::PIdx::p], params ) );
    }
};

} // namespace hydro
} // namespace heliosk

#endif // end HELIOSK_HYDRO_SOUNDSPEED_ADIABATIC_HPP

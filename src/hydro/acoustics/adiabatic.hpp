//---------------------------------------------------------------------------//
/*!
  \file adiabatic.hpp
  \brief Adiabatic sound speed from the governing model or its gas EOS.

  A mixture supplies its own acoustic closure. For a single gas, use
  c^2 = (dp/d rho)_s directly from the equation of state.
*/
#ifndef HELIOSK_HYDRO_ACOUSTICS_ADIABATIC_HPP
#define HELIOSK_HYDRO_ACOUSTICS_ADIABATIC_HPP

#include <Kokkos_Core.hpp>

#include "hydro/acoustics/sound_speed.hpp"
#include "math/precision.hpp"

namespace heliosk
{
namespace hydro
{

template <class M>
struct Adiabatic
{
    KOKKOS_INLINE_FUNCTION static Scalar
    evaluate( const Scalar* primitive,
              const typename M::Params& params ) noexcept
    {
        if constexpr ( requires { M::soundSpeedSquared( primitive, params ); } )
            return Kokkos::sqrt( M::soundSpeedSquared( primitive, params ) );
        else
            return Kokkos::sqrt( M::EOSType::soundSpeedSquared(
                M::getDensity( primitive ), primitive[M::PrimitiveIndex::p],
                params ) );
    }
};

} // namespace hydro
} // namespace heliosk

#endif // end HELIOSK_HYDRO_ACOUSTICS_ADIABATIC_HPP

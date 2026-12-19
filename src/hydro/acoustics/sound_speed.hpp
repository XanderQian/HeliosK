//---------------------------------------------------------------------------//
/*! \file sound_speed.hpp
    \brief Acoustic closures for a model's primitive state.
*/
#ifndef HELIOSK_HYDRO_ACOUSTICS_SOUND_SPEED_HPP
#define HELIOSK_HYDRO_ACOUSTICS_SOUND_SPEED_HPP

#include <concepts>

#include "math/precision.hpp"
#include "model/conservation_laws.hpp"

namespace heliosk
{
namespace hydro
{

//! Sound speed used by a Riemann fan, a CFL bound or a Mach number.
template <class Closure, class Model>
concept SoundSpeedClosure =
    model::PhysicalModel<Model> &&
    requires( const Scalar* primitive, const typename Model::Params& params ) {
        { Closure::evaluate( primitive, params ) } -> std::same_as<Scalar>;
    };

} // namespace hydro
} // namespace heliosk

#endif // end HELIOSK_HYDRO_ACOUSTICS_SOUND_SPEED_HPP

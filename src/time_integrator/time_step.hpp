//---------------------------------------------------------------------------//
/*!
  \file time_step.hpp
  \brief Physical time increment for ordinary and recorded Runge-Kutta stages.
*/
#ifndef HELIOSK_TIME_INTEGRATOR_TIME_STEP_HPP
#define HELIOSK_TIME_INTEGRATOR_TIME_STEP_HPP

#include <Kokkos_Core.hpp>

#include "math/precision.hpp"

namespace heliosk
{
//! An ordinary step has a fixed duration. During graph replay all operators
//! read the same device scalar, including the flux limiter and cut cells.
class TimeStep
{
  public:
    KOKKOS_INLINE_FUNCTION TimeStep( Scalar dt )
        : _dt( dt )
    {
    }

    static TimeStep fromDevice( const Scalar* duration )
    {
        TimeStep step( 0 );
        step._duration = duration;
        return step;
    }

    //! An explicit zero skips the limiter. A recorded step is selected
    //! later, before the graph admits the first stage.
    bool needsFluxLimit() const noexcept { return _duration || _dt > 0; }

    KOKKOS_INLINE_FUNCTION operator Scalar() const noexcept
    {
        KOKKOS_IF_ON_HOST( ( KOKKOS_ASSERT( !_duration ); ) )
        KOKKOS_IF_ON_DEVICE( ( if ( _duration ) return *_duration; ) )
        return _dt;
    }

  private:
    Scalar _dt;
    const Scalar* _duration = nullptr;
};
} // namespace heliosk

#endif // end HELIOSK_TIME_INTEGRATOR_TIME_STEP_HPP

#ifndef HELIOSK_LASER_ABLATION_PRESSURE_HPP
#define HELIOSK_LASER_ABLATION_PRESSURE_HPP

//---------------------------------------------------------------------------//
/*!
  \file ablation_pressure.hpp
  \brief Empirical recoil from absorbed surface irradiance in SI units.
*/
#include <algorithm>
#include <cmath>
#include <vector>

#include "laser/laser_source.hpp"

namespace heliosk
{
namespace laser
{
//---------------------------------------------------------------------------//
/*!
  \brief Effective pressure law for a frozen, opaque liquid surface.

  The coefficient pair must describe the actual target and pulse regime.
  The reflected part of the light is excluded from the absorbed irradiance.
*/
struct AblationPressure
{
    Scalar reference_intensity = 0; //! Absorbed irradiance in W/m^2.
    Scalar reference_pressure = 0;  //! Recoil pressure in Pa.
    Scalar exponent = 1;
    std::array<Scalar, 3> impulse_axis{ 0, 0, 1 };
    std::vector<AzimuthalMode> impulse_modes;

    Scalar operator()( Scalar absorbed_intensity ) const
    {
        return reference_pressure *
               std::pow( absorbed_intensity / reference_intensity, exponent );
    }
};

//---------------------------------------------------------------------------//
/*!
  \brief Time intervals for integration of overlapping pulses.

  Partition at every discontinuity and power knot. For a nonlinear response
  resolve the Gaussian core as well, even for pulses with very long tails.
  Each interval uses the exact mean optical power before applying the law.
*/
inline std::vector<Scalar> pulseTimes( const std::vector<Pulse>& pulses,
                                       Scalar exponent )
{
    std::vector<Scalar> times;
    for ( const auto& pulse : pulses )
    {
        if ( pulse.type == "piecewise_linear" )
        {
            for ( std::size_t i = 1; i < pulse.points.size(); ++i )
            {
                const Scalar a = pulse.points[i - 1][0], b = pulse.points[i][0];
                const int n = exponent == 1 ? 1 : 128;
                for ( int j = 0; j < n; ++j )
                    times.push_back( a + ( b - a ) * j / n );
            }
            times.push_back( pulse.points.back()[0] );
        }
        else
        {
            times.push_back( pulse.start );
            times.push_back( pulse.end );
            if ( pulse.type == "gaussian" && exponent != 1 )
                for ( int j = -192; j <= 192; ++j )
                {
                    const Scalar t = pulse.center + j * pulse.sigma / 16;
                    if ( t > pulse.start && t < pulse.end )
                        times.push_back( t );
                }
        }
    }
    std::sort( times.begin(), times.end() );
    times.erase( std::unique( times.begin(), times.end() ), times.end() );
    return times;
}

} // namespace laser
} // namespace heliosk
#endif // end HELIOSK_LASER_ABLATION_PRESSURE_HPP

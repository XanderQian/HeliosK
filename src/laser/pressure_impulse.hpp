//---------------------------------------------------------------------------//
/*!
  \file pressure_impulse.hpp
  \brief One-way laser loading of a spherical tin drop before VOF evolution.
*/
#ifndef HELIOSK_LASER_PRESSURE_IMPULSE_HPP
#define HELIOSK_LASER_PRESSURE_IMPULSE_HPP

#include <fstream>
#include <iomanip>
#include <limits>
#include <numeric>
#include <string>

#include "laser/ablation_pressure.hpp"
#include "laser/laser_source.hpp"
#include "laser/surface_absorption.hpp"
#include "vof/initial_condition.hpp"

namespace heliosk
{
namespace laser
{
//---------------------------------------------------------------------------//
//! Time integrals on equal-area surface elements, in J/m^2 and Pa s.
struct SurfaceLoad
{
    Scalar incident = 0;
    Scalar absorbed = 0;
    Scalar impulse = 0;
};

//---------------------------------------------------------------------------//
struct PressureImpulse
{
    vof::droplet::SurfaceImpulse field;
    std::vector<SurfaceLoad> surface;
    Scalar input = 0, missed = 0, absorbed = 0, reflected = 0;

    //! Write the optical balance and both the raw and truncated pressure.
    bool write( const std::string& directory,
                const SurfaceAbsorption& grid ) const
    {
        std::ofstream table( directory + "/laser_surface.csv" );
        table << std::setprecision( 17 )
              << "nx,ny,nz,incident_J_m2,absorbed_J_m2,impulse_Pa_s,projected_"
                 "Pa_s\n";
        for ( int i = 0; i < grid.size(); ++i )
        {
            const auto n = grid.normal( i );
            const auto& s = surface[i];
            table << n[0] << ',' << n[1] << ',' << n[2] << ',' << s.incident
                  << ',' << s.absorbed << ',' << s.impulse << ','
                  << field.value( n ) << '\n';
        }
        table.close();
        std::ofstream audit( directory + "/laser_balance.csv" );
        const auto u = field.translation();
        audit
            << std::setprecision( 17 )
            << "input_J,missed_J,absorbed_J,reflected_J,ux_m_s,uy_m_s,uz_m_s\n"
            << input << ',' << missed << ',' << absorbed << ',' << reflected
            << ',' << u[0] << ',' << u[1] << ',' << u[2] << '\n';
        audit.close();
        return table.good() && audit.good();
    }
};

//---------------------------------------------------------------------------//
/*!
  \brief Integrate recoil over the pulse on the frozen drop.

  Sum simultaneous beam intensities before the nonlinear pressure law.
  The projected surface impulse is used exactly once to construct a velocity
  potential. The dipole is reported separately in the centre-of-mass frame.
*/
inline PressureImpulse pressureImpulse( const LaserSource& laser,
                                        const SurfaceAbsorption& grid,
                                        const AblationPressure& pressure,
                                        const vof::InitialCondition& drop,
                                        Scalar density, const vof::Mesh& mesh,
                                        vof::MixtureState& state )
{
    const auto comm = mesh.globalGrid()->comm();
    const vof::Vector center{ drop.center[0], drop.center[1], drop.center[2] };
    const Scalar area = grid.solidAngle() * drop.radius * drop.radius;
    std::vector<LiquidFacet> facets;
    if ( grid.use_plic )
        facets = liquidFacets( mesh, state );
    PressureImpulse load;
    load.surface.resize( grid.size() );
    const auto times = pulseTimes( laser.pulses, pressure.exponent );
    std::vector<std::vector<Scalar>> fractions;
    std::vector<const Pulse*> pulses;
    for ( const auto& beam : laser.beams )
    {
        const auto p = std::find_if( laser.pulses.begin(), laser.pulses.end(),
                                     [&]( const auto& a )
                                     { return a.id == beam.pulse_id; } );
        if ( p == laser.pulses.end() )
            throw std::invalid_argument( "Missing pulse for laser beam" );
        pulses.push_back( &*p );
        fractions.push_back( traceSurface( comm, beam, laser.random_seed, grid,
                                           center, drop.radius, facets ) );
        const auto& weights = fractions.back();
        const Scalar energy = p->integral( times.front(), times.back() );
        load.input += energy;
        load.missed += weights.back() * energy;
        for ( int i = 0; i < grid.size(); ++i )
            load.surface[i].incident += energy * weights[i] / area;
    }
    for ( auto& s : load.surface )
    {
        s.absorbed = grid.absorptance * s.incident;
        load.absorbed += area * s.absorbed;
        load.reflected += area * ( s.incident - s.absorbed );
    }
    if ( !( load.input > 0 ) ||
         !( std::abs( load.input - load.missed - load.absorbed -
                      load.reflected ) <= 1.e-9 * load.input ) )
        throw std::runtime_error( "Surface laser energy balance failed" );

    std::vector<Scalar> absorbed_flux( grid.size() );
    for ( std::size_t t = 1; t < times.size(); ++t )
    {
        const Scalar dt = times[t] - times[t - 1];
        std::fill( absorbed_flux.begin(), absorbed_flux.end(), 0 );
        for ( std::size_t b = 0; b < pulses.size(); ++b )
        {
            const Scalar power =
                pulses[b]->integral( times[t - 1], times[t] ) / dt;
            if ( power == 0 )
                continue;
            const Scalar flux = grid.absorptance * power / area;
            for ( int i = 0; i < grid.size(); ++i )
                absorbed_flux[i] += flux * fractions[b][i];
        }
        for ( int i = 0; i < grid.size(); ++i )
            load.surface[i].impulse += dt * pressure( absorbed_flux[i] );
    }
    // Perturb the integrated recoil independently of the optical balance.
    // Equal-area patches make the sum proportional to the spherical mean.
    // Renormalize even for a clipped spot or several non-collinear beams.
    if ( !pressure.impulse_modes.empty() )
    {
        const TransverseFrame frame( pressure.impulse_axis );
        Scalar original = 0, modulated = 0;
        for ( int i = 0; i < grid.size(); ++i )
        {
            const auto n = grid.normal( i );
            Scalar x = 0, y = 0;
            for ( int d = 0; d < 3; ++d )
            {
                x += frame.first[d] * n[d];
                y += frame.second[d] * n[d];
            }
            auto& impulse = load.surface[i].impulse;
            original += impulse;
            if ( std::hypot( x, y ) >
                 8 * std::numeric_limits<Scalar>::epsilon() )
                impulse *= azimuthalFactor( pressure.impulse_modes, x, y );
            modulated += impulse;
        }
        if ( !std::isfinite( original ) || !std::isfinite( modulated ) ||
             ( original > 0 && !( modulated > 0 ) ) )
            throw std::runtime_error( "Invalid modulated surface impulse" );
        if ( original > 0 )
            for ( auto& s : load.surface )
                s.impulse *= original / modulated;
    }
    load.field =
        vof::droplet::SurfaceImpulse( drop.degree, drop.radius, density );
    // Integrate a constant patch using Gauss quadrature in cos(theta)
    // and phi. A centre sample alone aliases polar caps into high degrees.
    constexpr Scalar abscissa[4] = { 0.06943184420297371, 0.33000947820757187,
                                     0.6699905217924281, 0.9305681557970262 };
    constexpr Scalar weight[4] = { 0.17392742256872693, 0.32607257743127307,
                                   0.32607257743127307, 0.17392742256872693 };
    for ( int i = 0; i < grid.size(); ++i )
    {
        const Scalar integral = load.surface[i].impulse * grid.solidAngle();
        if ( integral == 0 )
            continue;
        for ( int j = 0; j < 4; ++j )
            for ( const Scalar phi :
                  { 0.2113248654051871, 0.7886751345948129 } )
                load.field.add( grid.normal( i, abscissa[j], phi ),
                                0.5 * integral * weight[j] );
    }
    return load;
}

} // namespace laser
} // namespace heliosk
#endif // end HELIOSK_LASER_PRESSURE_IMPULSE_HPP

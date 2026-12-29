//---------------------------------------------------------------------------//
/*!
  \file flow_cases.hpp
  \brief Runtime string-to-case dispatch for YAML-selected initial conditions.

  Each case supplies the initial state for a cell. Laser target parameters
  come from the simulation input in SI units.
*/
#ifndef HELIOSK_INITIAL_CONDITIONS_FLOW_CASES_HPP
#define HELIOSK_INITIAL_CONDITIONS_FLOW_CASES_HPP

#include <algorithm>
#include <array>
#include <cctype>
#include <stdexcept>
#include <string>
#include <string_view>

#include "initial_conditions/kelvin_helmholtz.hpp"
#include "initial_conditions/laser_droplet.hpp"
#include "initial_conditions/laser_plasma.hpp"
#include "initial_conditions/lid_driven_cavity.hpp"
#include "initial_conditions/mach3_flow.hpp"
#include "initial_conditions/riemann_2d.hpp"
#include "initial_conditions/sod_shock_tube.hpp"
#include "initial_conditions/taylor_green_vortex.hpp"
#include "initial_conditions/two_phase_droplet.hpp"

namespace heliosk
{
namespace initial_conditions
{
inline std::string normalizeCaseName( std::string_view raw )
{
    std::string out;
    out.reserve( raw.size() );
    for ( unsigned char ch : raw )
    {
        if ( ch == ' ' || ch == '\t' )
            continue;
        if ( ch == '-' )
            out.push_back( '_' );
        else
            out.push_back( static_cast<char>( std::tolower( ch ) ) );
    }
    if ( out == "kh" )
        return "kh_instability";
    if ( out == "riemann2d" )
        return "riemann_2d";
    if ( out == "mach3" || out == "supersonic_cylinder" )
        return "mach3_flow";
    if ( out == "cavity" || out == "ldc" )
        return "lid_driven_cavity";
    if ( out == "taylor_green" || out == "tgv" )
        return "taylor_green_vortex";
    return out;
}

inline bool isKnownCase( std::string_view name )
{
    static constexpr std::array<std::string_view, 10> cases = {
        "sod",
        "kh_instability",
        "riemann_2d",
        "mach3_flow",
        "lid_driven_cavity",
        "taylor_green_vortex",
        "laser_linear_ramp",
        "laser_ablation",
        "laser_droplet",
        "two_phase_droplet" };
    return std::ranges::find( cases, normalizeCaseName( name ) ) != cases.end();
}

template <class M, class MeshType, class FieldType>
void initializeCaseByName( std::string_view name, const MeshType& mesh,
                           FieldType& state, const typename M::Params& params,
                           const laser::LaserConfig& laser_cfg = {},
                           const TwoPhaseDropletConfig& two_phase_cfg = {} )
{
    const std::string key = normalizeCaseName( name );
    if constexpr ( model::ConservativeLevelSet<M> || model::SharpInterface<M> )
    {
        if ( key != "two_phase_droplet" )
            throw std::invalid_argument(
                "two_phase build requires case: two_phase_droplet" );
        initializeCase(
            mesh, state, params,
            TwoPhaseDroplet<M>{ two_phase_cfg, mesh.axisymmetric() } );
        return;
    }
    else if constexpr ( model::eos::Tabulated<typename M::EOSType> )
    {
        if ( key != "laser_droplet" || !laser_cfg.droplet.enabled )
            throw std::invalid_argument(
                "FEOS requires a laser_droplet target" );
        initializeCase(
            mesh, state, params,
            LaserDroplet<M>{ laser_cfg.plasma, laser_cfg.droplet } );
        return;
    }
    else if constexpr ( model::EulerFluxModel<M> )
    {
        if ( key == "laser_droplet" )
        {
            if ( !laser_cfg.enabled || !laser_cfg.droplet.enabled ||
                 laser_cfg.beams.empty() ||
                 laser_cfg.plasma.ionization_Z <= 0.0 )
                throw std::invalid_argument(
                    "laser_droplet requires droplet parameters, enabled "
                    "beams and positive ionization_Z" );
            initializeCase(
                mesh, state, params,
                LaserDroplet<M>{ laser_cfg.plasma, laser_cfg.droplet } );
            return;
        }
        if ( key == "laser_linear_ramp" || key == "laser_ablation" )
        {
            if ( !laser_cfg.enabled || laser_cfg.beams.empty() ||
                 laser_cfg.plasma.ionization_Z <= 0.0 )
                throw std::invalid_argument(
                    "laser plasma cases require enabled beams and positive "
                    "ionization_Z" );
            initializeCase(
                mesh, state, params,
                LaserPlasma<M>{ laser_cfg.plasma,
                                laser::criticalDensity(
                                    laser_cfg.beams.front().wavelength ),
                                key == "laser_ablation" } );
            return;
        }
        if ( key == "sod" )
        {
            initializeCase( mesh, state, params, SodShockTube<M>{} );
            return;
        }
        if ( key == "kh_instability" )
        {
            initializeCase( mesh, state, params, KelvinHelmholtz<M>{} );
            return;
        }
        if ( key == "riemann_2d" )
        {
            initializeCase( mesh, state, params, Riemann2D<M>{} );
            return;
        }
        if ( key == "mach3_flow" )
        {
            initializeCase( mesh, state, params, Mach3Flow<M>{} );
            return;
        }
        if ( key == "lid_driven_cavity" )
        {
            initializeCase( mesh, state, params, LidDrivenCavity<M>{} );
            return;
        }
        if ( key == "taylor_green_vortex" )
        {
            if constexpr ( Dim == 3 )
            {
                initializeCase( mesh, state, params, TaylorGreenVortex<M>{} );
                return;
            }
        }
    }
    throw std::invalid_argument( "Unknown or incompatible case name: '" +
                                 std::string( name ) + "'" );
}

} // namespace initial_conditions
} // namespace heliosk

#endif // end HELIOSK_INITIAL_CONDITIONS_FLOW_CASES_HPP

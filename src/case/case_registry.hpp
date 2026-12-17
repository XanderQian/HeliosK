#ifndef HELIOSK_CASE_CASE_REGISTRY_HPP
#define HELIOSK_CASE_CASE_REGISTRY_HPP

#include <cctype>
#include <stdexcept>
#include <string>
#include <string_view>

#include "case/kh_instability.hpp"
#include "case/laser_droplet.hpp"
#include "case/laser_plasma.hpp"
#include "case/lid_driven_cavity.hpp"
#include "case/mach3_flow.hpp"
#include "case/riemann2d.hpp"
#include "case/sod.hpp"
#include "case/taylor_green_vortex.hpp"
#include "case/two_phase_droplet.hpp"

namespace heliosk
{
namespace cases
{

//---------------------------------------------------------------------------//
/*!
  \file case_registry.hpp
  \brief Runtime string-to-case dispatch for YAML-selected initial conditions.

  Standard cases keep their state constants inside src/case/; the laser droplet
  takes explicit SI target parameters from YAML. The active case is selected
  dynamically by name from the YAML input
  file and dispatched once at setup time to a fully inlined device kernel.
*/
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
    return out;
}

inline bool isKnownCase( std::string_view name )
{
    const std::string key = normalizeCaseName( name );
    return key == "sod" || key == "kh_instability" || key == "kh" ||
           key == "riemann2d" || key == "riemann_2d" || key == "mach3" ||
           key == "mach3_flow" || key == "supersonic_cylinder" ||
           key == "lid_driven_cavity" || key == "cavity" || key == "ldc" ||
           key == "taylor_green_vortex" || key == "taylor_green" ||
           key == "tgv" || key == "laser_linear_ramp" ||
           key == "laser_ablation" || key == "laser_droplet" ||
           key == "two_phase_droplet";
}

template <class M, class MeshType, class FieldType>
void initializeCaseByName( std::string_view name, const MeshType& mesh,
                           FieldType& state, const typename M::Params& params,
                           const laser::LaserConfig& laser_cfg = {},
                           const TwoPhaseDropletConfig& two_phase_cfg = {} )
{
    const std::string key = normalizeCaseName( name );
    if constexpr (
        requires { M::has_level_set; } || requires { M::has_sharp_interface; } )
    {
        if ( key != "two_phase_droplet" )
            throw std::invalid_argument(
                "two_phase build requires case: two_phase_droplet" );
        initializeCase( mesh, state, params,
                        TwoPhaseDroplet<M>{ two_phase_cfg } );
        return;
    }
    if constexpr ( model::UsesEulerFlux<M>::value )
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
            initializeCase( mesh, state, params, Sod<M>{} );
            return;
        }
        if ( key == "kh_instability" || key == "kh" )
        {
            initializeCase( mesh, state, params, KHInstability<M>{} );
            return;
        }
        if ( key == "riemann2d" || key == "riemann_2d" )
        {
            initializeCase( mesh, state, params, Riemann2D<M>{} );
            return;
        }
        if ( key == "mach3" || key == "mach3_flow" ||
             key == "supersonic_cylinder" )
        {
            initializeCase( mesh, state, params, Mach3Flow<M>{} );
            return;
        }
        if ( key == "lid_driven_cavity" || key == "cavity" || key == "ldc" )
        {
            initializeCase( mesh, state, params, LidDrivenCavity<M>{} );
            return;
        }
        if ( key == "taylor_green_vortex" || key == "taylor_green" ||
             key == "tgv" )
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

} // namespace cases
} // namespace heliosk

#endif // end HELIOSK_CASE_CASE_REGISTRY_HPP

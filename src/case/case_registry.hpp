#ifndef HELIOSK_CASE_CASE_REGISTRY_HPP
#define HELIOSK_CASE_CASE_REGISTRY_HPP

#include <cctype>
#include <stdexcept>
#include <string>
#include <string_view>

#include "case/kh_instability.hpp"
#include "case/lid_driven_cavity.hpp"
#include "case/mach3_flow.hpp"
#include "case/riemann2d.hpp"
#include "case/sod.hpp"
#include "case/taylor_green_vortex.hpp"

namespace heliosk
{
namespace cases
{

//---------------------------------------------------------------------------//
/*!
  \file case_registry.hpp
  \brief Runtime string-to-case dispatch for YAML-selected initial conditions.

  While each case's internal state constants are hard-coded inside src/case/,
  the active case itself is selected dynamically by name from the YAML input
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
           key == "tgv";
}

template <class M, class MeshType, class FieldType>
void initializeCaseByName( std::string_view name, const MeshType& mesh,
                           FieldType& state, const typename M::Params& params )
{
    const std::string key = normalizeCaseName( name );
    if constexpr ( model::UsesEulerFlux<M>::value )
    {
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

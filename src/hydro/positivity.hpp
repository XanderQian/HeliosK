//---------------------------------------------------------------------------//
/*! \file positivity.hpp
    \brief Admissible compressible states and local positivity limiters.
*/
#ifndef HELIOSK_HYDRO_POSITIVITY_HPP
#define HELIOSK_HYDRO_POSITIVITY_HPP

#include "types.hpp"
#include <Kokkos_Core.hpp>

namespace heliosk
{
namespace hydro
{

//! Strict lower bounds used by prolongation, reconstruction and RK stages.
//! These are acceptance tests, never additions to mass or energy.
inline constexpr Scalar density_min = 1.0e-13;
inline constexpr Scalar pressure_min = 1.0e-13;

enum class StateError
{
    None,
    Nonfinite,
    Density,
    Composition,
    Pressure,
    Phase
};

//! Check conserved quantities before division by density, including both
//! materials used in ghost-fluid extensions.
template <class M>
KOKKOS_INLINE_FUNCTION StateError
stateError( const Scalar* u, const typename M::Params& params ) noexcept
{
    for ( int c = 0; c < M::ncons(); ++c )
        if ( !Kokkos::isfinite( u[c] ) )
            return StateError::Nonfinite;
    if ( u[M::CIdx::rho] <= density_min )
        return StateError::Density;
    if constexpr ( requires { M::has_sharp_interface; } )
        if ( u[M::CIdx::gas] <= density_min )
            return StateError::Phase;
    if constexpr ( requires { M::validComposition( u ); } )
        if ( !M::validComposition( u ) )
            return StateError::Composition;
    Scalar p[M::nprim()];
    M::consToPrim( u, p, params );
    for ( int c = 0; c < M::nprim(); ++c )
        if ( !Kokkos::isfinite( p[c] ) )
            return StateError::Nonfinite;
    if ( p[M::PIdx::p] <= pressure_min )
        return StateError::Pressure;
    if constexpr ( requires { M::validPhaseStates( p ); } )
        if ( !M::validPhaseStates( p ) )
            return StateError::Phase;
    return StateError::None;
}

template <class M>
KOKKOS_INLINE_FUNCTION bool
isAdmissibleState( const Scalar* u, const typename M::Params& params ) noexcept
{
    return stateError<M>( u, params ) == StateError::None;
}

//---------------------------------------------------------------------------//
//! Contract one reconstructed primitive state towards its own cell average.
//! Use the same coefficient for every component. Leave good faces untouched.
template <class M>
KOKKOS_INLINE_FUNCTION Scalar limitFaceState( const Scalar* center,
                                              Scalar* face )
{
    Scalar theta = 1;
    for ( int c = 0; c < M::nprim(); ++c )
    {
        if ( !Kokkos::isfinite( face[c] ) )
        {
            theta = 0;
            break;
        }
        if ( c == M::PIdx::rho || c == M::PIdx::p )
        {
            const Scalar bound = c == M::PIdx::rho ? density_min : pressure_min;
            if ( face[c] <= bound )
                theta = Kokkos::min( theta, center[c] > bound
                                                ? ( center[c] - bound ) /
                                                      ( center[c] - face[c] )
                                                : Scalar( 0 ) );
        }
    }
    if ( theta == 1 && face[M::PIdx::rho] > density_min &&
         face[M::PIdx::p] > pressure_min )
        return theta;
    // Keep the result inside the open admissible set in floating point.
    theta *= 1.0 - 1.0e-6;
    for ( int c = 0; c < M::nprim(); ++c )
        face[c] = theta == 0 ? center[c]
                             : ( 1 - theta ) * center[c] + theta * face[c];
    return theta;
}

} // namespace hydro
} // namespace heliosk
#endif // end HELIOSK_HYDRO_POSITIVITY_HPP

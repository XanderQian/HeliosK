//---------------------------------------------------------------------------//
/*! \file positivity.hpp
    \brief Admissible compressible states and local positivity limiters.
*/
#ifndef HELIOSK_HYDRO_POSITIVITY_HPP
#define HELIOSK_HYDRO_POSITIVITY_HPP

#include "hydro/acoustics/adiabatic.hpp"
#include "math/precision.hpp"
#include "model/eos/stiffened_gas.hpp"
#include <Kokkos_Core.hpp>
#include <stdexcept>

namespace heliosk
{
namespace hydro
{

//! Strict lower bounds used by prolongation, reconstruction and RK stages.
//! These are acceptance tests, never additions to mass or energy.
inline constexpr Scalar density_min = 1.0e-13;
inline constexpr Scalar pressure_min = 1.0e-13;

//! An invalid state or unresolved source terminates the current evolution.
struct InadmissibleStep : std::runtime_error
{
    using std::runtime_error::runtime_error;
};

enum class StateError
{
    None,
    Nonfinite,
    Density,
    Composition,
    Pressure,
    ThermalEnergy,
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
    if constexpr ( model::MaterialCutCell<M> )
    {
        const Scalar alpha = u[M::ConservedIndex::alpha];
        if ( alpha < 0 || alpha > 1 )
            return StateError::Composition;
        for ( int phase = 0; phase < 2; ++phase )
        {
            const auto& material = params.phase( phase );
            const auto a = M::fraction( alpha, phase );
            const auto* q = u + phase * M::phase_components;
            Scalar physical[M::phase_components];
            if ( a == 0 )
            {
                for ( int c = 0; c < M::phase_components; ++c )
                    if ( q[c] != 0 )
                        return StateError::Phase;
                continue;
            }
            for ( int c = 0; c < M::phase_components; ++c )
                physical[c] = q[c] / a;
            const auto error = material.law == M::EOSType::Law::Feos
                                   ? stateError<typename M::TabulatedPhase>(
                                         physical, material.table )
                                   : stateError<typename M::AnalyticPhase>(
                                         physical, material );
            if ( error != StateError::None )
                return error;
        }
        return StateError::None;
    }
    if ( u[M::ConservedIndex::rho] <= density_min )
        return StateError::Density;
    if constexpr ( model::SharpInterface<M> )
        if ( u[M::ConservedIndex::gas] <= density_min )
            return StateError::Phase;
    if constexpr ( requires { M::validComposition( u ); } )
        if ( !M::validComposition( u ) )
            return StateError::Composition;
    if constexpr ( model::eos::Tabulated<typename M::EOSType> )
    {
        // Cold Maxwell pressures can be far below the ideal-gas tolerance.
        // The table guarantees positive pressure throughout this domain.
        using C = typename M::ConservedIndex;
        const Scalar rho = u[C::rho];
        Scalar internal = u[C::E];
        for ( std::size_t d = 0; d < Dim; ++d )
            internal -= 0.5 * u[C::rhou + d] * u[C::rhou + d] / rho;
        return M::EOSType::inRange( rho, internal, params )
                   ? StateError::None
                   : StateError::ThermalEnergy;
    }
    Scalar p[M::nprim()];
    M::consToPrim( u, p, params );
    for ( int c = 0; c < M::nprim(); ++c )
        if ( !Kokkos::isfinite( p[c] ) )
            return StateError::Nonfinite;
    if constexpr ( model::ConservativeLevelSet<M> )
    {
        if ( !M::EOSType::admissiblePressure( p[M::PrimitiveIndex::alpha],
                                              p[M::PrimitiveIndex::p], params,
                                              pressure_min ) )
            return StateError::Pressure;
    }
    else if constexpr ( model::SharpInterface<M> && !model::MaterialCutCell<M> )
    {
        using P = typename M::PrimitiveIndex;
        if ( !M::EOSType::admissiblePressures(
                 p[P::liquid + P::p], p[P::gas + P::p], params, pressure_min ) )
            return StateError::Pressure;
    }
    else if constexpr ( std::same_as<typename M::Params,
                                     model::StiffenedMaterial> )
    {
        if ( !M::EOSType::admissiblePressure( p[M::PrimitiveIndex::p], params,
                                              pressure_min ) )
            return StateError::Pressure;
    }
    else if ( p[M::PrimitiveIndex::p] <= pressure_min )
        return StateError::Pressure;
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
                                              Scalar* face,
                                              const typename M::Params& params )
{
    using P = typename M::PrimitiveIndex;
    constexpr Scalar min_p =
        model::eos::Tabulated<typename M::EOSType> ? 0 : pressure_min;
    constexpr bool stiffened =
        std::same_as<typename M::Params, model::StiffenedMaterial>;
    Scalar pressure_offset = 0;
    if constexpr ( stiffened )
        pressure_offset = params.pressure_offset;
    Scalar theta = 1;
    for ( int c = 0; c < M::nprim(); ++c )
    {
        if ( !Kokkos::isfinite( face[c] ) )
        {
            theta = 0;
            break;
        }
        if constexpr ( model::ConservativeLevelSet<M> )
        {
            // The mixture pressure bound depends on the limited alpha.
            if ( c == P::p )
                continue;
            if ( c == M::PrimitiveIndex::alpha ||
                 c == M::PrimitiveIndex::liquid_mass_fraction )
            {
                // Roundoff on a pure-phase plateau must not flatten a
                // smooth pressure or velocity profile.
                constexpr Scalar tol = 32 * Kokkos::epsilon_v<Scalar>;
                if ( face[c] < -tol )
                    theta = Kokkos::min(
                        theta, center[c] > 0
                                   ? center[c] / ( center[c] - face[c] )
                                   : Scalar( 0 ) );
                else if ( face[c] > 1 + tol )
                    theta = Kokkos::min(
                        theta, center[c] < 1
                                   ? ( 1 - center[c] ) / ( face[c] - center[c] )
                                   : Scalar( 0 ) );
                else
                    face[c] =
                        Kokkos::clamp( face[c], Scalar( 0 ), Scalar( 1 ) );
            }
        }
        if ( c == M::PrimitiveIndex::rho || c == M::PrimitiveIndex::p )
        {
            const Scalar bound =
                c == M::PrimitiveIndex::rho ? density_min : min_p;
            // Shift only for the pressure test. A constant p_inf cancels
            // in the slope and the face keeps its physical pressure.
            const Scalar offset = c == P::p ? pressure_offset : 0;
            if ( face[c] + offset <= bound )
                theta =
                    Kokkos::min( theta, center[c] + offset > bound
                                            ? ( center[c] + offset - bound ) /
                                                  ( center[c] - face[c] )
                                            : Scalar( 0 ) );
        }
    }
    if constexpr ( model::ConservativeLevelSet<M> )
    {
        // Interpolate p and alpha together. The pressure offset is a ratio
        // of affine functions of alpha, so a fixed pressure floor is unsafe.
        const auto valid = [&]( Scalar t )
        {
            const Scalar alpha = Kokkos::clamp( ( 1 - t ) * center[P::alpha] +
                                                    t * face[P::alpha],
                                                Scalar( 0 ), Scalar( 1 ) );
            const Scalar p = ( 1 - t ) * center[P::p] + t * face[P::p];
            return M::EOSType::admissiblePressure( alpha, p, params,
                                                   pressure_min );
        };
        if ( theta == 1 && face[P::rho] > density_min && valid( 1 ) )
            return theta;
        theta *= 1.0 - 1.0e-6;
        if ( theta > 0 && !valid( theta ) )
        {
            Scalar lower = 0, upper = theta;
            for ( int it = 0; it < 36; ++it )
            {
                const Scalar t = 0.5 * ( lower + upper );
                if ( valid( t ) )
                    lower = t;
                else
                    upper = t;
            }
            theta = lower * ( 1.0 - 1.0e-6 );
            if ( !valid( theta ) )
                theta = 0;
        }
    }
    else
    {
        if constexpr ( model::eos::Tabulated<typename M::EOSType> )
        {
            // Reject off-table traces before the EOS interpolator can
            // silently use its nearest endpoint. Preserve exact cell traces.
            using E = typename M::EOSType;
            const Scalar rho = face[P::rho], p = face[P::p];
            if ( rho == center[P::rho] && p == center[P::p] && theta == 1 )
                return theta;
            if ( !( theta == 1 && rho >= params.density()[0] &&
                    rho <= params.density()[params.nr - 1] &&
                    p >= E::pressureAtTemperature(
                             rho, E::minimumTemperature( params ), params ) &&
                    p <= E::pressureAtTemperature(
                             rho, E::maximumTemperature( params ), params ) ) )
                theta = 0;
        }
        if ( theta == 1 && face[P::rho] > density_min &&
             face[P::p] + pressure_offset > min_p &&
             Kokkos::isfinite( face[P::p] + pressure_offset ) )
            return theta;
        theta *= 1.0 - 1.0e-6;
        if constexpr ( stiffened )
        {
            // Rounding can put a contracted trace exactly on -p_inf.
            const Scalar pressure =
                ( 1 - theta ) * center[P::p] + theta * face[P::p];
            if ( !M::EOSType::admissiblePressure( pressure, params,
                                                  pressure_min ) )
                theta = 0;
        }
    }
    for ( int c = 0; c < M::nprim(); ++c )
        face[c] = theta == 0 ? center[c]
                             : ( 1 - theta ) * center[c] + theta * face[c];
    if constexpr ( model::ConservativeLevelSet<M> )
    {
        // Cell averages admit roundoff beyond the pure-phase endpoints.
        // Bound the two face fractions only, never the conserved cell data.
        for ( int c = M::PrimitiveIndex::liquid_mass_fraction;
              c <= M::PrimitiveIndex::alpha; ++c )
            face[c] = Kokkos::clamp( face[c], Scalar( 0 ), Scalar( 1 ) );
    }
    return theta;
}

//---------------------------------------------------------------------------//
//! Test one of the two signed contributions of a shared face. The volume
//! fraction equation uses the same contact velocity as its divergence source.
template <class M>
KOKKOS_INLINE_FUNCTION bool
admissibleContribution( const Scalar* u, const Scalar* f, Scalar weight,
                        Scalar speed, const typename M::Params& params,
                        const Scalar* reference, Scalar local_velocity )
{
    Scalar trial[M::ncons()];
    for ( int c = 0; c < M::ncons(); ++c )
        trial[c] = u[c] + weight * ( f[c] - reference[c] );
    if constexpr ( model::ConservativeLevelSet<M> )
    {
        trial[M::ConservedIndex::alpha] =
            u[M::ConservedIndex::alpha] +
            weight * ( ( f[M::ConservedIndex::alpha] -
                         reference[M::ConservedIndex::alpha] ) -
                       M::volumeDilatationCoefficient( u, params ) *
                           ( speed - local_velocity ) );
        return isAdmissibleState<M>( trial, params ) &&
               M::validFluxComposition( u, trial );
    }
    else
        return isAdmissibleState<M>( trial, params );
}

//! Hu, Adams & Shu (JCP 2013). With weights proportional to 1/dx,
//! beta = 2 dt sum_d(1/dx_d) makes the unsplit Euler update a convex
//! combination of the signed face contributions. Subtract the cell physical
//! flux in each direction. It cancels between opposite faces and preserves
//! uniform high-Mach flow even if beta times the flow speed exceeds one.
//! Use one coefficient for
//! both cells, all conserved quantities and the volume transport velocity.
//! Return a negative value if even the local LF split is inadmissible.
//! The full update is checked separately after synchronization and sources.
template <class M>
KOKKOS_INLINE_FUNCTION Scalar limitFlux( const Scalar* left,
                                         const Scalar* right, Scalar* flux,
                                         Scalar& velocity, int dir, Scalar beta,
                                         const typename M::Params& params,
                                         const Scalar* pl, const Scalar* pr )
{
    constexpr int n = M::ncons();
    Scalar fl[n], fr[n], low[n];
    M::fluxFromPrim( pl, dir, fl, params );
    M::fluxFromPrim( pr, dir, fr, params );
    const Scalar vl = pl[M::PrimitiveIndex::u + dir],
                 vr = pr[M::PrimitiveIndex::u + dir];
    if ( admissibleContribution<M>( left, flux, -beta, velocity, params, fl,
                                    vl ) &&
         admissibleContribution<M>( right, flux, beta, velocity, params, fr,
                                    vr ) )
        return 1;
    Scalar al = Adiabatic<M>::evaluate( pl, params );
    Scalar ar = Adiabatic<M>::evaluate( pr, params );
    if constexpr ( requires { M::frozenSoundSpeedSquared( pl, params ); } )
    {
        al = Kokkos::max(
            al, Kokkos::sqrt( M::frozenSoundSpeedSquared( pl, params ) ) );
        ar = Kokkos::max(
            ar, Kokkos::sqrt( M::frozenSoundSpeedSquared( pr, params ) ) );
    }
    const Scalar speed =
        Kokkos::max( Kokkos::abs( vl ) + al, Kokkos::abs( vr ) + ar );
    const Scalar v0 = 0.5 * ( vl + vr );
    bool finite = Kokkos::isfinite( velocity );
    for ( int c = 0; c < n; ++c )
    {
        low[c] = 0.5 * ( fl[c] + fr[c] - speed * ( right[c] - left[c] ) );
        finite = finite && Kokkos::isfinite( flux[c] );
    }
    const bool safe =
        admissibleContribution<M>( left, low, -beta, v0, params, fl, vl ) &&
        admissibleContribution<M>( right, low, beta, v0, params, fr, vr );
    Scalar lower = 0, upper = 1;
    if ( safe && finite )
    {
        // Density, composition and internal energy all constrain the same
        // segment. Bisection is only needed on troubled faces.
        for ( int it = 0; it < 32; ++it )
        {
            const Scalar t = 0.5 * ( lower + upper );
            Scalar trial[n];
            for ( int c = 0; c < n; ++c )
                trial[c] = ( 1 - t ) * low[c] + t * flux[c];
            const Scalar v = ( 1 - t ) * v0 + t * velocity;
            if ( admissibleContribution<M>( left, trial, -beta, v, params, fl,
                                            vl ) &&
                 admissibleContribution<M>( right, trial, beta, v, params, fr,
                                            vr ) )
                lower = t;
            else
                upper = t;
        }
    }
    for ( int c = 0; c < n; ++c )
        flux[c] =
            lower == 0 ? low[c] : ( 1 - lower ) * low[c] + lower * flux[c];
    velocity = lower == 0 ? v0 : ( 1 - lower ) * v0 + lower * velocity;
    return safe ? lower : Scalar( -1 );
}

//! Individual flux passes do not retain the adjacent cell primitives.
template <class M>
KOKKOS_INLINE_FUNCTION Scalar limitFlux( const Scalar* left,
                                         const Scalar* right, Scalar* flux,
                                         Scalar& velocity, int dir, Scalar beta,
                                         const typename M::Params& params )
{
    Scalar pl[M::nprim()], pr[M::nprim()];
    M::consToPrim( left, pl, params );
    M::consToPrim( right, pr, params );
    return limitFlux<M>( left, right, flux, velocity, dir, beta, params, pl,
                         pr );
}

} // namespace hydro
} // namespace heliosk
#endif // end HELIOSK_HYDRO_POSITIVITY_HPP

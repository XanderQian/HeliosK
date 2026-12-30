//---------------------------------------------------------------------------//
/*! \file two_phase_droplet.hpp
    \brief Two-material Level Set target with an optional planar Laplace jump.
*/
#ifndef HELIOSK_INITIAL_CONDITIONS_TWO_PHASE_DROPLET_HPP
#define HELIOSK_INITIAL_CONDITIONS_TWO_PHASE_DROPLET_HPP

#include <array>

#include "initial_conditions/cell_state.hpp"
#include "model/sharp_interface_model.hpp"
#include "multiphase/conservative_level_set.hpp"

namespace heliosk
{
namespace initial_conditions
{

struct TwoPhaseDropletConfig
{
    std::array<Scalar, Dim> center{};
    std::array<Scalar, Dim> velocity{};
    //! Divergence-free strain, with twice the axial rate for a sphere.
    Scalar strain_rate = 0.0;
    Scalar radius = 0.2;
    Scalar liquid_density = 10.0;
    Scalar gas_density = 1.0;
    //! Ambient gas pressure. The jump is sigma/R in a plane and 2 sigma/R for a
    //! sphere.
    Scalar pressure = 1.0;
    //! Optional planar shock incident from the low-x side of the ambient gas.
    Scalar shock_mach = 0;
    Scalar shock_position = 0;
};

template <class M>
struct TwoPhaseDroplet
{
    using ModelType = M;
    // Copy the host input once. Device kernels cannot index std::array
    // with all supported CUDA toolchains.
    explicit TwoPhaseDroplet( const TwoPhaseDropletConfig& config = {},
                              bool axisymmetric = false )
        : principal_directions( axisymmetric ? 2 : 1 )
        , strain_rate( config.strain_rate )
        , radius( config.radius )
        , liquid_density( config.liquid_density )
        , gas_density( config.gas_density )
        , pressure( config.pressure )
        , shock_mach( config.shock_mach )
        , shock_position( config.shock_position )
    {
        for ( std::size_t d = 0; d < Dim; ++d )
        {
            center[d] = config.center[d];
            velocity[d] = config.velocity[d];
        }
    }

    Kokkos::Array<Scalar, Dim> center, velocity;
    int principal_directions;
    Scalar strain_rate, radius, liquid_density, gas_density, pressure;
    Scalar shock_mach, shock_position;

    KOKKOS_INLINE_FUNCTION void
    operator()( const Kokkos::Array<Scalar, Dim>& x,
                const Kokkos::Array<Scalar, Dim>&, Scalar* u,
                const typename M::Params& params ) const noexcept
    {
        Scalar distance2 = 0.0;
        for ( std::size_t d = 0; d < Dim; ++d )
            distance2 += ( x[d] - center[d] ) * ( x[d] - center[d] );
        if constexpr ( model::SharpInterface<M> )
        {
            using Phase = model::SharpPhaseModel;
            for ( int phase = 0; phase < 2; ++phase )
            {
                Scalar p[Dim + 2]{};
                p[0] = phase == 0 ? liquid_density : gas_density;
                p[Dim + 1] = pressure +
                             ( phase == 0 ? principal_directions *
                                                params.surface_tension / radius
                                          : 0.0 );
                for ( std::size_t d = 0; d < Dim; ++d )
                    p[1 + d] = velocity[d];
                if ( phase == 0 )
                {
                    p[1] -= principal_directions * strain_rate *
                            ( x[0] - center[0] );
                    p[2] += strain_rate * ( x[1] - center[1] );
                }
                else if ( shock_mach > 1 && x[0] < shock_position )
                {
                    // Rankine-Hugoniot jump in the rest frame of the
                    // upstream gas, expressed in shifted SG pressure.
                    const Scalar g = params.gas.gamma;
                    const Scalar shifted =
                        pressure + params.gas.pressure_offset;
                    const Scalar m2 = shock_mach * shock_mach;
                    const Scalar ratio =
                        ( g + 1 ) * m2 / ( ( g - 1 ) * m2 + 2 );
                    p[0] *= ratio;
                    p[1] += shock_mach *
                            Kokkos::sqrt( g * shifted / gas_density ) *
                            ( 1 - 1 / ratio );
                    p[Dim + 1] += shifted * ( 2 * g / ( g + 1 ) ) * ( m2 - 1 );
                }
                if constexpr ( model::MaterialCutCell<M> )
                    // Both intensive states are available until the first
                    // halo exchange supplies the signed distances at corners.
                    M::phaseConserved( p, u + phase * ( Dim + 2 ),
                                       params.phase( phase ) );
                else
                    Phase::primToCons( p, u + phase * ( Dim + 2 ),
                                       phase == 0 ? params.liquid
                                                  : params.gas );
            }
            u[M::ConservedIndex::phi] = radius - Kokkos::sqrt( distance2 );
            u[M::ConservedIndex::alpha] =
                u[M::ConservedIndex::phi] >= 0.0 ? 1.0 : 0.0;
        }
        else
        {
            const Scalar alpha = multiphase::liquidIndicator(
                Kokkos::sqrt( distance2 ) - radius, params.interface_width );
            Scalar p[M::nprim()]{};
            p[M::PrimitiveIndex::alpha] = alpha;
            p[M::PrimitiveIndex::rho] =
                alpha * liquid_density + ( 1.0 - alpha ) * gas_density;
            p[M::PrimitiveIndex::liquid_mass_fraction] =
                alpha * liquid_density / p[M::PrimitiveIndex::rho];
            p[M::PrimitiveIndex::p] = pressure;
            if constexpr ( Dim == 2 )
                p[M::PrimitiveIndex::p] += principal_directions *
                                           params.surface_tension / radius *
                                           alpha;
            for ( std::size_t d = 0; d < Dim; ++d )
                p[M::PrimitiveIndex::u + d] = velocity[d];
            if constexpr ( Dim == 2 )
            {
                // Average the prescribed phase momenta across the diffuse
                // interface; the ambient gas has no imposed strain.
                const Scalar liquid_fraction =
                    p[M::PrimitiveIndex::liquid_mass_fraction];
                p[M::PrimitiveIndex::u] -= liquid_fraction *
                                           principal_directions * strain_rate *
                                           ( x[0] - center[0] );
                p[M::PrimitiveIndex::u + 1] +=
                    liquid_fraction * strain_rate * ( x[1] - center[1] );
            }
            M::primToCons( p, u, params );
        }
    }
};

} // namespace initial_conditions
} // namespace heliosk

#endif // end HELIOSK_INITIAL_CONDITIONS_TWO_PHASE_DROPLET_HPP

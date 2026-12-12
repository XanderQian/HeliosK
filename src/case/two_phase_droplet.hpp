//---------------------------------------------------------------------------//
/*! \file two_phase_droplet.hpp
    \brief Two-material Level Set target with an optional planar Laplace jump.
*/
#ifndef HELIOSK_CASE_TWO_PHASE_DROPLET_HPP
#define HELIOSK_CASE_TWO_PHASE_DROPLET_HPP

#include <array>

#include "case/case_base.hpp"
#include "model/sharp_interface_model.hpp"
#include "multiphase/level_set.hpp"

namespace heliosk
{
namespace cases
{

struct TwoPhaseDropletConfig
{
    std::array<Scalar, Dim> center{};
    std::array<Scalar, Dim> velocity{};
    //! Planar liquid strain: du/dx=-strain_rate, dv/dy=+strain_rate.
    Scalar strain_rate = 0.0;
    Scalar radius = 0.2;
    Scalar liquid_density = 10.0;
    Scalar gas_density = 1.0;
    //! Ambient gas pressure; capillary runs add sigma/R across the interface.
    Scalar pressure = 1.0;
};

template <class M>
struct TwoPhaseDroplet
{
    using ModelType = M;
    TwoPhaseDropletConfig config;

    KOKKOS_INLINE_FUNCTION void
    operator()( const Kokkos::Array<Scalar, Dim>& x,
                const Kokkos::Array<Scalar, Dim>&, Scalar* u,
                const typename M::Params& params ) const noexcept
    {
        Scalar distance2 = 0.0;
        for ( std::size_t d = 0; d < Dim; ++d )
            distance2 +=
                ( x[d] - config.center[d] ) * ( x[d] - config.center[d] );
        if constexpr ( requires { M::has_sharp_interface; } )
        {
            using Phase = model::SharpPhaseModel;
            for ( int phase = 0; phase < 2; ++phase )
            {
                Scalar p[Dim + 2]{};
                p[0] = phase == 0 ? config.liquid_density : config.gas_density;
                p[Dim + 1] =
                    config.pressure +
                    ( phase == 0 ? params.surface_tension / config.radius
                                 : 0.0 );
                for ( std::size_t d = 0; d < Dim; ++d )
                    p[1 + d] = config.velocity[d];
                if ( phase == 0 )
                {
                    p[1] -= config.strain_rate * ( x[0] - config.center[0] );
                    p[2] += config.strain_rate * ( x[1] - config.center[1] );
                }
                Phase::primToCons( p, u + phase * ( Dim + 2 ),
                                   phase == 0 ? params.liquid : params.gas );
            }
            u[M::CIdx::phi] = config.radius - Kokkos::sqrt( distance2 );
            u[M::CIdx::alpha] = u[M::CIdx::phi] >= 0.0 ? 1.0 : 0.0;
        }
        else
        {
            const Scalar alpha = multiphase::liquidIndicator(
                Kokkos::sqrt( distance2 ) - config.radius,
                params.interface_width );
            Scalar p[M::nprim()]{};
            p[M::PIdx::alpha] = alpha;
            p[M::PIdx::rho] = alpha * config.liquid_density +
                              ( 1.0 - alpha ) * config.gas_density;
            p[M::PIdx::liquid_mass_fraction] =
                alpha * config.liquid_density / p[M::PIdx::rho];
            p[M::PIdx::p] = config.pressure;
            if constexpr ( Dim == 2 )
                p[M::PIdx::p] += params.surface_tension / config.radius * alpha;
            for ( std::size_t d = 0; d < Dim; ++d )
                p[M::PIdx::u + d] = config.velocity[d];
            if constexpr ( Dim == 2 )
            {
                // Average the prescribed phase momenta across the diffuse
                // interface; the ambient gas has no imposed strain.
                const Scalar liquid_fraction = p[M::PIdx::liquid_mass_fraction];
                p[M::PIdx::u] -= liquid_fraction * config.strain_rate *
                                 ( x[0] - config.center[0] );
                p[M::PIdx::u + 1] += liquid_fraction * config.strain_rate *
                                     ( x[1] - config.center[1] );
            }
            M::primToCons( p, u, params );
        }
    }
};

} // namespace cases
} // namespace heliosk

#endif // end HELIOSK_CASE_TWO_PHASE_DROPLET_HPP

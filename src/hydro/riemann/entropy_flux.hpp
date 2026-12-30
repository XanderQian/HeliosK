//---------------------------------------------------------------------------//
/*! \file entropy_flux.hpp
    \brief Kinetic-energy-preserving flux for ideal and stiffened gases.
*/
#ifndef HELIOSK_HYDRO_RIEMANN_ENTROPY_FLUX_HPP
#define HELIOSK_HYDRO_RIEMANN_ENTROPY_FLUX_HPP

#include "hydro/acoustics/adiabatic.hpp"
#include "math/logarithmic_mean.hpp"
#include "model/eos/ideal_gas.hpp"
#include "model/eos/stiffened_gas.hpp"

namespace heliosk
{
namespace riemann
{

//! Symmetric Ranocha two-point flux. With scalar dissipation the entropy
//! production is -lambda/2 times the dot product of entropy and state jumps.
template <class M, bool Dissipative>
    requires std::same_as<typename M::EOSType, model::eos::IdealGas> ||
             std::same_as<typename M::EOSType, model::eos::StiffenedGas>
struct EntropyFlux
{
    using ModelType = M;
    using Params = typename M::Params;

    //! The undamped interior needs dissipation at a physical edge.
    static constexpr int boundary_width = Dissipative ? 0 : 4;

    KOKKOS_INLINE_FUNCTION static void solve( const Params& params,
                                              const Scalar* l, const Scalar* r,
                                              int dir, Scalar* flux )
    {
        Scalar speed;
        solve( params, l, r, dir, flux, speed );
    }

    KOKKOS_INLINE_FUNCTION static void
    solve( const Params& params, const Scalar* l, const Scalar* r, int dir,
           Scalar* flux, Scalar& speed, Scalar damping = Dissipative ? 1 : 0 )
    {
        using P = typename M::PrimitiveIndex;
        using C = typename M::ConservedIndex;
        const Scalar ul = l[P::u + dir], ur = r[P::u + dir];
        speed = 0.5 * ( ul + ur );
        const Scalar mass =
            math::logarithmicMean( l[P::rho], r[P::rho] ) * speed;
        // E' = E - p_inf and p' = p + p_inf preserve E + p. Only the
        // momentum flux needs the physical pressure instead of p'.
        Scalar pl = l[P::p], pr = r[P::p];
        if constexpr ( std::same_as<typename M::EOSType,
                                    model::eos::StiffenedGas> )
        {
            pl += params.pressure_offset;
            pr += params.pressure_offset;
        }
        const Scalar beta =
            math::logarithmicMean( l[P::rho] / pl, r[P::rho] / pr );
        flux[C::rho] = mass;
        Scalar kinetic = 0;
        for ( std::size_t d = 0; d < Dim; ++d )
        {
            kinetic += 0.5 * l[P::u + d] * r[P::u + d];
            flux[C::rhou + d] = mass * ( 0.5 * ( l[P::u + d] + r[P::u + d] ) );
        }
        flux[C::rhou + dir] += 0.5 * ( l[P::p] + r[P::p] );
        flux[C::E] = mass * ( 1 / ( ( params.gamma - 1 ) * beta ) + kinetic ) +
                     0.5 * ( pl * ur + pr * ul );
        if ( damping > 0 )
        {
            const Scalar lambda = Kokkos::max(
                Kokkos::abs( ul ) + hydro::Adiabatic<M>::evaluate( l, params ),
                Kokkos::abs( ur ) +
                    hydro::Adiabatic<M>::evaluate( r, params ) );
            Scalar ql[M::ncons()], qr[M::ncons()];
            M::primToCons( l, ql, params );
            M::primToCons( r, qr, params );
            for ( int c = 0; c < M::ncons(); ++c )
                flux[c] -= 0.5 * damping * lambda * ( qr[c] - ql[c] );
        }
    }
};

template <class M>
using KineticEnergyPreserving = EntropyFlux<M, false>;
template <class M>
using EntropyStable = EntropyFlux<M, true>;

//! Sixth-order centered flux differencing for equally spaced point values.
//! Every pair crossing this face enters once at its stencil separation.
template <class M>
KOKKOS_INLINE_FUNCTION void centralFlux( const typename M::Params& params,
                                         const Scalar ( *p )[M::nprim()],
                                         int dir, Scalar* flux )
{
    for ( int c = 0; c < M::ncons(); ++c )
        flux[c] = 0;
    constexpr Scalar weight[] = { 1.5, -0.3, 1.0 / 30 };
    for ( int gap = 1; gap <= 3; ++gap )
        for ( int s = 3 - gap; s < 3; ++s )
        {
            Scalar pair[M::ncons()];
            if constexpr ( model::eos::Tabulated<typename M::EOSType> )
            {
                // The logarithmic beta identity assumes a calorically
                // perfect gas. Split the tabulated internal energy instead.
                using P = typename M::PrimitiveIndex;
                const auto *l = p[s], *r = p[s + gap];
                const Scalar ul = l[P::u + dir], ur = r[P::u + dir];
                const Scalar mass = 0.25 * ( l[0] + r[0] ) * ( ul + ur );
                pair[0] = mass;
                Scalar energy =
                    M::EOSType::internalEnergy( l[0], l[P::p], params ) / l[0] +
                    M::EOSType::internalEnergy( r[0], r[P::p], params ) / r[0];
                for ( int d = 0; d < static_cast<int>( Dim ); ++d )
                {
                    energy += l[P::u + d] * r[P::u + d];
                    pair[1 + d] = 0.5 * mass * ( l[P::u + d] + r[P::u + d] );
                }
                pair[1 + dir] += 0.5 * ( l[P::p] + r[P::p] );
                pair[M::ConservedIndex::E] =
                    0.5 * ( mass * energy + l[P::p] * ur + r[P::p] * ul );
            }
            else
                KineticEnergyPreserving<M>::solve( params, p[s], p[s + gap],
                                                   dir, pair );
            for ( int c = 0; c < M::ncons(); ++c )
                flux[c] += weight[gap - 1] * pair[c];
        }
}
} // namespace riemann
} // namespace heliosk

#endif // end HELIOSK_HYDRO_RIEMANN_ENTROPY_FLUX_HPP

//---------------------------------------------------------------------------//
/*! \file characteristic.hpp
    \brief Primitive acoustic, entropy and shear waves at a material face.
*/
#ifndef HELIOSK_HYDRO_RECONSTRUCTION_CHARACTERISTIC_HPP
#define HELIOSK_HYDRO_RECONSTRUCTION_CHARACTERISTIC_HPP

#include "hydro/acoustics/adiabatic.hpp"
#include "hydro/reconstruction/weno3.hpp"
#include "hydro/reconstruction/weno5.hpp"
#include "model/eos/ideal_gas.hpp"
#include "model/eos/stiffened_gas.hpp"

namespace heliosk
{
namespace hydro
{

//! Both orders use a single frozen primitive eigensystem on the face.
//! Dimensionless perturbations keep the nonlinear weights independent of
//! pressure and velocity units. The shear modes are transverse velocities.
template <class Reconstruction, int Dir, class M>
KOKKOS_INLINE_FUNCTION void
reconstructCharacteristics( const Scalar ( *p )[M::nprim()],
                            const typename M::Params& params, Scalar* left,
                            Scalar* right )
{
    static_assert(
        std::same_as<typename M::EOSType, model::eos::IdealGas> ||
        std::same_as<typename M::EOSType, model::eos::StiffenedGas> ||
        model::eos::Tabulated<typename M::EOSType> );
    using P = typename M::PrimitiveIndex;
    constexpr int n = M::nprim();
    constexpr int width = Reconstruction::requiredNumGhost();
    constexpr int normal = P::u + Dir;
    Scalar mean[n];
    for ( int c = 0; c < n; ++c )
        mean[c] = 0.5 * ( p[width - 1][c] + p[width][c] );

    // The offset enters the bulk modulus but cancels in pressure differences.
    Scalar pressure = mean[P::p];
    if constexpr ( std::same_as<typename M::EOSType, model::eos::StiffenedGas> )
        pressure += params.pressure_offset;
    Scalar bulk;
    if constexpr ( model::eos::Tabulated<typename M::EOSType> )
    {
        // Freeze the modulus between the two physical traces. Their mean
        // density and pressure need not lie on a tabulated isentrope.
        bulk = 0;
        for ( int side = width - 1; side <= width; ++side )
        {
            const Scalar rho = p[side][P::rho];
            bulk += 0.5 * rho *
                    M::EOSType::soundSpeedSquared( rho, p[side][P::p], params );
        }
    }
    else
        bulk = params.gamma * pressure;
    const Scalar sound = Kokkos::sqrt( bulk / mean[P::rho] );
    Scalar waves[2 * width][n];
    for ( int s = 0; s < 2 * width; ++s )
    {
        const Scalar dp = ( p[s][P::p] - mean[P::p] ) / bulk;
        const Scalar du = ( p[s][normal] - mean[normal] ) / sound;
        waves[s][P::rho] = ( p[s][P::rho] - mean[P::rho] ) / mean[P::rho] - dp;
        waves[s][normal] = 0.5 * ( dp - du );
        waves[s][P::p] = 0.5 * ( dp + du );
        for ( int c = P::u; c < P::p; ++c )
            if ( c != normal )
                waves[s][c] = ( p[s][c] - mean[c] ) / sound;
    }
    reconstructPrimitives<Reconstruction>( waves, left, right );
    for ( int side = 0; side < 2; ++side )
    {
        auto* face = side == 0 ? left : right;
        const Scalar dp = face[P::p] + face[normal];
        const Scalar du = face[P::p] - face[normal];
        face[P::rho] = mean[P::rho] + mean[P::rho] * ( face[P::rho] + dp );
        face[P::p] = mean[P::p] + bulk * dp;
        face[normal] = du;
        for ( int c = P::u; c < P::p; ++c )
            face[c] = mean[c] + sound * face[c];
    }
}

//! Characteristic WENO5-Z needs the union of two five-cell stencils.
struct CharacteristicWeno5Z : FaceStencil<5>
{
    template <int Dir, class M>
    KOKKOS_INLINE_FUNCTION static void
    reconstruct( const Scalar ( *p )[M::nprim()],
                 const typename M::Params& params, Scalar* left, Scalar* right )
    {
        reconstructCharacteristics<Weno5Z, Dir, M>( p, params, left, right );
    }
};

//! Select the smooth central flux or one characteristic reconstruction
//! order per face. Detect contacts and shear even at uniform pressure.
struct HybridCentralWeno : FaceStencil<5>
{
    template <class M>
    KOKKOS_INLINE_FUNCTION static int order( const Scalar ( *p )[M::nprim()],
                                             const typename M::Params& params,
                                             Scalar pressure_jump )
    {
        if ( pressure_jump >= 0.25 )
            return 1;
        using P = typename M::PrimitiveIndex;
        Scalar roughness = 0;
        for ( int s = 1; s < 5; ++s )
        {
            const Scalar sound = Adiabatic<M>::evaluate( p[s], params );
            for ( int c = 0; c < M::nprim(); ++c )
            {
                const Scalar dl = p[s][c] - p[s - 1][c];
                const Scalar dr = p[s + 1][c] - p[s][c];
                Scalar offset = 0;
                if constexpr ( std::same_as<typename M::EOSType,
                                            model::eos::StiffenedGas> )
                    offset = c == P::p ? params.pressure_offset : 0;
                const Scalar scale =
                    c == P::rho || c == P::p
                        ? ( p[s - 1][c] + offset ) + 2 * ( p[s][c] + offset ) +
                              ( p[s + 1][c] + offset )
                        : 4 * sound + Kokkos::abs( dl ) + Kokkos::abs( dr );
                roughness =
                    Kokkos::max( roughness, Kokkos::abs( dr - dl ) / scale );
            }
        }
        if ( roughness >= 0.05 || pressure_jump >= 0.15 )
            return 3;
        return roughness >= 0.005 || pressure_jump >= 0.05 ? 5 : 6;
    }
};
} // namespace hydro
} // namespace heliosk

#endif // end HELIOSK_HYDRO_RECONSTRUCTION_CHARACTERISTIC_HPP

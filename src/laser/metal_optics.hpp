//---------------------------------------------------------------------------//
/*! \file metal_optics.hpp
    \brief Unpolarized Fresnel reflectance of an opaque metal interface.

    Refractive index and extinction coefficient are measured reference optical
    constants, distinct from the average ionic charge of an LTE plasma.
*/
#ifndef HELIOSK_LASER_METAL_OPTICS_HPP
#define HELIOSK_LASER_METAL_OPTICS_HPP

#include <Kokkos_Core.hpp>

#include "math/precision.hpp"

namespace heliosk
{
namespace laser
{

struct MetalOptics
{
    bool enabled = false;
    Scalar refractive_index = 0.0;
    Scalar extinction_coefficient = 0.0;
    Scalar wavelength = 0.0;
};

/*! \brief Vacuum-to-metal Fresnel reflectance averaged over s/p polarization.
    \param cosine Absolute cosine of incidence with the surface normal.
    \param n Real part of the complex refractive index n+i*k.
    \param k Positive extinction coefficient.
*/
KOKKOS_INLINE_FUNCTION Scalar metalReflectance( Scalar cosine, Scalar n,
                                                Scalar k )
{
    const Scalar mu = Kokkos::fmin( 1.0, Kokkos::fmax( 0.0, cosine ) );
    if ( mu < 1.0e-12 )
        return 1.0;
    const Scalar er = n * n - k * k, ei = 2.0 * n * k;
    const Scalar real = er - ( 1.0 - mu * mu );
    const Scalar modulus = Kokkos::sqrt( real * real + ei * ei );
    const Scalar a =
        Kokkos::sqrt( Kokkos::fmax( 0.0, 0.5 * ( modulus + real ) ) );
    const Scalar b =
        Kokkos::sqrt( Kokkos::fmax( 0.0, 0.5 * ( modulus - real ) ) );
    const Scalar rs = ( ( mu - a ) * ( mu - a ) + b * b ) /
                      ( ( mu + a ) * ( mu + a ) + b * b );
    const Scalar pr = er * mu, pi = ei * mu;
    const Scalar rp = ( ( pr - a ) * ( pr - a ) + ( pi - b ) * ( pi - b ) ) /
                      ( ( pr + a ) * ( pr + a ) + ( pi + b ) * ( pi + b ) );
    return Kokkos::fmin( 1.0, Kokkos::fmax( 0.0, 0.5 * ( rs + rp ) ) );
}

} // namespace laser
} // namespace heliosk

#endif // end HELIOSK_LASER_METAL_OPTICS_HPP

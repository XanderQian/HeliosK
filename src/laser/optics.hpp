//---------------------------------------------------------------------------//
/*! \file optics.hpp
    \brief Cell-AVG geometrical optics and inverse-bremsstrahlung in SI. */
#ifndef HELIOSK_LASER_OPTICS_HPP
#define HELIOSK_LASER_OPTICS_HPP

#include "laser/laser_config.hpp"
#include "physics/physical_constants.hpp"
#include <Kokkos_Core.hpp>
namespace heliosk
{
namespace laser
{
KOKKOS_INLINE_FUNCTION Scalar criticalDensity( Scalar wavelength )
{
    using namespace physics;
    const Scalar omega = 2.0 * pi * light_speed / wavelength;
    return vacuum_permittivity * electron_mass * omega * omega /
           ( elementary_charge * elementary_charge );
}

KOKKOS_INLINE_FUNCTION Scalar coulombLog( Scalar ne, Scalar te, Scalar z,
                                          Scalar omega, CoulombLog model,
                                          Scalar floor )
{
    using namespace physics;
    if ( ne <= 0.0 || z <= 0.0 )
        return floor;
    const Scalar kt = boltzmann * te;
    const Scalar e2 = elementary_charge * elementary_charge;
    Scalar value;
    if ( model == CoulombLog::Spitzer )
    {
        // SI conversion of FLASH Eq. 18.45 (Gaussian e^2 -> e^2/(4 pi eps0)).
        const Scalar arg = 12.0 * pi *
                           Kokkos::pow( vacuum_permittivity * kt, 1.5 ) /
                           ( z * elementary_charge * e2 * Kokkos::sqrt( ne ) );
        value = Kokkos::log( Kokkos::fmax( arg, 1.0 ) );
    }
    else
    {
        const Scalar omega_p =
            Kokkos::sqrt( ne * e2 / ( vacuum_permittivity * electron_mass ) );
        const Scalar bmax =
            Kokkos::sqrt( kt / electron_mass ) / Kokkos::fmax( omega_p, omega );
        const Scalar bmin =
            Kokkos::fmax( z * e2 / ( 12.0 * pi * vacuum_permittivity * kt ),
                          hbar / ( 2.0 * Kokkos::sqrt( electron_mass * kt ) ) );
        const Scalar ratio = bmax / bmin;
        value = 0.5 * Kokkos::log1p( ratio * ratio );
    }
    return Kokkos::fmax( floor, value );
}

KOKKOS_INLINE_FUNCTION Scalar collisionFrequency( Scalar ne, Scalar te,
                                                  Scalar z, Scalar log_lambda )
{
    using namespace physics;
    if ( ne <= 0.0 || z <= 0.0 )
        return 0.0;
    const Scalar q = elementary_charge * elementary_charge /
                     ( 4.0 * pi * vacuum_permittivity );
    return ( 4.0 / 3.0 ) * Kokkos::sqrt( 2.0 * pi / electron_mass ) * ne * z *
           q * q * log_lambda / Kokkos::pow( boltzmann * te, 1.5 );
}

//! Smallest positive root, with a dimensionally consistent linear fallback.
KOKKOS_INLINE_FUNCTION Scalar positiveRoot( Scalar a, Scalar b, Scalar d,
                                            Scalar length, Scalar t_eps )
{
    constexpr Scalar inf = 1.0e300;
    if ( Kokkos::abs( a ) * length <= 1.0e-14 * b * b )
    {
        if ( b == 0.0 )
            return inf;
        const Scalar t = -d / b;
        return t > t_eps ? t : inf;
    }
    const Scalar disc = b * b - 4.0 * a * d;
    if ( disc < 0.0 )
        return inf;
    const Scalar q = -0.5 * ( b + Kokkos::copysign( Kokkos::sqrt( disc ), b ) );
    const Scalar t1 = q / a;
    const Scalar t2 = q != 0.0 ? d / q : inf;
    return Kokkos::fmin( t1 > t_eps ? t1 : inf, t2 > t_eps ? t2 : inf );
}

KOKKOS_INLINE_FUNCTION bool snell( Scalar& vn, Scalar delta_ne, Scalar ne_right,
                                   Scalar nc )
{
    const Scalar v2 =
        vn * vn - physics::light_speed * physics::light_speed * delta_ne / nc;
    if ( v2 <= 0.0 || ne_right >= nc )
    {
        vn = -vn;
        return false;
    }
    vn = Kokkos::copysign( Kokkos::sqrt( v2 ), vn );
    return true;
}

//! Integrated absorption on a parabolic path; n and T are reconstructed at
//! quadrature nodes.
KOKKOS_INLINE_FUNCTION Scalar opticalDepth(
    Scalar ne0, Scalar te0, Scalar z, Scalar nc, Scalar omega,
    const Scalar* vel, const Scalar* grad_ne, const Scalar* grad_te,
    Scalar transit, Scalar te_floor, CoulombLog model, Scalar log_floor )
{
    if ( ne0 <= 0.0 && z <= 0.0 )
        return 0.0;
    const Scalar logl = coulombLog( ne0, te0, z, omega, model, log_floor );
    Scalar sum = 0.0;
    for ( int q = 0; q < 2; ++q )
    {
        const Scalar t =
            0.5 * transit *
            ( 1.0 + ( q == 0 ? -1.0 : 1.0 ) / Kokkos::sqrt( 3.0 ) );
        Scalar ne = ne0, te = te0;
        for ( std::size_t d = 0; d < Dim; ++d )
        {
            const Scalar dr =
                vel[d] * t - physics::light_speed * physics::light_speed *
                                 grad_ne[d] * t * t / ( 4.0 * nc );
            ne += grad_ne[d] * dr;
            te += grad_te[d] * dr;
        }
        ne = Kokkos::fmax( 0.0, ne );
        te = Kokkos::fmax( te_floor, te );
        sum += ne / nc * collisionFrequency( ne, te, z, logl );
    }
    return 0.5 * transit * sum;
}
} // namespace laser
} // namespace heliosk

#endif // end HELIOSK_LASER_OPTICS_HPP

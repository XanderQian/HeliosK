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

//---------------------------------------------------------------------------//
/*! \brief Fermi average of the inverse electron speed with Pauli blocking.
    \param x Fermi energy divided by kT.
    \param w Photon energy divided by kT.

    The normalized Fermi integral of order 1/2 is y = 4 x^(3/2)/(3 sqrt(pi)).
    Invert it with the low-fugacity virial series joined smoothly to the
    Sommerfeld expansion. The remaining integral of f(E)[1-f(E+hw)] is
    the difference of two Fermi integrals of order zero divided by
    1-exp(-w). The nondegenerate limit of the average is unity.
*/
KOKKOS_INLINE_FUNCTION Scalar fermiFactor( Scalar x, Scalar w )
{
    if ( x < 1.0e-6 )
        return 1.0;
    constexpr Scalar pi = physics::pi;
    const Scalar y = 4 * x * Kokkos::sqrt( x ) / ( 3 * Kokkos::sqrt( pi ) );
    Scalar eta = 0;
    if ( x < 5 )
        eta = Kokkos::log( y ) +
              y * ( 0.353553390593274 +
                    y * ( -0.004950089729875 + 0.000148385771288 * y ) );
    if ( x > 3 )
    {
        const Scalar a = pi * pi / x;
        const Scalar degenerate = x - a / 12 - a * a / ( 80 * x );
        const Scalar t = Kokkos::fmin( 1.0, 0.5 * ( x - 3 ) );
        eta += t * t * ( 3 - 2 * t ) * ( degenerate - eta );
    }
    if ( w < 1.0e-7 )
        return 1.0 / ( y * ( 1 + Kokkos::exp( -eta ) ) );
    const Scalar difference =
        Kokkos::fmin( Kokkos::fmax( eta, 0.0 ), w ) +
        Kokkos::log1p( Kokkos::exp( -Kokkos::abs( eta ) ) ) -
        Kokkos::log1p( Kokkos::exp( -Kokkos::abs( eta - w ) ) );
    return difference / ( -y * Kokkos::expm1( -w ) );
}

//! RHDLPP Eq. (68) in SI. The logarithm and Pauli factor regularize
//! the cold, degenerate limit of the electron-ion collision frequency.
KOKKOS_INLINE_FUNCTION Scalar drudeSommerfeld( Scalar ne, Scalar te, Scalar z,
                                               Scalar omega, Scalar kds = 1.0 )
{
    using namespace physics;
    if ( ne <= 0.0 || z <= 0.0 || te <= 0.0 )
        return 0.0;
    constexpr Scalar e2 = elementary_charge * elementary_charge;
    constexpr Scalar q = e2 / ( 4.0 * pi * vacuum_permittivity );
    const Scalar kt = boltzmann * te;
    const Scalar plasma =
        Kokkos::sqrt( ne * e2 / ( vacuum_permittivity * electron_mass ) );
    const Scalar scale =
        Kokkos::sqrt( electron_mass ) * q * z * Kokkos::fmax( omega, plasma );
    const Scalar log_lambda =
        Kokkos::log1p( kds * 1.32 / Kokkos::sqrt( 2.0 * pi ) * kt /
                       Kokkos::pow( scale, 2.0 / 3.0 ) );
    const Scalar momentum = hbar * Kokkos::cbrt( 3.0 * pi * pi * ne );
    const Scalar x = momentum * momentum / ( 2.0 * electron_mass * kt );
    return 1.5 * collisionFrequency( ne, te, z, log_lambda ) *
           fermiFactor( x, hbar * omega / kt );
}

//! The ray and wave regions share one collision law. The hot-plasma
//! option uses the laser-frequency cutoff and logarithm of RHDLPP Eq. (67).
KOKKOS_INLINE_FUNCTION Scalar opticalCollisionFrequency( Scalar ne, Scalar te,
                                                         Scalar z, Scalar omega,
                                                         Scalar kds )
{
    if ( kds > 0 )
        return drudeSommerfeld( ne, te, z, omega, kds );
    if ( ne <= 0 || te <= 0 || z <= 0 )
        return 0;
    using namespace physics;
    constexpr Scalar e2 = elementary_charge * elementary_charge;
    const Scalar kt = boltzmann * te;
    const Scalar plasma =
        Kokkos::sqrt( ne * e2 / ( vacuum_permittivity * electron_mass ) );
    const Scalar bmax =
        Kokkos::sqrt( kt / electron_mass ) / Kokkos::fmax( omega, plasma );
    const Scalar bmin =
        Kokkos::fmax( z * e2 / ( 8 * pi * vacuum_permittivity * kt ),
                      hbar / ( 2 * Kokkos::sqrt( kt * electron_mass ) ) );
    return collisionFrequency(
        ne, te, z, Kokkos::log1p( Kokkos::fmax( 1., bmax / bmin ) ) );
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
KOKKOS_INLINE_FUNCTION Scalar
opticalDepth( Scalar ne0, Scalar te0, Scalar z, Scalar nc, Scalar omega,
              const Scalar* vel, const Scalar* grad_ne, const Scalar* grad_te,
              Scalar transit, Scalar te_floor, CoulombLog model,
              Scalar log_floor, bool hybrid = false, Scalar kds = 1.0,
              const Scalar* center_frequency = nullptr )
{
    if ( ne0 <= 0.0 && z <= 0.0 )
        return 0.0;
    const Scalar logl =
        hybrid ? 0 : coulombLog( ne0, te0, z, omega, model, log_floor );
    // Both Gauss points coincide in value for a constant reconstruction.
    bool uniform = true;
    for ( std::size_t d = 0; d < Dim; ++d )
        uniform = uniform && grad_ne[d] == 0 && grad_te[d] == 0;
    if ( uniform && center_frequency )
        return transit * ( ne0 / nc * *center_frequency );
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
        const Scalar nu =
            hybrid ? opticalCollisionFrequency( ne, te, z, omega, kds )
                   : collisionFrequency( ne, te, z, logl );
        sum += ne / nc * nu;
        if ( uniform )
            return transit * sum;
    }
    return 0.5 * transit * sum;
}
} // namespace laser
} // namespace heliosk

#endif // end HELIOSK_LASER_OPTICS_HPP

//---------------------------------------------------------------------------//
/*! \file ionization.hpp
    \brief Local-equilibrium mean charge for a prescribed material state.

    More (1985), Table IV, DOI:10.1016/S0065-2199(08)60145-1.
    Thomas-Fermi is a semiclassical average-atom approximation, including
    pressure ionization. It is not ionization kinetics or a cold-metal
    optical model, and supplies no ionization-energy contribution to an EOS.
*/
#ifndef HELIOSK_PHYSICS_IONIZATION_HPP
#define HELIOSK_PHYSICS_IONIZATION_HPP

#include <Kokkos_Core.hpp>

#include "math/precision.hpp"
#include "physics/physical_constants.hpp"

namespace heliosk
{
namespace physics
{

enum class IonizationModel
{
    Fixed,
    Neutral,
    ThomasFermi
};

/*! \brief More's Thomas-Fermi mean charge with SI density and temperature.
    \param density Intrinsic material density, kg/m^3, not partial density.
    \param temperature Material temperature in kelvin.
    \param atomic_mass_A Atomic mass in atomic mass units.
    \param atomic_number Nuclear charge (50 for tin).
*/
KOKKOS_INLINE_FUNCTION Scalar thomasFermiCharge( Scalar density,
                                                 Scalar temperature,
                                                 Scalar atomic_mass_A,
                                                 int atomic_number )
{
    if ( density <= 0.0 || atomic_mass_A <= 0.0 || atomic_number <= 0 ||
         atomic_number > 118 || !Kokkos::isfinite( atomic_mass_A ) ||
         temperature < 0.0 || !Kokkos::isfinite( density ) ||
         !Kokkos::isfinite( temperature ) )
        return 0.0;
    const Scalar nuclear_charge = atomic_number;
    const Scalar log_r = Kokkos::log( density ) -
                         Kokkos::log( 1000.0 * atomic_mass_A * nuclear_charge );
    Scalar log_q = log_r;
    if ( temperature > 0.0 )
    {
        const Scalar log_t = Kokkos::log( temperature ) +
                             Kokkos::log( boltzmann / elementary_charge ) -
                             ( 4.0 / 3.0 ) * Kokkos::log( nuclear_charge );
        const Scalar tf = log_t >= 0.0 ? 1.0 / ( 1.0 + Kokkos::exp( -log_t ) )
                                       : Kokkos::exp( log_t ) /
                                             ( 1.0 + Kokkos::exp( log_t ) );
        const Scalar tf7 = tf * tf * tf * tf * tf * tf * tf;
        const Scalar b = -Kokkos::exp( -1.7630 + 1.43175 * tf + 0.31546 * tf7 );
        const Scalar c = 0.983333 - 0.366667 * tf;
        const Scalar a1 = Kokkos::log( 0.003323 ) + 0.9718 * log_t;
        const Scalar a2 = Kokkos::log( 9.26148e-5 ) + 3.10165 * log_t;
        const Scalar amax = Kokkos::fmax( a1, a2 );
        const Scalar log_a = amax + Kokkos::log( Kokkos::exp( a1 - amax ) +
                                                 Kokkos::exp( a2 - amax ) );
        const Scalar q1 = c * log_r;
        const Scalar q2 = c * ( log_a + b * log_r );
        const Scalar qmax = Kokkos::fmax( q1, q2 );
        log_q = ( qmax + Kokkos::log( Kokkos::exp( q1 - qmax ) +
                                      Kokkos::exp( q2 - qmax ) ) ) /
                c;
    }
    const Scalar log_x = Kokkos::log( 14.3139 ) + 0.6624 * log_q;
    Scalar charge;
    if ( log_x > 0.0 )
    {
        const Scalar inverse_x = Kokkos::exp( -log_x );
        charge = nuclear_charge /
                 ( 1.0 + inverse_x +
                   Kokkos::sqrt( inverse_x * inverse_x + 2.0 * inverse_x ) );
    }
    else
    {
        const Scalar x = Kokkos::exp( log_x );
        charge =
            nuclear_charge * x / ( 1.0 + x + Kokkos::sqrt( 1.0 + 2.0 * x ) );
    }
    return Kokkos::fmin( nuclear_charge, Kokkos::fmax( 0.0, charge ) );
}

} // namespace physics
} // namespace heliosk

#endif // end HELIOSK_PHYSICS_IONIZATION_HPP

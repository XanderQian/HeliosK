//---------------------------------------------------------------------------//
/*!
  \file stiffened_gas.hpp
  \brief Stiffened-gas thermodynamics and ionization of a single material.

  The sharp-interface solver evolves each material separately. The
  pressure-equilibrium solver uses the same material data in its mixture EOS.
*/
#ifndef HELIOSK_MODEL_EOS_STIFFENED_GAS_HPP
#define HELIOSK_MODEL_EOS_STIFFENED_GAS_HPP

#include <cmath>

#include <Kokkos_Core.hpp>

#include "model/conservation_laws.hpp"
#include "physics/ionization.hpp"

namespace heliosk
{
namespace model
{

struct StiffenedMaterial
{
    Scalar gamma = 1.4;
    Scalar pressure_offset = 0.0;
    Scalar heat_capacity = 1.0;
    Scalar atomic_mass_A = 1.0;
    Scalar ionization_Z = 0.0;
    physics::IonizationModel ionization_model = physics::IonizationModel::Fixed;
    int atomic_number = 0;

    KOKKOS_INLINE_FUNCTION Scalar meanCharge( Scalar density,
                                              Scalar temperature ) const
    {
        if ( ionization_model == physics::IonizationModel::Neutral )
            return 0.0;
        if ( ionization_model == physics::IonizationModel::ThomasFermi )
            return physics::thomasFermiCharge( density, temperature,
                                               atomic_mass_A, atomic_number );
        return ionization_Z;
    }
};

namespace eos
{
//! p = (gamma - 1) rho e - gamma p_inf.
struct StiffenedGas
{
    using Params = StiffenedMaterial;

    static bool valid( const Params& m ) noexcept
    {
        return std::isfinite( m.gamma ) && m.gamma > 1.0 &&
               std::isfinite( m.pressure_offset ) && m.pressure_offset >= 0.0 &&
               std::isfinite( m.heat_capacity ) && m.heat_capacity > 0.0 &&
               std::isfinite( m.atomic_mass_A ) && m.atomic_mass_A > 0.0 &&
               std::isfinite( m.ionization_Z ) && m.ionization_Z >= 0.0 &&
               ( m.ionization_model != physics::IonizationModel::ThomasFermi ||
                 ( m.atomic_number >= 1 && m.atomic_number <= 118 ) );
    }

    //! Strictly positive acoustic pressure permits liquid tension.
    KOKKOS_INLINE_FUNCTION static bool
    admissiblePressure( Scalar p, const Params& m, Scalar minimum ) noexcept
    {
        const Scalar shifted = p + m.pressure_offset;
        return Kokkos::isfinite( shifted ) && shifted > minimum;
    }

    //! Keep rho e = p_inf exactly at the zero-sound-speed boundary.
    KOKKOS_INLINE_FUNCTION static Scalar
    internalEnergy( Scalar, Scalar p, const Params& m ) noexcept
    {
        return m.pressure_offset +
               ( p + m.pressure_offset ) / ( m.gamma - 1.0 );
    }
    KOKKOS_INLINE_FUNCTION static Scalar pressure( Scalar, Scalar rhoe,
                                                   const Params& m ) noexcept
    {
        return ( m.gamma - 1.0 ) * ( rhoe - m.pressure_offset ) -
               m.pressure_offset;
    }
    KOKKOS_INLINE_FUNCTION static Scalar
    soundSpeedSquared( Scalar rho, Scalar p, const Params& m ) noexcept
    {
        return m.gamma * ( p + m.pressure_offset ) / rho;
    }
};

} // namespace eos
} // namespace model
} // namespace heliosk

#endif // end HELIOSK_MODEL_EOS_STIFFENED_GAS_HPP

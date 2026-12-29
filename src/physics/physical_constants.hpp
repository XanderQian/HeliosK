//---------------------------------------------------------------------------//
/*! \file physical_constants.hpp
    \brief SI constants used by material, ionization and laser models. */
#ifndef HELIOSK_PHYSICS_PHYSICAL_CONSTANTS_HPP
#define HELIOSK_PHYSICS_PHYSICAL_CONSTANTS_HPP
namespace heliosk
{
namespace physics
{
inline constexpr double light_speed = 299792458.0;
inline constexpr double electron_mass = 9.1093837139e-31;
inline constexpr double elementary_charge = 1.602176634e-19;
inline constexpr double boltzmann = 1.380649e-23;
inline constexpr double atomic_mass = 1.66053906892e-27;
inline constexpr double tin_atomic_weight = 118.69; //!< SnPTE01 material.
inline constexpr double vacuum_permittivity = 8.8541878188e-12;
inline constexpr double hbar = 1.054571817e-34;
inline constexpr double pi = 3.14159265358979323846;
} // namespace physics
} // namespace heliosk

#endif // end HELIOSK_PHYSICS_PHYSICAL_CONSTANTS_HPP

//---------------------------------------------------------------------------//
/*!
  \file diagnostics.hpp
  \brief Cell diagnostics shared by laser heating and Silo output.
*/
#ifndef HELIOSK_LASER_DIAGNOSTICS_HPP
#define HELIOSK_LASER_DIAGNOSTICS_HPP

#include "math/precision.hpp"
#include <Kokkos_Core.hpp>
#include <array>
#include <string>

namespace heliosk
{
namespace laser
{
using DiagnosticView =
    Kokkos::View<Scalar***, Kokkos::LayoutRight,
                 Kokkos::DefaultExecutionSpace::memory_space>;
inline constexpr int num_diagnostics = 6;
inline const std::array<std::string, num_diagnostics> diagnostic_names{
    "laser_depo", "laser_energy_density", "ne", "Te", "ne_over_nc", "Z_eff" };

} // namespace laser
} // namespace heliosk

#endif // end HELIOSK_LASER_DIAGNOSTICS_HPP

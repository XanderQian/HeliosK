//---------------------------------------------------------------------------//
/*!
  \file config.hpp
  \brief Project-wide compile-time solver policy selection.

  The active physics/numerics/output policies are fixed at compile time here
  so high-level driver classes (Solver) stay non-templated with clean
  header/source separation. Scalar precision and spatial dimension are
  configured separately in types.hpp. Changing any option below requires
  recompiling.
*/
#ifndef HELIOSK_CONFIG_POLICIES_HPP
#define HELIOSK_CONFIG_POLICIES_HPP

#include <Kokkos_Core.hpp>

#include "types.hpp"

#include "hydro/reconstruction/linear.hpp"
#include "hydro/reconstruction/upwind.hpp"
#include "hydro/reconstruction/weno.hpp"
#include "hydro/riemann/hll.hpp"
#include "hydro/riemann/hllc.hpp"
#include "hydro/riemann/hlle.hpp"
#include "hydro/riemann/wavespeed/pvrs.hpp"
#include "hydro/riemann/wavespeed/roe_average.hpp"
#include "hydro/soundspeed/adiabatic.hpp"
#include "io/write_policy.hpp"
#include "model/eos/idealgas.hpp"
#include "model/euler_model.hpp"
#include "time_integrator/explicit_euler.hpp"
#include "time_integrator/ssprk3.hpp"

namespace heliosk
{

//! Array memory layout and device memory space for structured fields.
using LayoutType = Kokkos::LayoutRight;
using MemorySpace = Kokkos::DefaultExecutionSpace::memory_space;

//! Equation of state and physical conservation model.
using EOSType = model::eos::IdealGas;
using ModelType = model::EulerModel<EOSType>;
using EOSParams = ModelType::Params;

//! Acoustic closure, wave-speed estimate, and Riemann solver.
using SoundSpeedType = hydro::Adiabatic<ModelType>;
using WaveSpeedType = riemann::PVRS<ModelType, SoundSpeedType>;
// using WaveSpeedType = riemann::RoeAverage<ModelType, SoundSpeedType>;
using RiemannType = riemann::HLLC<ModelType, WaveSpeedType>;
// using RiemannType = riemann::HLLE<ModelType, WaveSpeedType>;
// using RiemannType = riemann::HLL<ModelType, WaveSpeedType>;

//! Cell-to-face spatial reconstruction scheme.
using ReconstructorType = hydro::Weno5;
// using ReconstructorType = hydro::UpwindLinear<5>;
// using ReconstructorType = hydro::UpwindLinear<3>;
// using ReconstructorType = hydro::Linear;

//! Explicit ODE time integrator.
using IntegratorType = time_integrator::SSPRK3;
// using IntegratorType = time_integrator::ExplicitEuler;

//! Plotfile variable selection policy.
using WritePolicy = io::Primitive<ModelType>;
// using WritePolicy = io::Conservative<ModelType>;
// using WritePolicy = io::Debug<ModelType, SoundSpeedType>;

} // namespace heliosk

#endif // end HELIOSK_CONFIG_POLICIES_HPP

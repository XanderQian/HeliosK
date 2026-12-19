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

#include <algorithm>

#include <Kokkos_Core.hpp>

#include "types.hpp"

#include "hydro/reconstruction/linear.hpp"
#include "hydro/reconstruction/teno5.hpp"
#include "hydro/reconstruction/teno6.hpp"
#include "hydro/reconstruction/upwind.hpp"
#include "hydro/reconstruction/weno1.hpp"
#include "hydro/reconstruction/weno3.hpp"
#include "hydro/reconstruction/weno5.hpp"
#include "hydro/reconstruction/weno6cu.hpp"
#include "hydro/reconstruction/weno7.hpp"
#include "hydro/reconstruction/weno9.hpp"
#include "hydro/riemann/hll.hpp"
#include "hydro/riemann/hllc.hpp"
#include "hydro/riemann/hlle.hpp"
#include "hydro/riemann/lowmach.hpp"
#include "hydro/riemann/wavespeed/pvrs.hpp"
#include "hydro/riemann/wavespeed/roe_average.hpp"
#include "hydro/soundspeed/adiabatic.hpp"
#include "io/write_policy.hpp"
#include "model/eos/idealgas.hpp"
#include "model/euler_model.hpp"
#include "model/ns_model.hpp"
#include "model/sharp_interface_model.hpp"
#include "model/two_phase_model.hpp"
#include "time_integrator/explicit_euler.hpp"
#include "time_integrator/ssprk3.hpp"

namespace heliosk
{

//! Array memory layout and device memory space for structured fields.
using LayoutType = Kokkos::DefaultExecutionSpace::array_layout;
using MemorySpace = Kokkos::DefaultExecutionSpace::memory_space;

//! Equation of state and physical conservation model. The Euler build is
//! the default zero-viscosity-overhead configuration; configuring CMake with
//! HELIOSK_MODEL=navier_stokes selects the independent compressible
//! Navier-Stokes model and its runtime transport coefficients.
#if defined( HELIOSK_MODEL_SHARP_INTERFACE )
using EOSType = model::SharpInterfaceEOS;
using ModelType = model::SharpInterfaceModel;
#elif defined( HELIOSK_MODEL_TWO_PHASE )
using EOSType = model::TwoPhaseEOS;
using ModelType = model::TwoPhaseModel;
#else
using EOSType = model::eos::IdealGas;
#ifdef HELIOSK_MODEL_NAVIER_STOKES
using ModelType = model::NSModel<EOSType>;
#else
using ModelType = model::EulerModel<EOSType>;
#endif
#endif
using EOSParams = ModelType::Params;

//! Acoustic closure, wave-speed estimate, and Riemann solver.
using SoundSpeedType = hydro::Adiabatic<ModelType>;
#if defined( HELIOSK_MODEL_TWO_PHASE ) ||                                      \
    defined( HELIOSK_MODEL_SHARP_INTERFACE )
using WaveSpeedType = riemann::RoeAverage<ModelType, SoundSpeedType>;
using RiemannType = riemann::HLLC<ModelType, WaveSpeedType>;
#else
using WaveSpeedType = riemann::PVRS<ModelType, SoundSpeedType>;
// using WaveSpeedType = riemann::RoeAverage<ModelType, SoundSpeedType>;
using RiemannType =
    riemann::HLLC<ModelType, WaveSpeedType, riemann::LowMachOn<0.1>>;
#endif
// using RiemannType = riemann::HLLE<ModelType, WaveSpeedType>;
// using RiemannType = riemann::HLL<ModelType, WaveSpeedType>;
// Low-Mach dissipation correction (HLLC-LM, Fleischmann et al. JCP 2020):
// pass riemann::LowMachOn<ma_limit> as third template argument to any of
// the solvers above, e.g.
// using RiemannType =
//     riemann::HLLC<ModelType, WaveSpeedType, riemann::LowMachOn<0.1>>;
// Default (no third argument) is riemann::LowMachOff: the scaling
// constant-folds away entirely (zero overhead, uncorrected fluxes).
// Intended for low-Mach viscous cases; keep off
// for shock-dominated problems (carbuncle/post-shock oscillation risk).

//! Cell-to-face spatial reconstruction scheme.
// using ReconstructorType = hydro::Weno5JS;
// using ReconstructorType = hydro::Weno5Z;
#if defined( HELIOSK_MODEL_TWO_PHASE ) &&                                      \
    defined( HELIOSK_TWO_PHASE_RECONSTRUCTION )
using ReconstructorType = hydro::HELIOSK_TWO_PHASE_RECONSTRUCTION;
#elif defined( HELIOSK_MODEL_TWO_PHASE ) ||                                    \
    defined( HELIOSK_MODEL_SHARP_INTERFACE )
using ReconstructorType = hydro::Weno1;
#else
using ReconstructorType = hydro::Weno7JS;
#endif
// using ReconstructorType = hydro::Weno7Z;
// using ReconstructorType = hydro::Weno9JS;
// using ReconstructorType = hydro::Weno3Z;
// using ReconstructorType = hydro::Weno3JS;
// using ReconstructorType = hydro::Weno3N;
// using ReconstructorType = hydro::Weno3FP;
// using ReconstructorType = hydro::Weno6CU;
// using ReconstructorType = hydro::Weno6CUM1;
// using ReconstructorType = hydro::Weno6CUM2;
// using ReconstructorType = hydro::Weno1;
// using ReconstructorType = hydro::Teno5;
// using ReconstructorType = hydro::Teno5A;
// using ReconstructorType = hydro::Teno6;
// using ReconstructorType = hydro::Teno6A;
// using ReconstructorType = hydro::UpwindLinear<5>;
// using ReconstructorType = hydro::UpwindLinear<3>;
// using ReconstructorType = hydro::Linear;

#ifdef HELIOSK_MODEL_TWO_PHASE
//! Curvature at both cells adjacent to a face requires two ghost layers.
inline constexpr int two_phase_halo_width =
    std::max( 2, ReconstructorType::requiredNumGhost() );
#endif

//! Explicit ODE time integrator.
using IntegratorType = time_integrator::SSPRK3;
// using IntegratorType = time_integrator::ExplicitEuler;

//! Plotfile variable selection policy.
using WritePolicy = io::Primitive<ModelType>;
// using WritePolicy = io::Conservative<ModelType>;
// using WritePolicy = io::Debug<ModelType, SoundSpeedType>;

} // namespace heliosk

#endif // end HELIOSK_CONFIG_POLICIES_HPP

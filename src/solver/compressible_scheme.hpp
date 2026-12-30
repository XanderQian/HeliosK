//---------------------------------------------------------------------------//
/*!
  \file compressible_scheme.hpp
  \brief Equations, fluxes, reconstruction and time integration for compressible
  flow.

  The numerical scheme and output variables are selected at compile time.
  The conservation laws and state layout are defined in compressible_state.hpp.
*/
#ifndef HELIOSK_SOLVER_COMPRESSIBLE_SCHEME_HPP
#define HELIOSK_SOLVER_COMPRESSIBLE_SCHEME_HPP

#include <algorithm>

#include "hydro/acoustics/adiabatic.hpp"
#include "hydro/reconstruction/characteristic.hpp"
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
#include "hydro/riemann/all_speed_hllc.hpp"
#include "hydro/riemann/entropy_flux.hpp"
#include "hydro/riemann/hll.hpp"
#include "hydro/riemann/hllc.hpp"
#include "hydro/riemann/low_mach.hpp"
#include "hydro/riemann/wave_speed/pvrs.hpp"
#include "hydro/riemann/wave_speed/roe_average.hpp"
#include "io/flow_variables.hpp"
#include "model/compressible_state.hpp"
#include "time_integrator/explicit_runge_kutta.hpp"

namespace heliosk
{

//! Acoustic closure, wave-speed estimate, and Riemann solver.
using SoundSpeedType = hydro::Adiabatic<ModelType>;
#if defined( HELIOSK_MODEL_FEOS ) || defined( HELIOSK_MODEL_TWO_PHASE ) ||     \
    defined( HELIOSK_MODEL_SHARP_INTERFACE ) ||                                \
    defined( HELIOSK_MODEL_SHARP_CUT_CELL )
using WaveSpeedType = riemann::RoeAverage<ModelType, SoundSpeedType>;
using RiemannType = riemann::HLLC<ModelType, WaveSpeedType>;
#elif defined( HELIOSK_GAS_FLUX )
using RiemannType = riemann::HELIOSK_GAS_FLUX<ModelType>;
#else
using WaveSpeedType = riemann::PVRS<ModelType, SoundSpeedType>;
using RiemannType =
    riemann::HLLC<ModelType, WaveSpeedType, riemann::LowMachOn<0.1>>;
#endif
//! Cell-to-face spatial reconstruction scheme.
#if defined( HELIOSK_MODEL_TWO_PHASE ) &&                                      \
    defined( HELIOSK_TWO_PHASE_RECONSTRUCTION )
using ReconstructorType = hydro::HELIOSK_TWO_PHASE_RECONSTRUCTION;
#elif defined( HELIOSK_MODEL_SHARP_INTERFACE ) ||                              \
    defined( HELIOSK_MODEL_SHARP_CUT_CELL )
using ReconstructorType = hydro::HELIOSK_SHARP_RECONSTRUCTION;
#elif defined( HELIOSK_MODEL_TWO_PHASE ) || defined( HELIOSK_MODEL_FEOS )
//! Keep the tabulated cell thermodynamics together on each side of a face.
using ReconstructorType = hydro::Weno1;
#elif defined( HELIOSK_GAS_RECONSTRUCTION )
using ReconstructorType = hydro::HELIOSK_GAS_RECONSTRUCTION;
#else
using ReconstructorType = hydro::Weno7JS;
#endif
#ifdef HELIOSK_MODEL_TWO_PHASE
//! Curvature at both cells adjacent to a face requires two ghost layers.
inline constexpr int two_phase_halo_width =
    std::max( 2, ReconstructorType::requiredNumGhost() );
#elif defined( HELIOSK_MODEL_SHARP_CUT_CELL )
//! Two ghost layers for ENO and one extra donor for a swept face.
inline constexpr int sharp_halo_width =
    std::max( 3, ReconstructorType::requiredNumGhost() + 1 );
#elif defined( HELIOSK_MODEL_SHARP_INTERFACE )
//! The outermost ghost state on a face stencil needs its own donor stencil.
inline constexpr int sharp_halo_width =
    2 * std::max( 2, ReconstructorType::requiredNumGhost() );
#endif

//! Explicit ODE time integrator.
using IntegratorType = time_integrator::SSPRK3;

//! Plotfile variable selection policy.
#ifdef HELIOSK_MODEL_FEOS
using WritePolicy = io::Equilibrium<ModelType>;
#else
using WritePolicy = io::Primitive<ModelType>;
#endif

} // namespace heliosk

#endif // end HELIOSK_SOLVER_COMPRESSIBLE_SCHEME_HPP

//---------------------------------------------------------------------------//
/*!
  \file compressible_state.hpp
  \brief Active conservation laws, material parameters and conserved cell field.

  Hydrodynamics, laser deposition and input share the same state independently
  of the face reconstruction, Riemann solver and time integrator.
*/
#ifndef HELIOSK_MODEL_COMPRESSIBLE_STATE_HPP
#define HELIOSK_MODEL_COMPRESSIBLE_STATE_HPP

#include "math/precision.hpp"
#include "mesh/field.hpp"
#include "mesh/mesh.hpp"
#ifdef HELIOSK_MODEL_FEOS
#include "model/eos/feos.hpp"
#endif
#include "model/eos/ideal_gas.hpp"
#include "model/euler_model.hpp"
#include "model/navier_stokes_model.hpp"
#include "model/sharp_interface_model.hpp"
#include "model/two_phase_model.hpp"
#ifdef HELIOSK_MODEL_SHARP_CUT_CELL
#include "model/cut_cell_model.hpp"
#endif

namespace heliosk
{
//! Array memory layout and device memory space for structured fields.
using LayoutType = Kokkos::DefaultExecutionSpace::array_layout;
using MemorySpace = Kokkos::DefaultExecutionSpace::memory_space;

//! Conservation laws and material parameters selected for this build.
#if defined( HELIOSK_MODEL_SHARP_CUT_CELL )
using EOSType = model::CutCellEOS;
using ModelType = model::CutCellModel;
#elif defined( HELIOSK_MODEL_SHARP_INTERFACE )
using EOSType = model::SharpInterfaceEOS;
using ModelType = model::SharpInterfaceModel;
#elif defined( HELIOSK_MODEL_TWO_PHASE )
using EOSType = model::TwoPhaseEOS;
using ModelType = model::TwoPhaseModel;
#elif defined( HELIOSK_MODEL_FEOS )
using EOSType = model::eos::Feos;
using ModelType = model::EulerModel<EOSType>;
#else
using EOSType = model::eos::IdealGas;
#ifdef HELIOSK_MODEL_NAVIER_STOKES
using ModelType = model::NavierStokesModel<EOSType>;
#else
using ModelType = model::EulerModel<EOSType>;
#endif
#endif
using EOSParams = ModelType::Params;

using FlowMesh = mesh::Mesh<Scalar, Dim>;
using ConservedField =
    mesh::Field<Scalar, Dim, ModelType::ConservedIndex::ncons>;

} // namespace heliosk

#endif // end HELIOSK_MODEL_COMPRESSIBLE_STATE_HPP

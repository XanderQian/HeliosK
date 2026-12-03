#ifndef HELIOSK_EQUATION_RHS_HPP
#define HELIOSK_EQUATION_RHS_HPP

#include "equation/euler_rhs.hpp"

namespace heliosk
{
namespace equation
{

//---------------------------------------------------------------------------//
/*!
  \file rhs.hpp
  \brief Model-dispatched spatial right-hand side entry point.

  Dispatches to the model-specific finite-volume discretization via
  if constexpr so additional models (e.g. two-phase) slot in here without
  changing time integrators or the run driver.
*/
template <class ModelType, class ReconstructorType, class RiemannType,
          class CellFieldType, class MeshType>
void computeRHS( CellFieldType& rhs, const CellFieldType& state,
                 FaceFluxWorkspace<CellFieldType>& workspace,
                 const MeshType& mesh,
                 const typename ModelType::Params& params )
{
    static_assert( model::IsEulerModel<ModelType>::value,
                   "computeRHS: no RHS implementation for ModelType" );
    computeEulerRHS<ModelType, ReconstructorType, RiemannType>(
        rhs, state, workspace, mesh, params );
}

} // namespace equation
} // namespace heliosk

#endif // end HELIOSK_EQUATION_RHS_HPP

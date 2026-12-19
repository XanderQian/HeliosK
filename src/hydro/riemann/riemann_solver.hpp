//---------------------------------------------------------------------------//
/*! \file riemann_solver.hpp
    \brief Numerical flux and normal velocity at one cell face.
*/
#ifndef HELIOSK_HYDRO_RIEMANN_RIEMANN_SOLVER_HPP
#define HELIOSK_HYDRO_RIEMANN_RIEMANN_SOLVER_HPP

#include <concepts>

#include "math/precision.hpp"
#include "model/conservation_laws.hpp"

namespace heliosk
{
namespace riemann
{

//! Both overloads use reconstructed primitive states. The second also
//! returns the velocity used to advect the volume fraction.
template <class Solver, class Model>
concept RiemannSolver =
    model::PhysicalModel<Model> &&
    std::same_as<typename Solver::ModelType, Model> &&
    std::same_as<typename Solver::Params, typename Model::Params> &&
    requires( const typename Model::Params& params, const Scalar* left,
              const Scalar* right, int dir, Scalar* flux,
              Scalar& normal_velocity ) {
        {
            Solver::solve( params, left, right, dir, flux )
        } -> std::same_as<void>;
        {
            Solver::solve( params, left, right, dir, flux, normal_velocity )
        } -> std::same_as<void>;
    };

} // namespace riemann
} // namespace heliosk

#endif // end HELIOSK_HYDRO_RIEMANN_RIEMANN_SOLVER_HPP

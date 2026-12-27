//---------------------------------------------------------------------------//
/*!
  \file pressure_multigrid.hpp
  \brief Additive geometric multigrid for the composite pressure equation.
*/
#ifndef HELIOSK_VOF_PRESSURE_MULTIGRID_HPP
#define HELIOSK_VOF_PRESSURE_MULTIGRID_HPP

#include "vof/pressure_projection.hpp"

namespace heliosk
{
namespace vof
{
//---------------------------------------------------------------------------//
/*!
  \brief Symmetric pressure correction on nested octree cells.

  Each coarsening joins eight siblings. Prolongation P copies an aggregate
  pressure to its children. Its transpose sums integrated residuals. Every
  coarse operator is the Galerkin product P^T A P with the current face
  conductances. Additive correction lets all coarse grids relax in parallel.
*/
class PressureMultigrid
{
  public:
    using ExecutionSpace = Kokkos::DefaultExecutionSpace;
    using Values = PressureProjection::Values;

    //! Rebuild the geometric hierarchy after a change of leaf topology.
    void
    build( const Mesh& mesh,
           const PressureProjection::Neighbors::host_mirror_type& neighbor,
           const std::vector<PressureProjection::CoarseFace>& transitions );

    //! Refresh the pressure conductances after each density update.
    void update( const ExecutionSpace& exec, const Values& diagonal,
                 const PressureProjection::Weights& weight );

    //! Return the corrected residual and its inner product on the device.
    void apply( const ExecutionSpace& exec, const Values& residual,
                const Values& z, const Kokkos::View<Scalar>& rz ) const;

  private:
    std::vector<int> _offset;
    Kokkos::View<int**> _ancestor;
    Kokkos::View<int* [8]> _child;
    Kokkos::View<int*> _row, _column, _first, _face;
    Values _diagonal, _conductance, _inverse, _sum, _correction;
};

} // namespace vof
} // namespace heliosk

#endif // end HELIOSK_VOF_PRESSURE_MULTIGRID_HPP

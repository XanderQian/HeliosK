//---------------------------------------------------------------------------//
/*!
  \file octree_multigrid.hpp
  \brief Composite octree pressure correction with a geometric V-cycle.
*/
#ifndef HELIOSK_LINEAR_SOLVER_OCTREE_MULTIGRID_HPP
#define HELIOSK_LINEAR_SOLVER_OCTREE_MULTIGRID_HPP

#include <array>
#include <vector>

#include "linear_solver/multigrid.hpp"

namespace heliosk
{
namespace linear
{
//---------------------------------------------------------------------------//
/*!
  \brief Single-rank V-cycle for a cell-integrated elliptic operator.

  The leaf operator retains the finite-volume stencil. Eight cells per
  aggregate give a piecewise constant first prolongation and a graph
  Laplacian on the next grid, even across 2:1 interfaces.
*/
class OctreeMultigrid
{
  public:
    using ExecutionSpace = Kokkos::DefaultExecutionSpace;

    //! Build from the uncompressed cell adjacency once per mesh.
    void build( const std::array<int, 3>& n,
                const std::vector<std::array<int, 4>>& leaves,
                const Neighbors::host_mirror_type& neighbor,
                const std::vector<CoarseFace>& transitions,
                MultigridOptions options );

    /*!
      \brief Rebuild coefficients in place, preserving the mesh and sparsity.
      \param stencil Cell-integrated operator. Omit the reaction field for
      pure diffusion. A nonnegative reaction that is positive somewhere
      removes the constant null space.
      \param dirichlet True if any physical face has a positive Dirichlet
      conductance. Only periodic and Neumann faces leave the null space.
    */
    void update( const EllipticOperator& stencil, bool dirichlet = false );

    //! Apply the symmetric cycle and compute the PCG inner product.
    void apply( const ExecutionSpace& exec, const Values& residual,
                const Values& z, const Kokkos::View<Scalar>& rz ) const;

  private:
    MultigridOptions _options;
    EllipticOperator _stencil;
    Multigrid _coarse;
    int _stride_x = 0, _stride_y = 0;
    Kokkos::View<int*> _corner, _parent, _face;
    Values _conductance, _inverse, _smoothed, _restricted, _correction;
};

} // namespace linear
} // namespace heliosk

#endif // end HELIOSK_LINEAR_SOLVER_OCTREE_MULTIGRID_HPP

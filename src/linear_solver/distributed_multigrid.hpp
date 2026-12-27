//---------------------------------------------------------------------------//
/*!
  \file distributed_multigrid.hpp
  \brief Distributed symmetric multigrid for reaction and diffusion.
*/
#ifndef HELIOSK_LINEAR_SOLVER_DISTRIBUTED_MULTIGRID_HPP
#define HELIOSK_LINEAR_SOLVER_DISTRIBUTED_MULTIGRID_HPP

#include <array>
#include <vector>

#include <mpi.h>

#include "linear_solver/multigrid.hpp"
#include "mesh/mesh.hpp"

namespace heliosk
{
namespace linear
{

//---------------------------------------------------------------------------//
/*!
  \brief Host V-cycle on an octree partitioned into contiguous MPI leaf ranges.

  Each rank relaxes its own cells and sums integrated residuals over groups
  of eight siblings. Only the resulting coarse graph and coarse vectors are
  gathered onto rank zero. The transpose scatter prolongs coarse corrections
  back to their original owners. The fine solve and outer PCG exchange only
  adjacent rows and evaluate the interior while those values are in flight.
*/
class DistributedMultigrid
{
  public:
    DistributedMultigrid( const mesh::Mesh<Scalar, 3>& mesh,
                          EllipticOperator stencil, MultigridOptions options,
                          const std::vector<int>& imports,
                          const std::vector<int>& exports,
                          const std::vector<int>& begin_import,
                          const std::vector<int>& begin_export,
                          const std::vector<int>& ghost,
                          const std::vector<int>& source );

    //! Refresh relaxation and Galerkin coefficients after a density change.
    void update();

    //! Compute z = M^{-1} r and return the global r^T z.
    Scalar apply( const Values& residual, const Values& z );

    //! Compute A p and return the global p^T A p.
    Scalar energy( const Values& direction, const Values& ap );

  private:
    void multiply( const Values& x, const Values& ax );

    MPI_Comm _comm;
    int _rank, _owned, _stride_x, _stride_y;
    EllipticOperator _stencil;
    MultigridOptions _options;
    Values _inverse, _correction, _action;
    std::vector<int> _ghost, _source, _interior, _boundary;
    std::vector<std::array<int, 3>> _imports, _exports;
    std::vector<MPI_Request> _requests;
    std::vector<Scalar> _incoming, _outgoing;

    std::vector<int> _parent, _face;
    std::vector<int> _count, _offset, _edge_count, _edge_offset;
    std::vector<Scalar> _local_rhs, _local_correction, _local_conductance;
    Values _rhs, _solution, _conductance, _reaction;
    Multigrid _coarse;
};

} // namespace linear
} // namespace heliosk

#endif // end HELIOSK_LINEAR_SOLVER_DISTRIBUTED_MULTIGRID_HPP

//---------------------------------------------------------------------------//
/*!
  \file hypre_solver.hpp
  \brief HYPRE ParCSR representation of the composite finite-volume system.
*/
#ifndef HELIOSK_LINEAR_SOLVER_HYPRE_SOLVER_HPP
#define HELIOSK_LINEAR_SOLVER_HYPRE_SOLVER_HPP

#include <vector>

#include <HYPRE.h>
#include <HYPRE_IJ_mv.h>
#include <HYPRE_parcsr_ls.h>
#include <mpi.h>

#include "linear_solver/elliptic_operator.hpp"

namespace heliosk
{
namespace linear
{
//---------------------------------------------------------------------------//
/*!
  \brief Solve A dx = r with HYPRE PCG preconditioned by BoomerAMG.

  The row partition follows Cabana's global leaf order. The sparsity pattern
  is fixed until regridding. Variable density changes the coefficients at
  each projection, so each solve refreshes the matrix and AMG hierarchy.
*/
class HypreSolver
{
  public:
    ~HypreSolver();
    HypreSolver( const HypreSolver& ) = delete;
    HypreSolver& operator=( const HypreSolver& ) = delete;

    HypreSolver( MPI_Comm comm, long long first, long long total,
                 const Neighbors::host_mirror_type& neighbor,
                 const std::vector<CoarseFace>& transitions,
                 const std::vector<long long>& remote_cells,
                 const Values& residual );

    int solve( const EllipticOperator& op, Scalar absolute_tolerance,
               int max_iterations );

    const Values& correction() const { return _solution.values; }

  private:
    HypreSolver() = default;

    //! IJ shells borrow Kokkos allocations in the active memory space.
    struct Vector
    {
        Values values;
        HYPRE_IJVector ij = nullptr;
        HYPRE_ParVector par = nullptr;

        void bind( MPI_Comm comm, HYPRE_BigInt first, const Values& x );
        ~Vector();
    };

    Vector _rhs, _solution;
    HYPRE_IJMatrix _matrix = nullptr;
    HYPRE_Solver _pcg = nullptr, _amg = nullptr;
    Kokkos::View<HYPRE_BigInt*> _rows, _columns, _remote_cells;
    Kokkos::View<int*> _counts, _offsets;
    Values _coefficients;
};
} // namespace linear
} // namespace heliosk

#endif // end HELIOSK_LINEAR_SOLVER_HYPRE_SOLVER_HPP

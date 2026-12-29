//---------------------------------------------------------------------------//
/*!
  \file multigrid.hpp
  \brief Symmetric geometric V-cycles on nested cell aggregates.
*/
#ifndef HELIOSK_LINEAR_SOLVER_MULTIGRID_HPP
#define HELIOSK_LINEAR_SOLVER_MULTIGRID_HPP

#include "linear_solver/elliptic_operator.hpp"
#include <array>
#include <vector>

namespace heliosk
{
namespace linear
{
//---------------------------------------------------------------------------//
/*!
  \brief Galerkin hierarchy for an integrated diffusion operator.

  Build once per mesh. Each edge couples two cells with one nonnegative
  conductance. Parallel edges are summed. A diagonal term may include
  integrated reaction or Dirichlet boundary contributions. Without that
  term the connected graph has a constant null space.

  Start inside each leaf block, then coarsen the octree and the base
  lattice. The choice of aggregate is geometric. The weights of the
  interpolation and of P^T A P track the physical coefficients.
*/
class Multigrid
{
  public:
    using ExecutionSpace = Kokkos::DefaultExecutionSpace;
    using Indices = Kokkos::View<int*>;
    using Leaf = std::array<int, 4>;
    using Edge = std::array<int, 2>;

    //! Leaf coordinates are (level,x,y,z). Cell ordering is z-fastest.
    void build( const std::array<int, 3>& cells_per_block,
                const std::vector<Leaf>& leaves, const std::vector<Edge>& edges,
                MultigridOptions options );

    //! Reassemble all Galerkin products in place on the execution device.
    void update( const Values& conductance, const Values& reaction = {} );

    void apply( const ExecutionSpace& exec, const Values& rhs,
                const Values& correction ) const;
    void apply( const Values& rhs, const Values& correction ) const
    {
        apply( ExecutionSpace{}, rhs, correction );
    }

    //! Nonzero coefficients in compressed rows, including the diagonal.
    struct Matrix
    {
        Indices row, column;
        Values value;
        //! Evaluate the row sum and combine it with the current iterate.
        template <class Result>
        void apply( const ExecutionSpace& exec, const char* label,
                    const Values& x, Result result ) const;
    };

    //! Products contributing to each nonzero of a sparse matrix product.
    struct Product
    {
        Indices first, left, right;
        //! Nonempty for equal-length groups. first then holds output indices.
        Indices group;
        void evaluate( const Values& a, const Values& b,
                       const Values& result ) const;
    };

  private:
    struct Level
    {
        Matrix a, prolongation, restriction;
        Product action, galerkin;
        Indices interpolation, transpose;
        Values ap, rhs, x, next, residual, inverse;
    };
    MultigridOptions _options;
    std::vector<Level> _levels;
    Indices _first, _edge;
    Kokkos::View<Scalar**> _bottom;
    Kokkos::View<int> _anchored{ "multigrid_anchored" };
};
} // namespace linear
} // namespace heliosk

#endif // end HELIOSK_LINEAR_SOLVER_MULTIGRID_HPP

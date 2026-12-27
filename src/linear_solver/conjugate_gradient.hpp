//---------------------------------------------------------------------------//
/*!
  \file conjugate_gradient.hpp
  \brief Preconditioned conjugate gradients with a physical stopping norm.
*/
#ifndef HELIOSK_LINEAR_SOLVER_CONJUGATE_GRADIENT_HPP
#define HELIOSK_LINEAR_SOLVER_CONJUGATE_GRADIENT_HPP

#include <cmath>
#include <limits>

#include "linear_solver/elliptic_operator.hpp"

namespace heliosk
{
namespace linear
{
//---------------------------------------------------------------------------//
// Keep device functors independent of the host-side MPI and solver callables.
struct ConjugateDirection
{
    Values direction, z;
    Scalar beta;

    KOKKOS_INLINE_FUNCTION void operator()( int i ) const
    {
        direction( i ) = beta == 0 ? z( i ) : z( i ) + beta * direction( i );
    }
};

template <class Measure>
struct ConjugateStep
{
    Values x, r, direction, ap;
    Scalar alpha;
    Measure measure;

    KOKKOS_INLINE_FUNCTION void operator()( int i, Scalar& peak ) const
    {
        x( i ) += alpha * direction( i );
        r( i ) -= alpha * ap( i );
        const Scalar value = measure( i, r( i ) );
        peak = Kokkos::isfinite( value )
                   ? Kokkos::max( peak, value )
                   : std::numeric_limits<Scalar>::infinity();
    }
};

//---------------------------------------------------------------------------//
/*!
  \brief Host-controlled PCG on the owned entries of a distributed field.

  The caller provides the initial residual and its global norm. The search
  direction may include halo entries. All iterates and the preconditioner
  reuse storage across solves.

  \param precondition Write z = M^(-1) r and return global r dot z.
  \param energy Write ap = A direction and return global direction dot ap.
  \param measure Evaluate the local nonnegative norm contribution (i, r_i).
  \param maximum Reduce a local maximum across ranks.
  \param refresh Recompute r = b - A x and return its true global norm.
  \return Number of iterations on convergence, -1 otherwise.
*/
template <class Precondition, class Energy, class Measure, class Maximum,
          class Refresh>
int conjugateGradient( int owned, const Values& x, const Values& r,
                       const Values& z, const Values& direction,
                       const Values& ap, Scalar tolerance, int max_iterations,
                       Scalar& error, Precondition precondition, Energy energy,
                       Measure measure, Maximum maximum, Refresh refresh )
{
    if ( error <= tolerance )
        return 0;
    Scalar previous = 0;
    for ( int it = 1; it <= max_iterations && std::isfinite( error ); ++it )
    {
        const Scalar rz = precondition();
        if ( !( rz > 0 ) || !std::isfinite( rz ) )
            break;
        const Scalar beta = previous > 0 ? rz / previous : 0;
        Kokkos::parallel_for( "pcg_direction", owned,
                              ConjugateDirection{ direction, z, beta } );
        const Scalar denominator = energy();
        if ( !( denominator > 0 ) || !std::isfinite( denominator ) )
            break;
        const Scalar alpha = rz / denominator;
        Scalar local;
        Kokkos::parallel_reduce(
            "pcg_update", owned,
            ConjugateStep<Measure>{ x, r, direction, ap, alpha, measure },
            Kokkos::Max<Scalar>( local ) );
        error = maximum( owned == 0 ? 0 : local );
        previous = rz;
        if ( error <= tolerance )
        {
            // The recurrence residual can drift at large coefficient ratios.
            // Restart the search if the true residual still exceeds tolerance.
            error = refresh();
            if ( error <= tolerance )
                return it;
            previous = 0;
        }
    }
    return -1;
}

} // namespace linear
} // namespace heliosk

#endif // end HELIOSK_LINEAR_SOLVER_CONJUGATE_GRADIENT_HPP

//---------------------------------------------------------------------------//
/*!
  \file elliptic_operator.hpp
  \brief Cell-integrated reaction and diffusion on a three-dimensional octree.
*/
#ifndef HELIOSK_LINEAR_SOLVER_ELLIPTIC_OPERATOR_HPP
#define HELIOSK_LINEAR_SOLVER_ELLIPTIC_OPERATOR_HPP

#include <cmath>
#include <numbers>

#include <Kokkos_Core.hpp>

#include "math/precision.hpp"

namespace heliosk
{
namespace linear
{
using heliosk::Scalar;
using Values = Kokkos::View<Scalar*>;
using Neighbors = Kokkos::View<int* [6]>;
using Weights = Kokkos::View<Scalar* [6]>;

//---------------------------------------------------------------------------//
enum class Relaxation
{
    Jacobi,
    Chebyshev
};

enum class Prolongation
{
    Constant,
    Smoothed
};

//! Symmetric V-cycle parameters. Each post-sweep retraces a pre-sweep.
struct MultigridOptions
{
    bool enabled = false;
    bool cuda_graph = true;
    int sweeps = 1;
    Relaxation smoother = Relaxation::Jacobi;
    Prolongation prolongation = Prolongation::Smoothed;

    //! Reciprocal Chebyshev roots over the upper spectrum [1/2,2] of
    //! D^(-1) A. Step zero has the smallest relaxation coefficient.
    Scalar damping( int step ) const
    {
        if ( smoother == Relaxation::Jacobi )
            return 0.8;
        return 1 / ( 1.25 + 0.75 * std::cos( std::numbers::pi * ( step + 0.5 ) /
                                             sweeps ) );
    }
};

//---------------------------------------------------------------------------//
//! The four fine cells share a coarse face with cell a.
struct CoarseFace
{
    int a, b[4];

    KOKKOS_INLINE_FUNCTION Scalar mean( const Values& x ) const
    {
        return 0.25 * ( x( b[0] ) + x( b[1] ) + x( b[2] ) + x( b[3] ) );
    }
};

//---------------------------------------------------------------------------//
/*!
  \brief Integrated cell operator for a u - div(b grad u).

  A positive neighbour is a one-based index, including across periodic
  seams. A negative entry refers to a shared coarse face. Its coarse row
  carries conductance g, each fine row carries -g/4. The resulting face
  energy is g times the squared jump between coarse and mean fine values.

  A physical boundary has neighbour zero. For Dirichlet data set the
  half-cell conductance in weight and add conductance times prescribed
  value to the right-hand side. For Neumann data leave weight zero and
  add the prescribed integral of b grad(u) dot n to the right-hand side.
  Optional reaction entries are cell integrals of a.
*/
struct EllipticOperator
{
    Neighbors neighbor;
    Weights weight;
    Kokkos::View<CoarseFace*> transition;

    // Power-of-two cubic blocks store only the six boundary planes.
    int axis_bits = 0;
    Values reaction;

    KOKKOS_INLINE_FUNCTION int adjacent( int i, int f ) const
    {
        if ( !axis_bits )
            return neighbor( i, f );
        const int shift = ( 2 - f / 2 ) * axis_bits;
        const int stride = 1 << shift;
        const int edge = ( 1 << axis_bits ) - 1;
        const int coord = ( i >> shift ) & edge;
        if ( coord != ( ( f & 1 ) ? edge : 0 ) )
            return i + 1 + ( ( f & 1 ) ? stride : -stride );
        // Remove the normal coordinate from the packed cell index.
        const int slot = ( ( i >> ( shift + axis_bits ) ) << shift ) |
                         ( i & ( stride - 1 ) );
        return neighbor( slot, f );
    }

    //! One row of the reaction diagonal plus B^T W B.
    KOKKOS_INLINE_FUNCTION Scalar apply( int i, const Values& x ) const
    {
        Scalar sum = reaction.data() ? reaction( i ) * x( i ) : 0;
        for ( int f = 0; f < 6; ++f )
        {
            const int other = adjacent( i, f );
            if ( other > 0 )
                sum += weight( i, f ) * ( x( i ) - x( other - 1 ) );
            else if ( other < 0 )
            {
                const auto& face = transition( -other - 1 );
                sum += weight( i, f ) * ( x( face.a ) - face.mean( x ) );
            }
            else
                sum += weight( i, f ) * x( i );
        }
        return sum;
    }
};

} // namespace linear
} // namespace heliosk

#endif // end HELIOSK_LINEAR_SOLVER_ELLIPTIC_OPERATOR_HPP

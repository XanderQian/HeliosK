//---------------------------------------------------------------------------//
/*!
  \file coarse_inverse.hpp
  \brief Direct inverse for small reaction-diffusion systems on the coarsest
  grid.
*/
#ifndef HELIOSK_LINEAR_SOLVER_COARSE_INVERSE_HPP
#define HELIOSK_LINEAR_SOLVER_COARSE_INVERSE_HPP

#include "math/precision.hpp"
#include <Kokkos_Core.hpp>
#include <stdexcept>

namespace heliosk
{
namespace linear
{
//---------------------------------------------------------------------------//
/*!
  \brief Invert a symmetric positive definite coarse operator of order 1 to 16.

  For a pure Neumann operator, ground the last cell and project the inverse
  onto the mean-free space. Set shifted for reaction or Dirichlet terms.
  Leave anchored empty when the shift is known to be positive, or supply
  the device flag when it can vanish.
*/
template <class MatrixEntry>
void invertCoarseGrid( Kokkos::View<Scalar**> bottom, MatrixEntry entry,
                       bool shifted, Kokkos::View<int> anchored )
{
    const int size = bottom.extent_int( 0 );
    if ( size < 1 || size > 16 || bottom.extent( 0 ) != bottom.extent( 1 ) )
        throw std::invalid_argument(
            "Expected a square coarse inverse of order 1 to 16" );
#ifdef KOKKOS_ENABLE_CUDA
    // Each lane holds one entry of A and the inverse. Only the pivot
    // column and two normalized pivot rows need to pass between lanes.
    using Policy = Kokkos::TeamPolicy<Kokkos::DefaultExecutionSpace>;
    const int threads = ( size * size + 31 ) / 32 * 32;
    Kokkos::parallel_for(
        "factor_bottom_equation",
        Policy( 1, threads )
            .set_scratch_size( 0,
                               Kokkos::PerTeam( 3 * size * sizeof( Scalar ) ) ),
        KOKKOS_LAMBDA( const Policy::member_type& team ) {
            const bool singular =
                !shifted || ( anchored.data() && !anchored() );
            const int n = size - static_cast<int>( singular );
            const int i = team.team_rank() / size, j = team.team_rank() % size;
            auto* column = static_cast<Scalar*>(
                team.team_shmem().get_shmem( 3 * size * sizeof( Scalar ) ) );
            auto* row = column + size;
            auto* inverse_row = row + size;
            Scalar value = i < n && j < n ? entry( i, j ) : 0;
            Scalar inverse = i == j ? 1 : 0;
            for ( int k = 0; k < n; ++k )
            {
                if ( i < n && j == k )
                    column[i] = value;
                team.team_barrier();
                if ( i == k && j < n )
                {
                    const Scalar scale = 1 / column[k];
                    row[j] = value *= scale;
                    inverse_row[j] = inverse *= scale;
                }
                team.team_barrier();
                if ( i < n && j < n && i != k )
                {
                    value -= column[i] * row[j];
                    inverse -= column[i] * inverse_row[j];
                }
                team.team_barrier();
            }
            if ( i < n && j < n )
                bottom( i, j ) = inverse;
            team.team_barrier();
            if ( team.team_rank() != 0 )
                return;
#else
    Kokkos::parallel_for(
        "factor_bottom_equation", 1, KOKKOS_LAMBDA( int ) {
            const bool singular =
                !shifted || ( anchored.data() && !anchored() );
            const int n = size - static_cast<int>( singular );
            Scalar m[16][16] = {};
            for ( int i = 0; i < n; ++i )
                for ( int j = 0; j < n; ++j )
                {
                    m[i][j] = entry( i, j );
                    bottom( i, j ) = i == j ? 1 : 0;
                }
            // A connected, grounded graph is SPD. Eliminate without pivoting.
            for ( int i = 0; i < n; ++i )
            {
                const Scalar scale = 1 / m[i][i];
                for ( int j = 0; j < n; ++j )
                {
                    m[i][j] *= scale;
                    bottom( i, j ) *= scale;
                }
                for ( int k = 0; k < n; ++k )
                {
                    if ( i == k )
                        continue;
                    const Scalar w = m[k][i];
                    for ( int j = 0; j < n; ++j )
                    {
                        m[k][j] -= w * m[i][j];
                        bottom( k, j ) -= w * bottom( i, j );
                    }
                }
            }
#endif
            if ( singular )
            {
                // Project the grounded inverse on both sides once per
                // coefficient update instead of once per Krylov iteration.
                Scalar row_sum[16] = {}, col_sum[16] = {}, total = 0;
                for ( int i = 0; i < n; ++i )
                    for ( int j = 0; j < n; ++j )
                    {
                        row_sum[i] += bottom( i, j );
                        col_sum[j] += bottom( i, j );
                        total += bottom( i, j );
                    }
                const Scalar inv = 1. / ( n + 1 );
                for ( int i = 0; i <= n; ++i )
                    for ( int j = 0; j <= n; ++j )
                        bottom( i, j ) =
                            ( i == n || j == n ? 0 : bottom( i, j ) ) +
                            inv * ( total * inv - row_sum[i] - col_sum[j] );
            }
        } );
}
} // namespace linear
} // namespace heliosk

#endif // end HELIOSK_LINEAR_SOLVER_COARSE_INVERSE_HPP

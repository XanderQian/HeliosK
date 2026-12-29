//---------------------------------------------------------------------------//
/*!
  \file diffusion_multigrid.hpp
  \brief Geometric V-cycle on a rectangular cell-centred diffusion grid.
*/
#ifndef HELIOSK_LINEAR_SOLVER_DIFFUSION_MULTIGRID_HPP
#define HELIOSK_LINEAR_SOLVER_DIFFUSION_MULTIGRID_HPP

#include <stdexcept>
#include <vector>

#include "linear_solver/coarse_inverse.hpp"
#include "linear_solver/elliptic_operator.hpp"

namespace heliosk
{
namespace linear
{
//---------------------------------------------------------------------------//
/*!
  \brief Symmetric geometric preconditioning of nonperiodic diffusion.

  Even cell indices define the coarse nodes. The first stencil acts on
  differences using the four integrated face conductances. Subsequent
  Galerkin operators have at most nine coefficients per row. The map from
  rectangular to block order is independent of the radiation group.
*/
class DiffusionMultigrid
{
    using ExecutionSpace = Kokkos::DefaultExecutionSpace;
    using Range = Kokkos::RangePolicy<ExecutionSpace, Kokkos::IndexType<int>>;
    using Indices = Kokkos::View<int*>;
    using Coefficients = Kokkos::View<Scalar* [9], Kokkos::LayoutLeft>;
    using Weights = Kokkos::View<Scalar* [4], Kokkos::LayoutLeft>;

  public:
    //! Fine-grid relaxation and the nine-point coarse operator.
    struct Grid
    {
        int nx, ny;
        Values rhs, x, defect, relaxed, inverse;
        Coefficients a;
        Weights p;

        KOKKOS_INLINE_FUNCTION int size() const { return nx * ny; }

        KOKKOS_INLINE_FUNCTION Scalar action( int n, const Values& v ) const
        {
            Scalar sum = 0;
            for ( int u = -1; u <= 1; ++u )
                for ( int w = -1; w <= 1; ++w )
                {
                    int k = n + u * ny + w;
                    if ( k >= 0 && k < size() )
                        sum += a( n, ( u + 1 ) * 3 + w + 1 ) * v( k );
                }
            return sum;
        }

        KOKKOS_INLINE_FUNCTION Scalar interpolate( int n,
                                                   const Grid& coarse ) const
        {
            int i = n / ny / 2, j = n % ny / 2;
            Scalar sum = 0;
            for ( int u = 0; u < 2; ++u )
                for ( int w = 0; w < 2; ++w )
                    if ( i + u < coarse.nx && j + w < coarse.ny )
                        sum += p( n, 2 * u + w ) *
                               coarse.x( ( i + u ) * coarse.ny + j + w );
            return sum;
        }
    };

  private:
    std::vector<Grid> _levels;
    Indices _cell;
    Weights _faces;
    Values _anchor;
    Kokkos::View<Scalar**> _bottom;

  public:
    DiffusionMultigrid( int nx, int ny, const Indices& cell )
        : _cell( cell )
    {
        if ( nx < 1 || ny < 1 || cell.extent_int( 0 ) <= 16 ||
             std::size_t( nx ) * ny != cell.extent( 0 ) )
            throw std::invalid_argument( "Invalid rectangular diffusion grid" );
        for ( ;; )
        {
            const int n = nx * ny;
            Grid level{ nx,
                        ny,
                        Values( "radiation_load", n ),
                        Values( "radiation_correction", n ),
                        Values( "radiation_defect", n ),
                        Values( "relaxed_radiation", n ),
                        Values( "inverse_diagonal", n ),
                        _levels.empty() ? Coefficients{}
                                        : Coefficients( "galerkin_stencil", n ),
                        Weights( "radiation_interpolation", n ) };
            _levels.push_back( level );
            if ( n <= 16 )
            {
                _bottom = decltype( _bottom )( "coarse_inverse", n, n );
                break;
            }
            nx = ( nx + 1 ) / 2;
            ny = ( ny + 1 ) / 2;
        }
    }

    //! Apply a face difference on the first grid and a stencil thereafter.
    struct Stencil
    {
        Grid grid;
        Weights faces;
        Values anchor;
        Indices cell;
        KOKKOS_INLINE_FUNCTION Scalar coefficient( int n, int d ) const
        {
            if ( grid.a.data() )
                return grid.a( n, d );
            const int k = cell( n );
            if ( d == 4 )
                return anchor( k ) + ( n >= grid.ny ? faces( k, 0 ) : 0 ) +
                       ( n + grid.ny < grid.size() ? faces( k, 1 ) : 0 ) +
                       ( n % grid.ny > 0 ? faces( k, 2 ) : 0 ) +
                       ( n % grid.ny + 1 < grid.ny ? faces( k, 3 ) : 0 );
            if ( d % 2 == 0 || ( d == 1 && n < grid.ny ) ||
                 ( d == 7 && n + grid.ny >= grid.size() ) ||
                 ( d == 3 && n % grid.ny == 0 ) ||
                 ( d == 5 && ( n + 1 ) % grid.ny == 0 ) )
                return 0;
            return -faces( k, d == 1 ? 0 : d == 7 ? 1 : d == 3 ? 2 : 3 );
        }
        KOKKOS_INLINE_FUNCTION Scalar action( int n, const Values& v ) const
        {
            if ( grid.a.data() )
                return grid.action( n, v );
            const int k = cell( n );
            const Scalar center = v( n );
            const int j = n % grid.ny;
            Scalar value = anchor( k ) * center;
            if ( n >= grid.ny )
                value += faces( k, 0 ) * ( center - v( n - grid.ny ) );
            if ( n + grid.ny < grid.size() )
                value += faces( k, 1 ) * ( center - v( n + grid.ny ) );
            if ( j > 0 )
                value += faces( k, 2 ) * ( center - v( n - 1 ) );
            if ( j + 1 < grid.ny )
                value += faces( k, 3 ) * ( center - v( n + 1 ) );
            return value;
        }
    };

    //! Update all coarse coefficients in place for a new set of opacities.
    void update( const Weights& faces, const Values& anchor )
    {
        _faces = faces;
        _anchor = anchor;
        for ( std::size_t l = 0; l < _levels.size(); ++l )
        {
            const auto g = _levels[l];
            const Stencil a{ g, _faces, _anchor, _cell };
            Kokkos::parallel_for(
                "diffusion_interpolation", g.size(), KOKKOS_LAMBDA( int n ) {
                    const int i = n / g.ny, j = n % g.ny;
                    const Scalar diag = a.coefficient( n, 4 );
                    Scalar sx[3] = {}, sy[3] = {}, sum = 0;
                    for ( int u = 0; u < 3; ++u )
                        for ( int v = 0; v < 3; ++v )
                        {
                            if ( u == 1 && v == 1 )
                                continue;
                            Scalar m =
                                Kokkos::abs( a.coefficient( n, 3 * u + v ) );
                            sx[u] += m;
                            sy[v] += m;
                            sum += m;
                        }
                    // Damped Jacobi using an absolute row sum keeps the
                    // smoother stable even for signed coarse couplings.
                    g.inverse( n ) = 1.5 / ( sum + diag );
                    // Split odd nodes along each axis according to coupling
                    // strength. A dominant reaction damps interpolation.
                    // Even-even rows are injection, preserving full rank.
                    Scalar dx = 0, dy = 0;
                    if ( i % 2 && i + 1 < g.nx )
                        dx =
                            sx[0] + sx[2] > 0 ? sx[2] / ( sx[0] + sx[2] ) : 0.5;
                    if ( j % 2 && j + 1 < g.ny )
                        dy =
                            sy[0] + sy[2] > 0 ? sy[2] / ( sy[0] + sy[2] ) : 0.5;
                    const Scalar w =
                        ( i % 2 || j % 2 ) ? Kokkos::min( 1., sum / diag ) : 1.;
                    g.p( n, 0 ) = w * ( 1 - dx ) * ( 1 - dy );
                    g.p( n, 1 ) = w * ( 1 - dx ) * dy;
                    g.p( n, 2 ) = w * dx * ( 1 - dy );
                    g.p( n, 3 ) = w * dx * dy;
                } );
            if ( g.size() <= 16 )
            {
                invertCoarseGrid( _bottom,
                                  KOKKOS_LAMBDA( int i, int j ) {
                                      const int u = j / g.ny - i / g.ny,
                                                v = j % g.ny - i % g.ny;
                                      return u < -1 || u > 1 || v < -1 || v > 1
                                                 ? Scalar( 0 )
                                                 : g.a( i, 3 * u + v + 4 );
                                  },
                                  true, {} );
                break;
            }
            const auto c = _levels[l + 1];
            // Each nested basis function has support on at most 3x3
            // children. Only neighboring coarse basis functions interact.
            Kokkos::parallel_for(
                "diffusion_galerkin", c.size() * 5, KOKKOS_LAMBDA( int index ) {
                    const int n = index % c.size(), d = 4 + index / c.size();
                    const int i = n / c.ny, j = n % c.ny;
                    const int u = d / 3 - 1, v = d % 3 - 1;
                    Scalar value = 0;
                    if ( i + u >= c.nx || j + v < 0 || j + v >= c.ny )
                        return;

                    for ( int s = -1; s <= 1; ++s )
                        for ( int t = -1; t <= 1; ++t )
                        {
                            const int x = 2 * i + s, y = 2 * j + t;
                            if ( x < 0 || x >= g.nx || y < 0 || y >= g.ny )
                                continue;
                            const int row = x * g.ny + y;
                            const Scalar r =
                                g.p( row, 2 * ( s < 0 ) + ( t < 0 ) );
                            Scalar ap = 0;
                            for ( int z = Kokkos::max( -1, 2 * u - s - 1 );
                                  z <= Kokkos::min( 1, 2 * u - s + 1 ); ++z )
                                for ( int h = Kokkos::max( -1, 2 * v - t - 1 );
                                      h <= Kokkos::min( 1, 2 * v - t + 1 );
                                      ++h )
                                {
                                    if ( x + z < 0 || x + z >= g.nx ||
                                         y + h < 0 || y + h >= g.ny )
                                        continue;
                                    ap += a.coefficient( row, 3 * z + h + 4 ) *
                                          g.p( row + z * g.ny + h,
                                               2 * ( s + z < 2 * u ) +
                                                   ( t + h < 2 * v ) );
                                }
                            value += r * ap;
                        }
                    // Assemble each undirected edge once. Its two entries
                    // must agree even at large coefficient ratios.
                    c.a( n, d ) = value;
                    if ( d != 4 )
                        c.a( n + u * c.ny + v, 8 - d ) = value;
                } );
        }
    }

    //! Apply matching pre- and post-relaxations and the transposed transfer.
    void apply( const ExecutionSpace& exec, const Values& rhs,
                const Values& z ) const
    {
        const auto cell = _cell;
        const int last = int( _levels.size() ) - 1;
        const auto fine = _levels[0];
        Kokkos::parallel_for(
            "relax_fine_diffusion", Range( exec, 0, fine.size() ),
            KOKKOS_LAMBDA( int n ) {
                fine.rhs( n ) = rhs( cell( n ) );
                fine.relaxed( n ) = fine.inverse( n ) * fine.rhs( n );
            } );
        for ( int l = 0; l < last; ++l )
        {
            const auto g = _levels[l], c = _levels[l + 1];
            const Stencil a{ g, _faces, _anchor, cell };
            Kokkos::parallel_for(
                "diffusion_defect", Range( exec, 0, g.size() ),
                KOKKOS_LAMBDA( int n ) {
                    g.defect( n ) = g.rhs( n ) - a.action( n, g.relaxed );
                } );
            Kokkos::parallel_for(
                "restrict_diffusion", Range( exec, 0, c.size() ),
                KOKKOS_LAMBDA( int n ) {
                    const int x = 2 * ( n / c.ny ), y = 2 * ( n % c.ny );
                    Scalar sum = 0;
                    for ( int u = -1; u <= 1; ++u )
                        for ( int v = -1; v <= 1; ++v )
                        {
                            if ( x + u < 0 || x + u >= g.nx || y + v < 0 ||
                                 y + v >= g.ny )
                                continue;
                            const int k = ( x + u ) * g.ny + y + v;
                            sum += g.p( k, 2 * ( u < 0 ) + ( v < 0 ) ) *
                                   g.defect( k );
                        }
                    c.rhs( n ) = sum;
                    c.relaxed( n ) = c.inverse( n ) * sum;
                } );
        }
        const auto bottom = _bottom;
        const auto coarse = _levels.back();
        Kokkos::parallel_for(
            "diffusion_bottom", Range( exec, 0, coarse.size() ),
            KOKKOS_LAMBDA( int n ) {
                Scalar sum = 0;
                for ( int i = 0; i < coarse.size(); ++i )
                    sum += bottom( n, i ) * coarse.rhs( i );
                coarse.x( n ) = sum;
            } );
        for ( int l = last - 1; l >= 0; --l )
        {
            const auto g = _levels[l], c = _levels[l + 1];
            const Stencil a{ g, _faces, _anchor, cell };
            Kokkos::parallel_for(
                "interpolate_diffusion", Range( exec, 0, g.size() ),
                KOKKOS_LAMBDA( int n ) {
                    g.relaxed( n ) += g.interpolate( n, c );
                } );
            Kokkos::parallel_for(
                "smooth_diffusion", Range( exec, 0, g.size() ),
                KOKKOS_LAMBDA( int n ) {
                    const Scalar result =
                        g.relaxed( n ) +
                        g.inverse( n ) *
                            ( g.rhs( n ) - a.action( n, g.relaxed ) );
                    if ( l == 0 )
                        z( cell( n ) ) = result;
                    else
                        g.x( n ) = result;
                } );
        }
    }
};
} // namespace linear
} // namespace heliosk
#endif // end HELIOSK_LINEAR_SOLVER_DIFFUSION_MULTIGRID_HPP

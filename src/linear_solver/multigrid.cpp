//---------------------------------------------------------------------------//
/*!
  \file multigrid.cpp
  \brief Octree aggregates, Galerkin products and symmetric V-cycles.
*/
#include "linear_solver/multigrid.hpp"

#include <algorithm>
#include <limits>
#include <map>
#include <numeric>
#include <stdexcept>

namespace heliosk
{
namespace linear
{
namespace galerkin
{
using Indices = Multigrid::Indices;
using Matrix = Multigrid::Matrix;
using Product = Multigrid::Product;
using Leaf = Multigrid::Leaf;
using Range =
    Kokkos::RangePolicy<Multigrid::ExecutionSpace, Kokkos::IndexType<int>>;

//---------------------------------------------------------------------------//
static Indices indices( const char* name, const std::vector<int>& values )
{
    Indices result( Kokkos::ViewAllocateWithoutInitializing( name ),
                    values.size() );
    Kokkos::deep_copy(
        result,
        Kokkos::View<const int*, Kokkos::HostSpace, Kokkos::MemoryUnmanaged>(
            values.data(), values.size() ) );
    return result;
}

//! Host sparsity exists only while establishing a new hierarchy.
struct Pattern
{
    std::vector<int> row{ 0 }, column;
    int rows() const { return static_cast<int>( row.size() ) - 1; }
    void finish()
    {
        if ( column.size() > std::numeric_limits<int>::max() )
            throw std::overflow_error( "Multigrid matrix exceeds index range" );
        row.push_back( column.size() );
    }
    Matrix matrix() const
    {
        return {
            indices( "row", row ), indices( "column", column ),
            Values( Kokkos::ViewAllocateWithoutInitializing( "coefficient" ),
                    column.size() ) };
    }
};

//---------------------------------------------------------------------------//
/*!
  \brief Form the symbolic product once, including all coefficient pairs.

  On a change of density each nonzero then has one writer. This avoids both
  device-side searches and non-deterministic atomic sums during assembly.
*/
static Pattern product( const Pattern& a, const Pattern& b, int n,
                        Product& terms )
{
    Pattern c;
    std::vector<int> first{ 0 }, left, right, columns;
    std::vector<std::vector<std::pair<int, int>>> entries( n );
    for ( int i = 0; i < a.rows(); ++i )
    {
        columns.clear();
        for ( int e = a.row[i]; e < a.row[i + 1]; ++e )
        {
            const int j = a.column[e];
            for ( int f = b.row[j]; f < b.row[j + 1]; ++f )
            {
                const int k = b.column[f];
                if ( entries[k].empty() )
                    columns.push_back( k );
                entries[k].emplace_back( e, f );
            }
        }
        for ( int k : columns )
        {
            c.column.push_back( k );
            for ( auto [e, f] : entries[k] )
            {
                left.push_back( e );
                right.push_back( f );
            }
            entries[k].clear();
            if ( left.size() > std::numeric_limits<int>::max() )
                throw std::overflow_error(
                    "Multigrid product exceeds index range" );
            first.push_back( left.size() );
        }
        c.finish();
    }
    terms = { indices( "product_offset", first ),
              indices( "factor_left", left ),
              indices( "factor_right", right ) };
    return c;
}

//---------------------------------------------------------------------------//
//! Coarsen cell coordinates locally before merging octree siblings globally.
static int aggregate( std::array<int, 3>& n, std::vector<Leaf>& leaves,
                      std::vector<int>& parent )
{
    int count = 0;
    if ( n[0] > 1 || n[1] > 1 || n[2] > 1 )
    {
        const std::array<int, 3> half{ ( n[0] + 1 ) / 2, ( n[1] + 1 ) / 2,
                                       ( n[2] + 1 ) / 2 };
        for ( int b = 0; b < static_cast<int>( leaves.size() ); ++b )
            for ( int i = 0; i < n[0]; ++i )
                for ( int j = 0; j < n[1]; ++j )
                    for ( int k = 0; k < n[2]; ++k )
                        parent[count++] =
                            ( ( b * half[0] + i / 2 ) * half[1] + j / 2 ) *
                                half[2] +
                            k / 2;
        n = half;
        return leaves.size() * n[0] * n[1] * n[2];
    }
    const int finest = ( *std::max_element( leaves.begin(), leaves.end() ) )[0];
    std::map<Leaf, int> index;
    std::vector<Leaf> coarse;
    for ( auto cell : leaves )
    {
        if ( cell[0] == finest )
        {
            --cell[0];
            for ( int d = 1; d < 4; ++d )
                cell[d] /= 2;
        }
        auto [it, inserted] = index.emplace( cell, coarse.size() );
        if ( inserted )
            coarse.push_back( cell );
        parent[count++] = it->second;
    }
    leaves = std::move( coarse );
    return leaves.size();
}
} // namespace galerkin

//---------------------------------------------------------------------------//
void Multigrid::build( const std::array<int, 3>& cells_per_block,
                       const std::vector<Leaf>& leaves,
                       const std::vector<Edge>& edges,
                       MultigridOptions options )
{
    using namespace galerkin;
    if ( leaves.empty() || options.sweeps < 1 )
        throw std::invalid_argument(
            "Multigrid needs nonempty leaves and positive sweep count" );
    auto n = cells_per_block;
    auto blocks = leaves;
    std::size_t count = leaves.size();
    for ( int extent : n )
    {
        if ( extent < 1 || count > std::numeric_limits<int>::max() /
                                       static_cast<std::size_t>( extent ) )
            throw std::invalid_argument( "Invalid multigrid cell count" );
        count *= extent;
    }
    if ( edges.size() > std::numeric_limits<int>::max() / 2 )
        throw std::overflow_error( "Too many multigrid edges" );
    _options = options;
    _levels.clear();
    Pattern a;
    {
        std::vector<std::vector<std::pair<int, int>>> incident( count );
        for ( int e = 0; e < static_cast<int>( edges.size() ); ++e )
        {
            auto [i, j] = edges[e];
            if ( i < 0 || j < 0 || i >= static_cast<int>( count ) ||
                 j >= static_cast<int>( count ) || i == j )
                throw std::invalid_argument( "Invalid diffusion edge" );
            incident[i].emplace_back( j, e );
            incident[j].emplace_back( i, e );
        }
        std::vector<int> first, edge;
        for ( int i = 0; i < static_cast<int>( count ); ++i )
        {
            auto& row = incident[i];
            std::sort( row.begin(), row.end() );
            a.column.push_back( i );
            first.push_back( edge.size() );
            for ( auto [j, e] : row )
            {
                if ( a.column.back() != j )
                {
                    a.column.push_back( j );
                    first.push_back( edge.size() );
                }
                edge.push_back( e );
            }
            a.finish();
        }
        first.push_back( edge.size() );
        _first = indices( "incident_face_offset", first );
        _edge = indices( "incident_face", edge );
    }
    for ( ;; )
    {
        auto& level = _levels.emplace_back();
        level.a = a.matrix();
        const int size = a.rows();
        level.rhs = Values( "coarse_residual", size );
        level.x = Values( "coarse_correction", size );
        if ( size <= 16 )
        {
            _bottom = decltype( _bottom )( "bottom_inverse", size, size );
            break;
        }
        level.inverse = Values( "smoother_inverse", size );
        level.next = Values( "relaxed_correction", size );
        level.residual = Values( "fine_defect", size );
        std::vector<int> parent( size );
        const int coarse = aggregate( n, blocks, parent );
        if ( coarse >= size )
            throw std::invalid_argument( "Octree leaves do not coarsen" );
        // Limit fill when a Galerkin stencil has already widened. The
        // unsmoothed transfer still uses the exact P^T A P.
        const bool smooth = options.prolongation == Prolongation::Smoothed &&
                            a.column.size() <= 32ull * size;
        Pattern p, r;
        std::vector<int> interpolation, slot( coarse, -1 );
        r.row.resize( coarse + 1, 0 );
        for ( int i = 0; i < size; ++i )
        {
            p.column.push_back( parent[i] );
            slot[parent[i]] = p.row.back();
            ++r.row[parent[i] + 1];
            if ( smooth )
                for ( int e = a.row[i]; e < a.row[i + 1]; ++e )
                {
                    const int j = parent[a.column[e]];
                    if ( slot[j] < p.row.back() )
                    {
                        slot[j] = p.column.size();
                        p.column.push_back( j );
                        ++r.row[j + 1];
                    }
                    interpolation.push_back( slot[j] );
                }
            p.finish();
        }
        std::partial_sum( r.row.begin(), r.row.end(), r.row.begin() );
        r.column.resize( p.column.size() );
        auto cursor = r.row;
        std::vector<int> transpose;
        for ( int i = 0; i < size; ++i )
            for ( int e = p.row[i]; e < p.row[i + 1]; ++e )
            {
                const int j = cursor[p.column[e]]++;
                r.column[j] = i;
                transpose.push_back( j );
            }
        level.prolongation = p.matrix();
        level.restriction = r.matrix();
        level.interpolation = indices( "aggregate_face", interpolation );
        level.transpose = indices( "transpose", transpose );
        auto ap = product( a, p, coarse, level.action );
        level.ap = ap.matrix();
        a = product( r, ap, coarse, level.galerkin );
    }
}

//---------------------------------------------------------------------------//
void Multigrid::Product::evaluate( const Values& a, const Values& b,
                                   const Values& result ) const
{
    const auto offset = first, l = left, r = right;
    Kokkos::parallel_for(
        "galerkin_product", result.extent_int( 0 ), KOKKOS_LAMBDA( int i ) {
            Scalar v = 0;
            for ( int j = offset( i ); j < offset( i + 1 ); ++j )
                v += a( l( j ) ) * b( r( j ) );
            result( i ) = v;
        } );
}

//---------------------------------------------------------------------------//
void Multigrid::update( const Values& conductance, const Values& reaction )
{
    if ( _levels.empty() || conductance.extent( 0 ) * 2 != _edge.extent( 0 ) ||
         ( reaction.data() &&
           reaction.extent( 0 ) != _levels.front().x.extent( 0 ) ) )
        throw std::invalid_argument( "Multigrid coefficient extent mismatch" );
    // An allocated but identically zero reaction still has a constant
    // null space. Only the optional reaction path needs this reduction.
    const auto anchored = _anchored;
    if ( reaction.data() )
        Kokkos::parallel_reduce(
            "multigrid_anchor", reaction.extent_int( 0 ),
            KOKKOS_LAMBDA( int i, int& found ) {
                if ( reaction( i ) > 0 )
                    found = 1;
                else
                    found = Kokkos::max( found, 0 );
            },
            Kokkos::Max<int, ExecutionSpace::memory_space>( anchored ) );
    const auto first = _first, edge = _edge;
    const auto base = _levels.front().a;
    Kokkos::parallel_for(
        "diffusion_conductance", base.row.extent_int( 0 ) - 1,
        KOKKOS_LAMBDA( int i ) {
            Scalar diagonal = reaction.data() ? reaction( i ) : 0;
            for ( int e = base.row( i ) + 1; e < base.row( i + 1 ); ++e )
            {
                Scalar w = 0;
                for ( int f = first( e ); f < first( e + 1 ); ++f )
                    w += conductance( edge( f ) );
                base.value( e ) = -w;
                diagonal += w;
            }
            base.value( base.row( i ) ) = diagonal;
        } );
    for ( std::size_t l = 0; l + 1 < _levels.size(); ++l )
    {
        const auto& grid = _levels[l];
        const auto a = grid.a, p = grid.prolongation, r = grid.restriction;
        const auto slot = grid.interpolation, transpose = grid.transpose;
        const auto inv = grid.inverse;
        Kokkos::parallel_for(
            "galerkin_interpolation", inv.extent_int( 0 ),
            KOKKOS_LAMBDA( int i ) {
                Scalar norm = 0;
                for ( int e = a.row( i ); e < a.row( i + 1 ); ++e )
                    norm += Kokkos::abs( a.value( e ) );
                inv( i ) = norm > 0 ? 2 / norm : 0;
                // P = (I - omega D^-1 A) T for piecewise constant T.
                const int start = p.row( i );
                if ( slot.extent( 0 ) )
                {
                    for ( int j = start; j < p.row( i + 1 ); ++j )
                        p.value( j ) = 0;
                    for ( int e = a.row( i ); e < a.row( i + 1 ); ++e )
                        p.value( slot( e ) ) += a.value( e );
                    // Bound ||P-T||_infinity strictly below one. Since T
                    // copies a parent value to each child, this guarantees
                    // full column rank even for strongly alternating weights.
                    Scalar change = 0;
                    for ( int j = start; j < p.row( i + 1 ); ++j )
                        change += Kokkos::abs( p.value( j ) );
                    Scalar scale = 0.66 * inv( i );
                    if ( scale * change > 0.95 )
                        scale = 0.95 / change;
                    for ( int j = start; j < p.row( i + 1 ); ++j )
                        p.value( j ) *= -scale;
                    p.value( start ) += 1;
                }
                else
                    p.value( start ) = 1;
                for ( int j = start; j < p.row( i + 1 ); ++j )
                    r.value( transpose( j ) ) = p.value( j );
            } );
        grid.action.evaluate( a.value, p.value, grid.ap.value );
        grid.galerkin.evaluate( r.value, grid.ap.value,
                                _levels[l + 1].a.value );
    }
    // Ground the final cell for the Neumann problem. Applying the mean
    // projector on both sides of this inverse gives a symmetric coarse solve.
    const auto a = _levels.back().a;
    const auto bottom = _bottom;
    const bool shifted = reaction.data();
    Kokkos::parallel_for(
        "factor_bottom_equation", 1, KOKKOS_LAMBDA( int ) {
            const bool singular = !shifted || !anchored();
            const int n = bottom.extent_int( 0 ) - static_cast<int>( singular );
            Scalar m[16][16] = {};
            for ( int i = 0; i < n; ++i )
            {
                for ( int e = a.row( i ); e < a.row( i + 1 ); ++e )
                    m[i][a.column( e )] = a.value( e );
                for ( int j = 0; j < n; ++j )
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

//---------------------------------------------------------------------------//
template <class Result>
void Multigrid::Matrix::apply( const ExecutionSpace& exec, const char* label,
                               const Values& x, Result result ) const
{
    const auto offset = row, j = column;
    const auto a = value;
    const int n = offset.extent_int( 0 ) - 1;
#ifdef KOKKOS_ENABLE_CUDA
    // There can be fewer coarse rows than SMs. Cooperate on a row so
    // neighbouring lanes read neighbouring entries even on irregular stencils.
    using Policy = Kokkos::TeamPolicy<ExecutionSpace>;
    const int width = column.extent( 0 ) > 12ull * n || n < 4096 ? 32 : 8;
    const int rows = 128 / width;
    Kokkos::parallel_for(
        label, Policy( exec, ( n + rows - 1 ) / rows, rows, width ),
        KOKKOS_LAMBDA( const Policy::member_type& team ) {
            const int i = team.league_rank() * rows + team.team_rank();
            if ( i >= n )
                return;
            Scalar sum;
            Kokkos::parallel_reduce(
                Kokkos::ThreadVectorRange( team, offset( i ), offset( i + 1 ) ),
                [&]( int e, Scalar& v ) { v += a( e ) * x( j( e ) ); }, sum );
            Kokkos::single( Kokkos::PerThread( team ),
                            [&]() { result( i, sum ); } );
        } );
#else
    Kokkos::parallel_for(
        label, galerkin::Range( exec, 0, n ), KOKKOS_LAMBDA( int i ) {
            Scalar sum = 0;
            for ( int e = offset( i ); e < offset( i + 1 ); ++e )
                sum += a( e ) * x( j( e ) );
            result( i, sum );
        } );
#endif
}

//---------------------------------------------------------------------------//
void Multigrid::apply( const ExecutionSpace& exec, const Values& rhs,
                       const Values& correction ) const
{
    using galerkin::Range;
    if ( _levels.empty() || rhs.extent( 0 ) != _levels.front().x.extent( 0 ) ||
         rhs.extent( 0 ) != correction.extent( 0 ) ||
         rhs.data() == correction.data() )
        throw std::invalid_argument(
            "Invalid multigrid right hand side or correction" );
    const int last = static_cast<int>( _levels.size() ) - 1;
    const int sweeps = _options.sweeps;
    const Scalar first = _options.damping( 0 );
    for ( int l = 0; l < last; ++l )
    {
        const auto& level = _levels[l];
        const auto b = l == 0 ? rhs : level.rhs;
        const auto inv = level.inverse, res = level.residual;
        const auto a = level.a, r = level.restriction;
        auto y = level.next, tmp = l == 0 ? correction : level.x;
        const Range rows( exec, 0, b.extent_int( 0 ) );
        Kokkos::parallel_for(
            "v_cycle_initial_relaxation", rows,
            KOKKOS_LAMBDA( int i ) { y( i ) = first * inv( i ) * b( i ); } );
        for ( int k = 1; k < sweeps; ++k )
        {
            const Scalar omega = _options.damping( k );
            a.apply(
                exec, "v_cycle_pre_smooth", y,
                KOKKOS_LAMBDA( int i, Scalar ay ) {
                    tmp( i ) = y( i ) + omega * inv( i ) * ( b( i ) - ay );
                } );
            std::swap( y, tmp );
        }
        a.apply(
            exec, "v_cycle_defect", y,
            KOKKOS_LAMBDA( int i, Scalar ay ) { res( i ) = b( i ) - ay; } );
        const auto coarse = _levels[l + 1].rhs;
        r.apply(
            exec, "v_cycle_restrict", res,
            KOKKOS_LAMBDA( int i, Scalar v ) { coarse( i ) = v; } );
    }

    const auto bottom = _bottom;
    const auto load = last == 0 ? rhs : _levels.back().rhs;
    const auto solution = last == 0 ? correction : _levels.back().x;
    const int size = bottom.extent_int( 0 );
    Kokkos::parallel_for(
        "v_cycle_bottom", Range( exec, 0, size ), KOKKOS_LAMBDA( int i ) {
            Scalar value = 0;
            for ( int j = 0; j < size; ++j )
                value += bottom( i, j ) * load( j );
            solution( i ) = value;
        } );

    for ( int l = last - 1; l >= 0; --l )
    {
        const auto& level = _levels[l];
        const auto b = l == 0 ? rhs : level.rhs;
        const auto inv = level.inverse, coarse = _levels[l + 1].x;
        const auto a = level.a, p = level.prolongation;
        auto y = level.next, tmp = l == 0 ? correction : level.x;
        if ( sweeps % 2 == 0 )
            std::swap( y, tmp );
        p.apply(
            exec, "v_cycle_interpolate", coarse,
            KOKKOS_LAMBDA( int i, Scalar v ) { y( i ) += v; } );
        for ( int k = sweeps - 1; k >= 0; --k )
        {
            const Scalar omega = _options.damping( k );
            a.apply(
                exec, "v_cycle_post_smooth", y,
                KOKKOS_LAMBDA( int i, Scalar ay ) {
                    tmp( i ) = y( i ) + omega * inv( i ) * ( b( i ) - ay );
                } );
            std::swap( y, tmp );
        }
    }
}

} // namespace linear
} // namespace heliosk

//---------------------------------------------------------------------------//
/*!
  \file octree_multigrid.cpp
  \brief Octree face aggregation and symmetric relaxation on leaf cells.
*/
#include "linear_solver/octree_multigrid.hpp"

#include <limits>
#include <stdexcept>
#include <utility>

namespace heliosk
{
namespace linear
{
//---------------------------------------------------------------------------//
void OctreeMultigrid::build( const std::array<int, 3>& n,
                             const std::vector<std::array<int, 4>>& leaves,
                             const Neighbors::host_mirror_type& neighbor,
                             const std::vector<CoarseFace>& transitions,
                             MultigridOptions options )
{
    for ( int size : n )
        if ( size < 2 || size % 2 )
            throw std::invalid_argument(
                "Octree multigrid requires even block dimensions" );
    if ( neighbor.extent( 0 ) > std::numeric_limits<int>::max() / 6 )
        throw std::overflow_error( "Too many octree faces" );
    if ( leaves.empty() ||
         neighbor.extent( 0 ) != leaves.size() * n[0] * n[1] * n[2] ||
         options.sweeps < 1 )
        throw std::invalid_argument( "Invalid octree or relaxation count" );
    const int cells = neighbor.extent_int( 0 ), parents = cells / 8;
    _options = options;
    _stride_x = n[1] * n[2];
    _stride_y = n[2];
    _corner = decltype( _corner )( "octant_origin", parents );
    _parent = decltype( _parent )( "octant_parent", cells );
    auto corner = Kokkos::create_mirror_view( _corner );
    auto parent = Kokkos::create_mirror_view( _parent );
    int p = 0;
    for ( int plane = 0; plane < cells; plane += 2 * _stride_x )
        for ( int y = 0; y < n[1]; y += 2 )
            for ( int z = 0; z < n[2]; z += 2, ++p )
            {
                const int i = plane + y * _stride_y + z;
                corner( p ) = i;
                for ( int j = 0; j < 8; ++j )
                    parent( i + ( j >> 2 ) * _stride_x +
                            ( ( j >> 1 ) & 1 ) * _stride_y + ( j & 1 ) ) = p;
            }

    // A positive face index denotes a square of four like-level faces.
    // Include periodic seams once, visiting each positive normal only.
    std::vector<std::array<int, 2>> edges;
    std::vector<int> faces;
    edges.reserve( 3 * parents + transitions.size() );
    faces.reserve( edges.capacity() );
    const int stride[] = { _stride_x, _stride_y, 1 };
    for ( int a = 0; a < parents; ++a )
        for ( int d = 0; d < 3; ++d )
        {
            const int i = corner( a ) + stride[d];
            const int f = 2 * d + 1, code = neighbor( i, f );
            if ( code > cells )
                throw std::invalid_argument( "Nonlocal octree neighbor" );
            if ( code > 0 && parent( code - 1 ) != a )
            {
                edges.push_back( { a, parent( code - 1 ) } );
                faces.push_back( 6 * i + f );
            }
        }
    // The four fine cells of a 2:1 face have one parent. Thus P^T A P
    // has exactly the coarse-side conductance. Mark these faces negative.
    for ( int t = 0; t < static_cast<int>( transitions.size() ); ++t )
    {
        const auto& face = transitions[t];
        if ( face.a < 0 || face.a >= cells )
            throw std::invalid_argument( "Nonlocal coarse cell" );
        for ( int i : face.b )
            if ( i < 0 || i >= cells )
                throw std::invalid_argument( "Nonlocal fine cell" );
        const int a = parent( face.a ), b = parent( face.b[0] );
        for ( int j : face.b )
            if ( parent( j ) != b )
                throw std::invalid_argument( "Misaligned coarse-fine face" );
        int f = 0;
        while ( f < 6 && neighbor( face.a, f ) != -1 - t )
            ++f;
        if ( f == 6 || a == b )
            throw std::invalid_argument( "Invalid coarse-fine face" );
        edges.push_back( { a, b } );
        faces.push_back( -1 - ( 6 * face.a + f ) );
    }
    _face = decltype( _face )( "aggregate_faces", faces.size() );
    Kokkos::deep_copy(
        _face,
        Kokkos::View<const int*, Kokkos::HostSpace, Kokkos::MemoryUnmanaged>(
            faces.data(), faces.size() ) );
    Kokkos::deep_copy( _corner, corner );
    Kokkos::deep_copy( _parent, parent );
    _inverse = Values( "leaf_relaxation", cells );
    _smoothed = Values( "smoothed_pressure", cells );
    _restricted = Values( "aggregate_residual", parents );
    _correction = Values( "aggregate_correction", parents );
    _conductance = Values( "aggregate_conductance", edges.size() );
    _coarse.build( { n[0] / 2, n[1] / 2, n[2] / 2 }, leaves, edges, options );
}

//---------------------------------------------------------------------------//
void OctreeMultigrid::update( const EllipticOperator& stencil, bool dirichlet )
{
    const auto reaction = stencil.reaction;
    if ( ( reaction.data() && reaction.extent( 0 ) != _inverse.extent( 0 ) ) ||
         stencil.weight.extent( 0 ) != _inverse.extent( 0 ) )
        throw std::invalid_argument( "Octree coefficient extent mismatch" );
    _stencil = stencil;
    const auto w = stencil.weight;
    const auto inverse = _inverse;
    // On the fine side a transition contributes g/4 here, not the
    // true diagonal g/16. Each face then satisfies A_f <= 2 D_f.
    Kokkos::parallel_for(
        "octree_relaxation_diagonal", inverse.extent_int( 0 ),
        KOKKOS_LAMBDA( int i ) {
            Scalar sum = reaction.data() ? reaction( i ) : 0;
            for ( int f = 0; f < 6; ++f )
                sum += Kokkos::abs( w( i, f ) );
            inverse( i ) = sum > 0 ? 1 / sum : 0;
        } );
    const auto face = _face;
    const auto g = _conductance;
    const int sx = _stride_x, sy = _stride_y;
    Kokkos::parallel_for(
        "octree_face_conductance", g.extent_int( 0 ), KOKKOS_LAMBDA( int e ) {
            const int code = face( e );
            const int id = code < 0 ? -1 - code : code;
            const int i = id / 6, f = id % 6;
            Scalar sum = w( i, f );
            if ( code >= 0 )
            {
                const int u = f < 2 ? sy : sx, v = f >= 4 ? sy : 1;
                sum += w( i + u, f ) + w( i + v, f ) + w( i + u + v, f );
            }
            g( e ) = sum;
        } );
    // A diagonal term restricts by summation. Reuse the coarse RHS until
    // the first descent. The pressure projection skips this kernel.
    if ( reaction.data() || dirichlet )
    {
        const auto corner = _corner;
        const auto shift = _restricted;
        Kokkos::parallel_for(
            "octree_diagonal_shift", shift.extent_int( 0 ),
            KOKKOS_LAMBDA( int a ) {
                Scalar value = 0;
                for ( int j = 0; j < 8; ++j )
                {
                    const int i = corner( a ) + ( j >> 2 ) * sx +
                                  ( ( j >> 1 ) & 1 ) * sy + ( j & 1 );
                    if ( reaction.data() )
                        value += reaction( i );
                    if ( dirichlet )
                        for ( int f = 0; f < 6; ++f )
                            if ( stencil.adjacent( i, f ) == 0 )
                                value += w( i, f );
                }
                shift( a ) = value;
            } );
        _coarse.update( _conductance, shift );
    }
    else
        _coarse.update( _conductance );
}

//---------------------------------------------------------------------------//
void OctreeMultigrid::apply( const ExecutionSpace& exec, const Values& residual,
                             const Values& z,
                             const Kokkos::View<Scalar>& rz ) const
{
    using Range = Kokkos::RangePolicy<ExecutionSpace, Kokkos::IndexType<int>>;
    if ( !residual.data() || residual.extent( 0 ) != _inverse.extent( 0 ) ||
         z.extent( 0 ) != residual.extent( 0 ) || z.data() == residual.data() ||
         !rz.data() )
        throw std::invalid_argument( "Invalid octree residual or correction" );
    const Range cells( exec, 0, residual.extent_int( 0 ) );
    const auto stencil = _stencil;
    const auto inverse = _inverse;
    const auto corner = _corner, parent = _parent;
    const auto rhs = _restricted, correction = _correction;
    const int sx = _stride_x, sy = _stride_y;
    const Scalar first = _options.damping( 0 );
    auto x = _smoothed, next = z;
    Kokkos::parallel_for(
        "octree_first_relaxation", cells, KOKKOS_LAMBDA( int i ) {
            x( i ) = first * inverse( i ) * residual( i );
        } );

    // Reversing the polynomial on the ascent keeps the V-cycle symmetric.
    // Both passes use the same number of swaps, leaving z for the final sweep.
    for ( int pass = 0; pass < 2; ++pass )
    {
        for ( int j = 1; j < _options.sweeps; ++j )
        {
            const Scalar weight =
                _options.damping( pass ? _options.sweeps - j : j );
            Kokkos::parallel_for(
                "octree_relaxation", cells, KOKKOS_LAMBDA( int i ) {
                    const Scalar r = residual( i ) - stencil.apply( i, x );
                    next( i ) = x( i ) + weight * inverse( i ) * r;
                } );
            std::swap( x, next );
        }
        if ( pass == 0 )
        {
            Kokkos::parallel_for(
                "octree_defect", cells, KOKKOS_LAMBDA( int i ) {
                    next( i ) = residual( i ) - stencil.apply( i, x );
                } );
            Kokkos::parallel_for(
                "octree_restriction", Range( exec, 0, rhs.extent_int( 0 ) ),
                KOKKOS_LAMBDA( int a ) {
                    const int i = corner( a );
                    rhs( a ) = next( i ) + next( i + 1 ) + next( i + sy ) +
                               next( i + sy + 1 ) + next( i + sx ) +
                               next( i + sx + 1 ) + next( i + sx + sy ) +
                               next( i + sx + sy + 1 );
                } );
            _coarse.apply( exec, rhs, correction );
            Kokkos::parallel_for(
                "octree_prolongation", cells, KOKKOS_LAMBDA( int i ) {
                    x( i ) += correction( parent( i ) );
                } );
        }
    }
    Kokkos::parallel_reduce(
        "octree_last_relaxation", cells,
        KOKKOS_LAMBDA( int i, Scalar& dot ) {
            const Scalar r = residual( i ) - stencil.apply( i, x );
            const Scalar value = x( i ) + first * inverse( i ) * r;
            z( i ) = value;
            dot += value * residual( i );
        },
        rz );
}

} // namespace linear
} // namespace heliosk

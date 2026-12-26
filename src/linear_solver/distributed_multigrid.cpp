//---------------------------------------------------------------------------//
/*!
  \file distributed_multigrid.cpp
  \brief Fine-level halo overlap and MPI contraction for geometric multigrid.
*/
#include "linear_solver/distributed_multigrid.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>

namespace heliosk
{
namespace linear
{

//---------------------------------------------------------------------------//
//! Propagate rank-zero coarse setup failures before the next collective.
template <class Setup>
static void assembleCoarseGrid( MPI_Comm comm, int rank, Setup&& setup )
{
    std::string message;
    if ( rank == 0 )
    {
        try
        {
            setup();
        }
        catch ( const std::exception& error )
        {
            message = error.what();
        }
    }
    int length = message.size();
    MPI_Bcast( &length, 1, MPI_INT, 0, comm );
    if ( length )
    {
        message.resize( length );
        MPI_Bcast( message.data(), length, MPI_CHAR, 0, comm );
        throw std::runtime_error( message );
    }
}

//---------------------------------------------------------------------------//
DistributedMultigrid::DistributedMultigrid(
    const mesh::Mesh<Scalar, 3>& mesh, EllipticOperator stencil,
    MultigridOptions options, const std::vector<int>& imports,
    const std::vector<int>& exports, const std::vector<int>& begin_import,
    const std::vector<int>& begin_export, const std::vector<int>& ghost,
    const std::vector<int>& source )
    : _comm( mesh.globalGrid()->comm() )
    , _rank( mesh.globalGrid()->commRank() )
    , _owned( stencil.weight.extent_int( 0 ) )
    , _stride_x( mesh.blockCells()[1] * mesh.blockCells()[2] )
    , _stride_y( mesh.blockCells()[2] )
    , _stencil( stencil )
    , _options( options )
    , _inverse( "fine_inverse", _owned )
    , _correction( "fine_correction", _owned + ghost.size() )
    , _action( "fine_action", _owned )
    , _ghost( ghost )
    , _source( source )
    , _incoming( ghost.size() )
    , _outgoing( source.size() )
    , _parent( _owned + ghost.size() )
{
    const auto& grid = *mesh.globalGrid();
    const auto n = mesh.blockCells();
    std::array<int, 3> shape;
    for ( int d = 0; d < 3; ++d )
    {
        if ( n[d] % 2 != 0 )
            throw std::invalid_argument(
                "Distributed multigrid requires even block dimensions" );
        shape[d] = n[d] / 2;
    }
    const int per_block = shape[0] * shape[1] * shape[2];
    if ( grid.numGlobalLeaves() > std::numeric_limits<int>::max() / per_block )
        throw std::overflow_error( "Too many distributed coarse cells" );
    const int ranks = grid.commSize();
    if ( ranks < 2 || options.sweeps < 1 )
        throw std::invalid_argument( "Distributed multigrid requires multiple "
                                     "ranks and positive sweeps" );
    for ( int r = 0; r < ranks; ++r )
    {
        if ( imports[r] )
            _imports.push_back( { r, begin_import[r], imports[r] } );
        if ( exports[r] )
            _exports.push_back( { r, begin_export[r], exports[r] } );
        const int leaves = grid.rankOffsets()[r + 1] - grid.rankOffsets()[r];
        if ( leaves > std::numeric_limits<int>::max() / ( 8 * 6 ) / per_block )
            throw std::overflow_error( "Too many faces per multigrid rank" );
        _offset.push_back( grid.rankOffsets()[r] * per_block );
        _count.push_back( grid.rankOffsets()[r + 1] * per_block - _offset[r] );
    }
    _requests.resize( _imports.size() + _exports.size() );
    _local_rhs.resize( _count[_rank] );
    _local_correction.resize( _count[_rank] );

    // Ghost entries are not ordered by block. Exchange the global indices
    // of their parents once, while building the coarse edge lists.
    for ( int i = 0; i < _owned; ++i )
        _parent[i] = ( i / ( 2 * n[1] * n[2] ) * shape[1] +
                       i / ( 2 * n[2] ) % shape[1] ) *
                         shape[2] +
                     i / 2 % shape[2];
    std::vector<int> send( source.size() ), receive( ghost.size() );
    for ( std::size_t j = 0; j < source.size(); ++j )
        send[j] = _offset[_rank] + _parent[source[j]];
    MPI_Alltoallv( send.data(), exports.data(), begin_export.data(), MPI_INT,
                   receive.data(), imports.data(), begin_import.data(), MPI_INT,
                   _comm );
    for ( std::size_t j = 0; j < ghost.size(); ++j )
        _parent[ghost[j]] = receive[j];
    const auto global = [&]( int i )
    { return _parent[i] + ( i < _owned ? _offset[_rank] : 0 ); };

    // The four fine neighbours of a transition all have the same parent,
    // so its one coarse-side conductance contributes one undirected edge.
    std::vector<std::array<int, 2>> local;
    local.reserve( 3 * _count[_rank] + stencil.transition.extent( 0 ) );
    _face.reserve( local.capacity() );
    for ( int i = 0; i < _owned; ++i )
    {
        bool boundary = false;
        for ( int f = 0; f < 6; ++f )
        {
            const int code = stencil.adjacent( i, f );
            int j = code - 1;
            if ( code < 0 )
            {
                const auto& face = stencil.transition( -code - 1 );
                boundary |= face.a >= _owned || face.b[0] >= _owned;
                if ( face.a != i )
                    continue;
                j = face.b[0];
            }
            else
            {
                boundary |= j >= _owned;
                if ( !code || !( f & 1 ) )
                    continue;
                // Four aligned same-level faces contribute to one
                // coarse edge. Retain the lower tangential corner.
                const int u = f < 2 ? _stride_y : _stride_x;
                const int v = f >= 4 ? _stride_y : 1;
                if ( ( i / u ) % 2 || ( i / v ) % 2 )
                    continue;
            }
            const int a = global( i ), b = global( j );
            if ( a != b )
            {
                local.push_back( { a, b } );
                const int id = 6 * i + f;
                _face.push_back( code < 0 ? -1 - id : id );
            }
        }
        ( boundary ? _boundary : _interior ).push_back( i );
    }
    _parent.resize( _owned );
    _local_conductance.resize( local.size() );
    _edge_count.resize( ranks );
    _edge_offset.resize( ranks );
    const int count = local.size();
    MPI_Allgather( &count, 1, MPI_INT, _edge_count.data(), 1, MPI_INT, _comm );
    const auto edges_total =
        std::accumulate( _edge_count.begin(), _edge_count.end(), 0LL );
    if ( edges_total > std::numeric_limits<int>::max() )
        throw std::overflow_error( "Too many distributed coarse edges" );
    std::exclusive_scan( _edge_count.begin(), _edge_count.end(),
                         _edge_offset.begin(), 0 );

    std::vector<std::array<int, 2>> edges( _rank == 0 ? edges_total : 0 );
    static_assert( sizeof( std::array<int, 2> ) == 2 * sizeof( int ) );
    MPI_Gatherv( local.data(), count, MPI_2INT, edges.data(),
                 _edge_count.data(), _edge_offset.data(), MPI_2INT, 0, _comm );
    assembleCoarseGrid(
        _comm, _rank,
        [&]
        {
            const int cells = grid.numGlobalLeaves() * per_block;
            _conductance = Values( "coarse_conductance", edges_total );
            _rhs = Values( "coarse_residual", cells );
            _solution = Values( "coarse_correction", cells );
            _reaction = Values( "coarse_reaction", cells );
            std::vector<std::array<int, 4>> leaves;
            leaves.reserve( grid.numGlobalLeaves() );
            for ( int b = 0; b < grid.numGlobalLeaves(); ++b )
            {
                const auto& id = grid.globalLeaf( b );
                leaves.push_back( { id.level, static_cast<int>( id.coord[0] ),
                                    static_cast<int>( id.coord[1] ),
                                    static_cast<int>( id.coord[2] ) } );
            }
            _coarse.build( shape, leaves, edges, options );
        } );
}

//---------------------------------------------------------------------------//
void DistributedMultigrid::update()
{
    // Each integrated face row has absolute sum two before weighting.
    // On the fine side of a transition use g/4 here, not the diagonal g/16.
    std::fill( _local_rhs.begin(), _local_rhs.end(), Scalar( 0 ) );
    enum
    {
        singular,
        anchored,
        invalid
    };
    int status = singular;
    for ( int i = 0; i < _owned; ++i )
    {
        Scalar reaction = _stencil.reaction.data() ? _stencil.reaction( i ) : 0;
        Scalar d = reaction;
        for ( int f = 0; f < 6; ++f )
        {
            const Scalar w = _stencil.weight( i, f );
            if ( _stencil.adjacent( i, f ) == 0 )
                reaction += w;
            d += std::abs( w );
        }
        _local_rhs[_parent[i]] += reaction;
        if ( !std::isfinite( d ) || reaction < 0 )
            status = invalid;
        if ( reaction > 0 && status == singular )
            status = anchored;
        _inverse( i ) = d > 0 ? 1 / d : 0;
    }
    // Physical Dirichlet faces contribute to the integrated reaction.
    // An all-zero diagonal shift leaves the constant null space intact.
    MPI_Allreduce( MPI_IN_PLACE, &status, 1, MPI_INT, MPI_MAX, _comm );
    if ( status == invalid )
        throw std::invalid_argument(
            "Invalid distributed elliptic coefficients" );
    if ( status == anchored )
        MPI_Gatherv( _local_rhs.data(), _count[_rank], MPI_DOUBLE,
                     _reaction.data(), _count.data(), _offset.data(),
                     MPI_DOUBLE, 0, _comm );

    for ( int e = 0; e < _edge_count[_rank]; ++e )
    {
        const int code = _face[e];
        const int id = code < 0 ? -1 - code : code;
        const int i = id / 6, f = id % 6;
        const auto& w = _stencil.weight;
        Scalar g = w( i, f );
        if ( code >= 0 )
        {
            const int u = f < 2 ? _stride_y : _stride_x;
            const int v = f >= 4 ? _stride_y : 1;
            g += w( i + u, f ) + w( i + v, f ) + w( i + u + v, f );
        }
        _local_conductance[e] = g;
    }
    MPI_Gatherv( _local_conductance.data(), _edge_count[_rank], MPI_DOUBLE,
                 _conductance.data(), _edge_count.data(), _edge_offset.data(),
                 MPI_DOUBLE, 0, _comm );
    assembleCoarseGrid( _comm, _rank,
                        [&]
                        {
                            _coarse.update( _conductance, status == anchored
                                                              ? _reaction
                                                              : Values{} );
                        } );
}

//---------------------------------------------------------------------------//
void DistributedMultigrid::multiply( const Values& x, const Values& ax )
{
    int request = 0;
    constexpr int tag = 3781;
    for ( auto [rank, begin, count] : _imports )
        MPI_Irecv( _incoming.data() + begin, count, MPI_DOUBLE, rank, tag,
                   _comm, &_requests[request++] );
    for ( std::size_t j = 0; j < _source.size(); ++j )
        _outgoing[j] = x( _source[j] );
    for ( auto [rank, begin, count] : _exports )
        MPI_Isend( _outgoing.data() + begin, count, MPI_DOUBLE, rank, tag,
                   _comm, &_requests[request++] );
    for ( int i : _interior )
        ax( i ) = _stencil.apply( i, x );
    MPI_Waitall( request, _requests.data(), MPI_STATUSES_IGNORE );
    for ( std::size_t j = 0; j < _ghost.size(); ++j )
        x( _ghost[j] ) = _incoming[j];
    for ( int i : _boundary )
        ax( i ) = _stencil.apply( i, x );
}

//---------------------------------------------------------------------------//
Scalar DistributedMultigrid::energy( const Values& direction, const Values& ap )
{
    multiply( direction, ap );
    Scalar sum = 0;
    for ( int i = 0; i < _owned; ++i )
        sum += direction( i ) * ap( i );
    MPI_Allreduce( MPI_IN_PLACE, &sum, 1, MPI_DOUBLE, MPI_SUM, _comm );
    return sum;
}

//---------------------------------------------------------------------------//
Scalar DistributedMultigrid::apply( const Values& residual, const Values& z )
{
    const auto relax = [&]( int step )
    {
        multiply( _correction, _action );
        const Scalar omega = _options.damping( step );
        for ( int i = 0; i < _owned; ++i )
            _correction( i ) +=
                omega * _inverse( i ) * ( residual( i ) - _action( i ) );
    };
    const Scalar omega = _options.damping( 0 );
    for ( int i = 0; i < _owned; ++i )
        _correction( i ) = omega * _inverse( i ) * residual( i );
    for ( int j = 1; j < _options.sweeps; ++j )
        relax( j );
    multiply( _correction, _action );
    std::fill( _local_rhs.begin(), _local_rhs.end(), Scalar( 0 ) );
    for ( int i = 0; i < _owned; ++i )
        _local_rhs[_parent[i]] += residual( i ) - _action( i );

    MPI_Gatherv( _local_rhs.data(), _count[_rank], MPI_DOUBLE, _rhs.data(),
                 _count.data(), _offset.data(), MPI_DOUBLE, 0, _comm );
    if ( _rank == 0 )
        _coarse.apply( _rhs, _solution );
    MPI_Scatterv( _solution.data(), _count.data(), _offset.data(), MPI_DOUBLE,
                  _local_correction.data(), _count[_rank], MPI_DOUBLE, 0,
                  _comm );
    for ( int i = 0; i < _owned; ++i )
        _correction( i ) += _local_correction[_parent[i]];
    for ( int j = _options.sweeps; j-- > 0; )
        relax( j );

    Scalar sum = 0;
    for ( int i = 0; i < _owned; ++i )
    {
        z( i ) = _correction( i );
        sum += z( i ) * residual( i );
    }
    MPI_Allreduce( MPI_IN_PLACE, &sum, 1, MPI_DOUBLE, MPI_SUM, _comm );
    return sum;
}

} // namespace linear
} // namespace heliosk

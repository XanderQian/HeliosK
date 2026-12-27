//---------------------------------------------------------------------------//
/*!
  \file pressure_projection.cpp
  \brief Composite finite-volume pressure operator and Krylov iteration.
*/
#include "vof/pressure_projection.hpp"

#include "linear_solver/conjugate_gradient.hpp"
#include "linear_solver/octree_multigrid.hpp"
#ifdef KOKKOS_ENABLE_CUDA
#include "vof/pressure_cycle.hpp"
#else
#include "linear_solver/distributed_multigrid.hpp"
#endif

#include <bit>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <string>
#include <unordered_map>

namespace heliosk
{
namespace vof
{

//---------------------------------------------------------------------------//
PressureProjection::PressureProjection( const Mesh& mesh,
                                        linear::MultigridOptions options )
    : _grid( mesh.globalGrid() )
    , _comm( _grid->comm() )
    , _n( mesh.blockCells() )
    , _size( _n[0] * _n[1] * _n[2] )
    , _owned( _size * mesh.numLocalBlocks() )
    , _block{ _size, _n[1], _n[2], mesh.haloWidth() }
{
    const Scalar root = mesh.cellSize( 0 );
    for ( int d = 0; d < 3; ++d )
        if ( std::abs( mesh.cellSize( d ) - root ) > 1.e-12 * root ||
             ( mesh.maxLevel() > 0 && mesh.blockShape().refine_ratio[d] != 2 ) )
            throw std::invalid_argument( "Projection requires cubic cells "
                                         "and isotropic refinement" );
    if ( !host && _grid->commSize() != 1 )
        throw std::invalid_argument(
            "GPU pressure projection requires one MPI rank" );
    if ( !host && _n[0] == _n[1] && _n[1] == _n[2] &&
         std::has_single_bit( static_cast<unsigned>( _n[0] ) ) )
        _stencil.axis_bits = std::countr_zero( static_cast<unsigned>( _n[0] ) );
    const int bits = _stencil.axis_bits;
    _stencil.neighbor = Neighbors( "pressure_neighbors", _owned >> bits );
    auto neighbor =
        bits ? Neighbors::host_mirror_type( "cell_adjacency", _owned )
             : Kokkos::create_mirror_view( _stencil.neighbor );
    std::vector<Scalar> widths( _owned );
    std::vector<CoarseFace> transitions;
    for ( int lid = 0; lid < mesh.numLocalBlocks(); ++lid )
    {
        const Scalar h = mesh.cellSize( _grid->localLeaf( lid ).level, 0 );
        _volume += _size * h * h * h;
        const int stride[3] = { _n[1] * _n[2], _n[2], 1 };
        for ( int i = lid * _size; i < ( lid + 1 ) * _size; ++i )
        {
            widths[i] = h;
            for ( int d = 0; d < 3; ++d )
            {
                const int j = i / stride[d] % _n[d];
                neighbor( i, 2 * d ) = j > 0 ? i - stride[d] + 1 : 0;
                neighbor( i, 2 * d + 1 ) =
                    j + 1 < _n[d] ? i + stride[d] + 1 : 0;
            }
        }
    }
    _volume = sum( _volume );
    connectBlocks( neighbor, widths, transitions );
#ifdef KOKKOS_ENABLE_CUDA
    _cycle = std::make_unique<PressureCycle>( options.cuda_graph );
    if ( !options.enabled )
        _cycle->hierarchy.build( mesh, neighbor, transitions );
#endif
    if ( options.enabled && _grid->commSize() == 1 )
    {
        std::vector<linear::Multigrid::Leaf> leaves;
        for ( int b = 0; b < mesh.numLocalBlocks(); ++b )
        {
            const auto& leaf = _grid->localLeaf( b );
            leaves.push_back( { leaf.level, static_cast<int>( leaf.coord[0] ),
                                static_cast<int>( leaf.coord[1] ),
                                static_cast<int>( leaf.coord[2] ) } );
        }
        _multigrid = std::make_unique<linear::OctreeMultigrid>();
        _multigrid->build( _n, leaves, neighbor, transitions, options );
    }
    if ( bits )
    {
        auto planes = Kokkos::create_mirror_view( _stencil.neighbor );
        for ( int f = 0; f < 6; ++f )
        {
            const int shift = ( 2 - f / 2 ) * bits;
            const int mask = ( 1 << shift ) - 1;
            const int edge = ( f & 1 ) ? _n[0] - 1 : 0;
            for ( int j = 0; j < planes.extent_int( 0 ); ++j )
            {
                const int i = ( ( j & ~mask ) << bits ) | ( edge << shift ) |
                              ( j & mask );
                planes( j, f ) = neighbor( i, f );
            }
        }
        Kokkos::deep_copy( _stencil.neighbor, planes );
    }
    else
        Kokkos::deep_copy( _stencil.neighbor, neighbor );
    _stencil.transition =
        Kokkos::View<CoarseFace*>( "pressure_transitions", transitions.size() );
    auto faces = Kokkos::create_mirror_view( _stencil.transition );
    for ( std::size_t i = 0; i < transitions.size(); ++i )
        faces( i ) = transitions[i];
    Kokkos::deep_copy( _stencil.transition, faces );
    _h = Values( "cell_width", widths.size() );
    auto h = Kokkos::create_mirror_view( _h );
    for ( std::size_t i = 0; i < widths.size(); ++i )
        h( i ) = widths[i];
    Kokkos::deep_copy( _h, h );

    // Allocate once per mesh. Only quantities exchanged across MPI ranks
    // need extra entries for adjacent off-rank cells.
    const auto n = widths.size();
    _mixture = { Values( "liquid_fraction", n ),
                 Values( "density", n ),
                 Values( "curvature", n ),
                 { Values( "velocity_x", n ), Values( "velocity_y", n ),
                   Values( "velocity_z", n ) } };
    _stencil.weight = Weights( "pressure_conductance", _owned );
    _impulse = Values( "pressure_impulse", n );
    _direction = Values( "pressure_direction", n );
    _rhs = Values( "tentative_divergence", _owned );
    _diagonal = Values( "pressure_diagonal", _owned );
    _residual = Values( "pressure_residual", _owned );
    _ap = Values( "pressure_action", _owned );
    _z = Values( "preconditioned_residual", _owned );
#ifndef KOKKOS_ENABLE_CUDA
    if ( options.enabled && _grid->commSize() > 1 )
        _distributed = std::make_unique<linear::DistributedMultigrid>(
            mesh, _stencil, options, _imports, _exports, _begin_import,
            _begin_export, _ghost, _source );
#endif
}

//---------------------------------------------------------------------------//
PressureProjection::~PressureProjection() = default;

//---------------------------------------------------------------------------//
int PressureProjection::project( MixtureState& state, Cells<1>& pressure,
                                 Cells<1>& curvature, Faces<1>& velocity,
                                 const PhaseProperties& properties, Scalar dt,
                                 Scalar tolerance, int max_iterations )
{
    if ( state.layout()->localGrid()->globalGridPtr() != _grid || !( dt > 0 ) ||
         !( tolerance > 0 ) || max_iterations < 0 )
        throw std::invalid_argument(
            "Invalid projection parameters or obsolete octree" );

    const auto q = state.view();
    const auto p = pressure.view();
    const auto k = curvature.view();

    const auto block = _block;
    const auto phase = _mixture;
    const auto impulse = _impulse;
    Kokkos::parallel_for(
        "vof_tentative_velocity", _owned, KOKKOS_LAMBDA( int i ) {
            const auto s = block.cellIndex( i );
            const int b = i / block.size;
            phase.c( i ) = q( b, s[0], s[1], s[2], 0 );
            phase.rho( i ) = properties.density( phase.c( i ) );
            if ( properties.sigma != 0 )
                phase.kappa( i ) = k( b, s[0], s[1], s[2], 0 );
            impulse( i ) = dt * p( b, s[0], s[1], s[2], 0 );
            for ( int d = 0; d < 3; ++d )
                phase.u[d]( i ) =
                    q( b, s[0], s[1], s[2], d + 1 ) / phase.rho( i );
        } );
    exchange( phase.c );
    exchange( phase.rho );
    if ( properties.sigma != 0 )
        exchange( phase.kappa );
    for ( const auto& u : phase.u )
        exchange( u );

    const Scalar capillary = dt * properties.sigma;
    projectFaces<false>( state, pressure, velocity, dt, capillary );
    // The final true residual already exchanged the converged impulse.
    const int iterations = solve( dt, tolerance, max_iterations );
    projectFaces<true>( state, pressure, velocity, dt, capillary );
    return iterations;
}

//---------------------------------------------------------------------------//
template <bool Correct>
void PressureProjection::projectFaces( MixtureState& state, Cells<1>& pressure,
                                       Faces<1>& velocity, Scalar dt,
                                       Scalar capillary )
{
    const auto q = state.view();
    const auto p = pressure.view();
    const auto block = _block;
    const auto phase = _mixture;
    const auto impulse = _impulse;
    const auto h = _h;
    const auto stencil = _stencil;
    const auto rhs = _rhs;
    const auto diagonal = _diagonal;
    const auto v = faceViews( velocity );
    const auto n = _n;
    // Each leaf gathers all six incident fluxes. The same predictor and
    // pressure jump enter the divergence and the final transport speed.
    Kokkos::parallel_for(
        Correct ? "vof_project_velocity" : "vof_pressure_system", _owned,
        KOKKOS_LAMBDA( int i ) {
            const auto s = block.cellIndex( i );
            const int b = i / block.size;
            const Scalar area = h( i ) * h( i );
            Scalar divergence = 0, diag = 0;
            for ( int d = 0; d < 3; ++d )
            {
                Scalar correction = 0;
                const auto& u = phase.u[d];
                for ( int side = 0; side < 2; ++side )
                {
                    const int f = 2 * d + side;
                    const int other = stencil.adjacent( i, f );
                    const int sign = 2 * side - 1;
                    Scalar predictor = 0, jump = 0, weight = 0, gradient = 0;
                    if ( other > 0 )
                    {
                        const int j = other - 1;
                        predictor = 0.5 * ( u( i ) + u( j ) );
                        jump = phase.jump( i, j, capillary );
                        if ( Correct )
                            gradient = impulse( i ) - impulse( j );
                        else
                        {
                            weight = 2 * h( i ) /
                                     ( phase.rho( i ) + phase.rho( j ) );
                            diag += weight;
                        }
                    }
                    else if ( other < 0 )
                    {
                        const auto& face = stencil.transition( -other - 1 );
                        const int a = face.a;
                        const Scalar mean = face.mean( u );
                        predictor =
                            ( i == a ? mean : u( i ) ) + ( u( a ) - mean ) / 3;
                        for ( int j = 0; j < 4; ++j )
                            jump +=
                                0.25 * phase.jump( a, face.b[j], capillary );
                        if ( Correct )
                            gradient = impulse( a ) - face.mean( impulse );
                        else
                        {
                            const Scalar g =
                                2 * h( a ) * h( a ) /
                                ( h( a ) * phase.rho( a ) +
                                  h( face.b[0] ) * face.mean( phase.rho ) );
                            weight = i == a ? g : -0.25 * g;
                            diag += i == a ? g : 0.0625 * g;
                        }
                    }
                    if ( Correct )
                    {
                        const Scalar delta = sign * stencil.weight( i, f ) /
                                             area * ( jump + gradient );
                        correction += delta;
                        // The positive interior face is also the low face
                        // of its neighbour. Write each storage slot once.
                        if ( side == 0 || s[d] + 1 == block.ng + n[d] )
                        {
                            auto t = s;
                            t[d] += side;
                            v[d]( b, t[0], t[1], t[2], 0 ) = predictor + delta;
                        }
                    }
                    else
                    {
                        stencil.weight( i, f ) = weight;
                        divergence += sign * area * predictor + weight * jump;
                    }
                }
                if ( Correct )
                    q( b, s[0], s[1], s[2], d + 1 ) +=
                        0.5 * phase.rho( i ) * correction;
            }
            if ( Correct )
                p( b, s[0], s[1], s[2], 0 ) = impulse( i ) / dt;
            else
            {
                rhs( i ) = -divergence;
                diagonal( i ) = diag;
            }
        } );
}

//---------------------------------------------------------------------------//
void PressureProjection::connectBlocks( Neighbors::host_mirror_type& neighbor,
                                        std::vector<Scalar>& widths,
                                        std::vector<CoarseFace>& transitions )
{
    using Kind = Cabana::Grid::AdaptiveNeighborKind;
    const auto& grid = *_grid;
    const int rank = grid.commRank();
    std::unordered_map<long long, int> remote;
    auto index = [&]( int gid, const Index& s )
    {
        if ( grid.ownerRank( gid ) == rank )
            return grid.globalToLocal( gid ) * _size + offset( s );
        const auto key = static_cast<long long>( gid ) * _size + offset( s );
        auto [it, added] =
            remote.try_emplace( key, static_cast<int>( widths.size() ) );
        if ( added )
            widths.push_back(
                grid.cellSize( grid.globalLeaf( gid ).level, 0 ) );
        return it->second;
    };

    // Visit only the positive side on like-level pairs and only the
    // coarse side on unlike-level pairs, including across periodic seams.
    for ( int gid = 0; gid < grid.numGlobalLeaves(); ++gid )
        for ( int d = 0; d < 3; ++d )
            for ( int sign : { -1, 1 } )
            {
                Index step{};
                step[d] = sign;
                const auto& block = grid.globalLeaf( gid );
                const auto nb = grid.queryNeighbor( block, step );
                if ( nb.kind == Kind::PhysicalBoundary ||
                     nb.kind == Kind::Coarser ||
                     ( sign < 0 && nb.kind == Kind::SameLevel ) )
                    continue;
                const bool finer = nb.kind == Kind::Finer;
                const int u = ( d + 1 ) % 3, v = ( d + 2 ) % 3;
                const int scale = finer ? 2 : 1;
                for ( int m = 0; m < scale * scale; ++m )
                {
                    Index child{};
                    child[d] = sign < 0;
                    child[u] = m % scale;
                    child[v] = m / scale;
                    const int next =
                        finer ? grid.findFinerNeighborChild(
                                    block.level, nb.wrapped_same_coord, child )
                              : nb.gid;
                    if ( grid.ownerRank( gid ) != rank &&
                         grid.ownerRank( next ) != rank )
                        continue;
                    Index a{}, b{};
                    a[d] = sign > 0 ? _n[d] - 1 : 0;
                    b[d] = sign > 0 ? 0 : _n[d] - 1;
                    for ( int i = 0; i < _n[u] / scale; ++i )
                        for ( int j = 0; j < _n[v] / scale; ++j )
                        {
                            a[u] = child[u] * ( _n[u] / scale ) + i;
                            a[v] = child[v] * ( _n[v] / scale ) + j;
                            CoarseFace face{ index( gid, a ), {} };
                            for ( int l = 0; l < scale * scale; ++l )
                            {
                                b[u] = scale * i + l % scale;
                                b[v] = scale * j + l / scale;
                                face.b[l] = index( next, b );
                            }
                            const int f = 2 * d + ( sign > 0 );
                            if ( finer )
                                transitions.push_back( face );
                            const int code =
                                -static_cast<int>( transitions.size() );
                            if ( face.a < _owned )
                                neighbor( face.a, f ) =
                                    finer ? code : face.b[0] + 1;
                            for ( int l = 0; l < scale * scale; ++l )
                                if ( face.b[l] < _owned )
                                    neighbor( face.b[l], f ^ 1 ) =
                                        finer ? code : face.a + 1;
                        }
                }
            }

    const int size = grid.commSize();
    if ( size == 1 )
        return;
    _imports.resize( size );
    _exports.resize( size );
    _begin_import.resize( size );
    _begin_export.resize( size );
    for ( auto [key, slot] : remote )
        ++_imports[grid.ownerRank( key / _size )];
    MPI_Alltoall( _imports.data(), 1, MPI_INT, _exports.data(), 1, MPI_INT,
                  _comm );
    std::exclusive_scan( _imports.begin(), _imports.end(),
                         _begin_import.begin(), 0 );
    std::exclusive_scan( _exports.begin(), _exports.end(),
                         _begin_export.begin(), 0 );
    auto cursor = _begin_import;
    std::vector<int> requested( remote.size() );
    _ghost.resize( requested.size() );
    _source.resize( _begin_export.back() + _exports.back() );
    for ( auto [key, slot] : remote )
    {
        const int owner = grid.ownerRank( key / _size );
        const int j = cursor[owner]++;
        requested[j] =
            key - static_cast<long long>( grid.rankOffsets()[owner] ) * _size;
        _ghost[j] = slot;
    }
    MPI_Alltoallv( requested.data(), _imports.data(), _begin_import.data(),
                   MPI_INT, _source.data(), _exports.data(),
                   _begin_export.data(), MPI_INT, _comm );
    _outgoing.resize( _source.size() );
    _incoming.resize( _ghost.size() );
}

//---------------------------------------------------------------------------//
void PressureProjection::exchange( const Values& x )
{
    if ( _grid->commSize() == 1 )
        return;
    for ( std::size_t j = 0; j < _source.size(); ++j )
        _outgoing[j] = x( _source[j] );
    MPI_Alltoallv( _outgoing.data(), _exports.data(), _begin_export.data(),
                   MPI_DOUBLE, _incoming.data(), _imports.data(),
                   _begin_import.data(), MPI_DOUBLE, _comm );
    for ( std::size_t j = 0; j < _ghost.size(); ++j )
        x( _ghost[j] ) = _incoming[j];
}

//---------------------------------------------------------------------------//
Scalar PressureProjection::sum( Scalar local ) const
{
    if ( _grid->commSize() != 1 )
        MPI_Allreduce( MPI_IN_PLACE, &local, 1, MPI_DOUBLE, MPI_SUM, _comm );
    return local;
}

//---------------------------------------------------------------------------//
Scalar PressureProjection::gaussSeidel() const
{
    const auto& n = _stencil.neighbor;
    const auto& w = _stencil.weight;
    Kokkos::deep_copy( _z, _residual );
    for ( int i = 0; i < _owned; ++i )
        for ( int f = 1; f < 6; f += 2 )
        {
            const int j = n( i, f ) - 1;
            if ( j > i && j / _size == i / _size )
                _z( j ) += w( i, f ) * ( _z( i ) / _diagonal( i ) );
        }
    for ( int i = 0; i < _owned; ++i )
        _z( i ) /= _diagonal( i );
    Scalar dot = 0;
    for ( int i = _owned; i-- > 0; )
    {
        for ( int f = 5; f > 0; f -= 2 )
        {
            const int j = n( i, f ) - 1;
            if ( j > i && j / _size == i / _size )
                _z( i ) += w( i, f ) * _z( j ) / _diagonal( i );
        }
        dot += _residual( i ) * _z( i );
    }
    return sum( dot );
}

//---------------------------------------------------------------------------//
void PressureProjection::globalMaximum( Defect& defect ) const
{
    if ( _grid->commSize() != 1 )
        MPI_Allreduce( MPI_IN_PLACE, &defect.maximum, 1, MPI_DOUBLE, MPI_MAX,
                       _comm );
}

//---------------------------------------------------------------------------//
PressureProjection::Defect PressureProjection::residual( Scalar dt )
{
    const auto x = _impulse;
    const auto r = _residual;
    const auto rhs = _rhs;
    const auto h = _h;
    const auto stencil = _stencil;
    Scalar moment;
    Kokkos::parallel_reduce(
        "vof_pressure_mean", _owned,
        KOKKOS_LAMBDA( int i, Scalar& integral ) {
            integral += h( i ) * h( i ) * h( i ) * x( i );
        },
        moment );
    const Scalar mean = sum( moment ) / _volume;
    Kokkos::parallel_for(
        "vof_pressure_gauge", _owned,
        KOKKOS_LAMBDA( int i ) { x( i ) -= mean; } );
    exchange( x );
    Defect result;
    Kokkos::parallel_reduce(
        "vof_pressure_residual", _owned,
        KOKKOS_LAMBDA( int i, Defect& defect ) {
            r( i ) = rhs( i ) - stencil.apply( i, x );
            defect.add( r( i ), h( i ), dt );
        },
        result );
    globalMaximum( result );
    return result;
}

//---------------------------------------------------------------------------//
int PressureProjection::solve( Scalar dt, Scalar tolerance, int max_iterations )
{
    auto error = residual( dt );
    if ( error.maximum <= tolerance )
        return 0;
    if ( _multigrid )
        _multigrid->update( _stencil );
#ifdef KOKKOS_ENABLE_CUDA
    if ( !_multigrid )
        _cycle->hierarchy.update( Kokkos::Cuda(), _diagonal, _stencil.weight );
    int it = 0;
    while ( it < max_iterations && std::isfinite( error.maximum ) )
    {
        it += _cycle->advance( *this, dt, tolerance, max_iterations - it );
        // Recompute the true residual before accepting the projected
        // field. If roundoff has accumulated, restart PCG at this impulse.
        error = residual( dt );
        if ( error.maximum <= tolerance )
            return it;
    }
#else
    if ( _distributed )
        _distributed->update();
    const auto h = _h;
    const auto stencil = _stencil;
    const auto direction = _direction;
    const auto ap = _ap;
    const auto precondition = [&]()
    {
        if ( _distributed )
            return _distributed->apply( _residual, _z );
        if ( !_multigrid )
            return gaussSeidel();
        _multigrid->apply( Kokkos::DefaultExecutionSpace{}, _residual, _z,
                           _energy );
        return _energy();
    };
    const auto energy = [&]()
    {
        if ( _distributed )
            return _distributed->energy( direction, ap );
        exchange( direction );
        Scalar local;
        Kokkos::parallel_reduce(
            "vof_pressure_energy", _owned,
            KOKKOS_LAMBDA( int i, Scalar& dot ) {
                ap( i ) = stencil.apply( i, direction );
                dot += direction( i ) * ap( i );
            },
            local );
        return sum( local );
    };
    const auto measure = KOKKOS_LAMBDA( int i, Scalar r )
    {
        return dt * Kokkos::abs( r ) / ( h( i ) * h( i ) * h( i ) );
    };
    const int it = linear::conjugateGradient(
        _owned, _impulse, _residual, _z, direction, ap, tolerance,
        max_iterations, error.maximum, precondition, energy, measure,
        [&]( Scalar local )
        {
            Defect defect{ local };
            globalMaximum( defect );
            return defect.maximum;
        },
        [&]() { return residual( dt ).maximum; } );
    if ( it >= 0 )
        return it;
#endif
    throw std::runtime_error(
        "VOF projection failed to converge, max |dt div u| / tolerance = " +
        std::to_string( error.maximum / tolerance ) );
}

} // namespace vof
} // namespace heliosk

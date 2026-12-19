//---------------------------------------------------------------------------//
/*!
  \file pressure_projection.hpp
  \brief Distributed variable-density projection on a 3-D block octree.
*/
#ifndef HELIOSK_VOF_PRESSURE_PROJECTION_HPP
#define HELIOSK_VOF_PRESSURE_PROJECTION_HPP

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "vof/mixture_fields.hpp"

namespace heliosk
{
namespace vof
{

//---------------------------------------------------------------------------//
/*!
  \brief Choose curvature for the capillary pressure jump at a single face.

  A resolved cut takes precedence over roundoff traces. Keep the original
  jump in C, including on tiny cuts. If a face coincides with a phase jump
  the neighbouring pure cells carry one-sided height estimates. Zero is a
  valid curvature, in particular on a planar sheet.
*/
inline Scalar faceCurvature( Scalar a, Scalar b, Scalar ka, Scalar kb )
{
    const bool left = resolvedCut( a ), right = resolvedCut( b );
    if ( left != right )
        return left ? ka : kb;
    const bool cut_a = a > 0 && a < 1, cut_b = b > 0 && b < 1;
    if ( cut_a != cut_b )
        return cut_a ? ka : kb;
    return 0.5 * ( ka + kb );
}

//---------------------------------------------------------------------------//
/*!
  \brief Composite finite-volume projection for cubic cells on the CPU.

  A pressure degree of freedom resides on each leaf cell. An interior face
  couples its two cells. At a level change a single coarse face couples to
  the area mean of its four fine neighbours. The transpose distributes the
  integrated pressure force to these neighbours. This gives a symmetric
  operator, annihilates linear tangential pressure slopes and avoids applying
  a nonlinear AMR limiter to the iterates of the elliptic solver.

  Only adjacent off-rank cells are exchanged. Rebuild after each regrid.
*/
class PressureProjection
{
    using Values = std::vector<Scalar>;
    using Index = std::array<int, 3>;

    struct Face
    {
        int a, axis, sign, count;
        std::array<int, 4> b{};
        Scalar conductance = 0;
        Scalar jump = 0;

        Scalar mean( const Values& x ) const
        {
            return count == 1
                       ? x[b[0]]
                       : 0.25 * ( x[b[0]] + x[b[1]] + x[b[2]] + x[b[3]] );
        }
    };

  public:
    explicit PressureProjection( const Mesh& mesh )
        : _grid( mesh.globalGrid() )
        , _comm( _grid->comm() )
        , _ng( mesh.haloWidth() )
        , _n( mesh.blockCells() )
        , _size( _n[0] * _n[1] * _n[2] )
        , _owned( _size * mesh.numLocalBlocks() )
    {
        _faces.reserve( 3UL * _owned +
                        mesh.numLocalBlocks() *
                            ( _n[0] * _n[1] + _n[1] * _n[2] + _n[0] * _n[2] ) );
        const Scalar root = mesh.cellSize( 0 );
        for ( int d = 0; d < 3; ++d )
            if ( std::abs( mesh.cellSize( d ) - root ) > 1.e-12 * root ||
                 ( mesh.maxLevel() > 0 &&
                   mesh.blockShape().refine_ratio[d] != 2 ) )
                throw std::invalid_argument( "Projection requires cubic cells "
                                             "and isotropic refinement" );
        _h.resize( _owned );
        for ( int lid = 0; lid < mesh.numLocalBlocks(); ++lid )
        {
            const auto level = _grid->localLeaf( lid ).level;
            const Scalar h = mesh.cellSize( level, 0 );
            for ( int c = lid * _size; c < ( lid + 1 ) * _size; ++c )
            {
                _h[c] = h;
                const auto ijk = localIndex( c );
                for ( int d = 0; d < 3; ++d )
                    if ( ijk[d] + 1 < _n[d] )
                    {
                        Index next = ijk;
                        ++next[d];
                        _faces.push_back(
                            { c, d, 1, 1, { lid * _size + offset( next ) } } );
                    }
            }
        }
        _interior = _faces.size();
        connectBlocks();
    }

    //-----------------------------------------------------------------------//
    /*!
      \brief Project the tentative momentum and form transport velocities.
      \param pressure Physical pressure, volume-mean gauge, also initial guess.
      \param curvature Initialized on all owned cells when sigma is nonzero.
      \param tolerance Upper bound on max(abs(dt * div(u_face))).
      \return Number of Krylov iterations. Throws before writing unconverged
      fields.
    */
    int project( MixtureState& state, Cells<1>& pressure, Cells<1>& curvature,
                 Faces<1>& velocity, const PhaseProperties& properties,
                 Scalar dt, Scalar tolerance, int max_iterations )
    {
        if ( state.layout()->localGrid()->globalGridPtr() != _grid ||
             !( dt > 0 ) || !( tolerance > 0 ) || max_iterations < 0 )
            throw std::invalid_argument(
                "Invalid projection parameters or obsolete octree" );

        const auto q = state.view();
        const auto p = pressure.view();
        const auto k = curvature.view();
        const auto n = _h.size();
        Values c( n ), rho( n ), kappa( n ), impulse( n );
        std::array<Values, 3> u{ Values( n ), Values( n ), Values( n ) };
        for ( int i = 0; i < _owned; ++i )
        {
            const auto s = cellIndex( i );
            const int b = i / _size;
            c[i] = q( b, s[0], s[1], s[2], 0 );
            rho[i] = properties.density( c[i] );
            if ( properties.sigma != 0 )
                kappa[i] = k( b, s[0], s[1], s[2], 0 );
            impulse[i] = dt * p( b, s[0], s[1], s[2], 0 );
            for ( int d = 0; d < 3; ++d )
                u[d][i] = q( b, s[0], s[1], s[2], d + 1 ) / rho[i];
        }
        exchange( c );
        exchange( rho );
        if ( properties.sigma != 0 )
            exchange( kappa );
        for ( auto& v : u )
            exchange( v );

        // The coarse-face predictor is the distance-weighted mean. Preserve
        // resolved fine tangential variations about that mean.
        auto normalSpeed = [&]( const Face& f, int j )
        {
            const auto& v = u[f.axis];
            if ( f.count == 1 )
                return 0.5 * ( v[f.a] + v[f.b[0]] );
            return v[f.b[j]] + ( v[f.a] - f.mean( v ) ) / 3;
        };

        Values rhs( _owned ), diagonal( _owned );
        for ( auto& f : _faces )
        {
            const Scalar h = _h[f.a];
            const Scalar area = h * h;
            f.conductance =
                2 * area / ( h * rho[f.a] + _h[f.b[0]] * f.mean( rho ) );
            f.jump = 0;
            if ( properties.sigma != 0 )
            {
                for ( int j = 0; j < f.count; ++j )
                {
                    const int a = f.a, b = f.b[j];
                    if ( c[a] == c[b] )
                        continue;
                    const Scalar kf =
                        faceCurvature( c[a], c[b], kappa[a], kappa[b] );
                    f.jump +=
                        dt * properties.sigma * kf * ( c[b] - c[a] ) / f.count;
                }
            }
            if ( f.a < _owned )
                diagonal[f.a] += f.conductance;
            for ( int j = 0; j < f.count; ++j )
            {
                const Scalar flux = ( f.sign * area * normalSpeed( f, j ) +
                                      f.conductance * f.jump ) /
                                    f.count;
                if ( f.a < _owned )
                    rhs[f.a] -= flux;
                if ( f.b[j] < _owned )
                {
                    rhs[f.b[j]] += flux;
                    diagonal[f.b[j]] += f.conductance / ( f.count * f.count );
                }
            }
        }

        const int iterations =
            solve( impulse, rhs, diagonal, dt, tolerance, max_iterations );
        exchange( impulse );
        const auto v = faceViews( velocity );
        for ( int d = 0; d < 3; ++d )
            Kokkos::deep_copy( v[d],
                               Scalar( 0 ) ); // impermeable free-slip faces

        for ( int i = 0; i < _owned; ++i )
        {
            const auto s = cellIndex( i );
            p( i / _size, s[0], s[1], s[2], 0 ) = impulse[i] / dt;
        }

        // Write both copies of a shared face. Averaging the two corrections
        // per direction to the cell velocity keeps a uniform flow unchanged.
        auto setFace = [&]( int i, int d, int sign, Scalar speed, Scalar delta )
        {
            if ( i >= _owned )
                return;
            auto s = cellIndex( i );
            q( i / _size, s[0], s[1], s[2], d + 1 ) += 0.5 * rho[i] * delta;
            s[d] += sign > 0;
            v[d]( i / _size, s[0], s[1], s[2], 0 ) = speed;
        };
        for ( const auto& f : _faces )
        {
            const Scalar delta =
                f.sign * f.conductance / ( _h[f.a] * _h[f.a] ) *
                ( f.jump - ( f.mean( impulse ) - impulse[f.a] ) );
            Scalar mean = 0;
            for ( int j = 0; j < f.count; ++j )
            {
                const Scalar speed = normalSpeed( f, j ) + delta;
                mean += speed / f.count;
                setFace( f.b[j], f.axis, -f.sign, speed, delta );
            }
            setFace( f.a, f.axis, f.sign, mean, delta );
        }
        return iterations;
    }

  private:
    int offset( const Index& s ) const
    {
        return ( s[0] * _n[1] + s[1] ) * _n[2] + s[2];
    }

    Index localIndex( int c ) const
    {
        return { ( c % _size ) / ( _n[1] * _n[2] ), c / _n[2] % _n[1],
                 c % _n[2] };
    }

    Index cellIndex( int c ) const
    {
        auto s = localIndex( c );
        for ( int& x : s )
            x += _ng;
        return s;
    }

    //-----------------------------------------------------------------------//
    //! Assemble shared faces from Cabana's replicated block topology only.
    void connectBlocks()
    {
        using Kind = Cabana::Grid::AdaptiveNeighborKind;
        const auto& grid = *_grid;
        const int rank = grid.commRank();
        std::unordered_map<long long, int> remote;
        auto index = [&]( int gid, const Index& s )
        {
            if ( grid.ownerRank( gid ) == rank )
                return grid.globalToLocal( gid ) * _size + offset( s );
            const auto key =
                static_cast<long long>( gid ) * _size + offset( s );
            auto [it, added] =
                remote.try_emplace( key, static_cast<int>( _h.size() ) );
            if ( added )
                _h.push_back(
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
                                        block.level, nb.wrapped_same_coord,
                                        child )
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
                                Face face{ index( gid, a ), d, sign,
                                           scale * scale };
                                for ( int l = 0; l < face.count; ++l )
                                {
                                    b[u] = scale * i + l % scale;
                                    b[v] = scale * j + l / scale;
                                    face.b[l] = index( next, b );
                                }
                                _faces.push_back( face );
                            }
                    }
                }

        const int size = grid.commSize();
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
                key -
                static_cast<long long>( grid.rankOffsets()[owner] ) * _size;
            _ghost[j] = slot;
        }
        MPI_Alltoallv( requested.data(), _imports.data(), _begin_import.data(),
                       MPI_INT, _source.data(), _exports.data(),
                       _begin_export.data(), MPI_INT, _comm );
        _outgoing.resize( _source.size() );
        _incoming.resize( _ghost.size() );
    }

    void exchange( Values& x )
    {
        if ( _grid->commSize() == 1 )
            return;
        for ( std::size_t j = 0; j < _source.size(); ++j )
            _outgoing[j] = x[_source[j]];
        MPI_Alltoallv( _outgoing.data(), _exports.data(), _begin_export.data(),
                       MPI_DOUBLE, _incoming.data(), _imports.data(),
                       _begin_import.data(), MPI_DOUBLE, _comm );
        for ( std::size_t j = 0; j < _ghost.size(); ++j )
            x[_ghost[j]] = _incoming[j];
    }

    //-----------------------------------------------------------------------//
    //! Negative integrated divergence of the pressure gradient, B^T W B.
    void apply( Values& x, Values& y )
    {
        exchange( x );
        std::fill( y.begin(), y.end(), 0 );
        for ( const auto& f : _faces )
        {
            const Scalar flux = f.conductance * ( x[f.a] - f.mean( x ) );
            if ( f.a < _owned )
                y[f.a] += flux;
            for ( int j = 0; j < f.count; ++j )
                if ( f.b[j] < _owned )
                    y[f.b[j]] -= flux / f.count;
        }
    }

    //! Symmetric Gauss-Seidel on block interiors with the full diagonal.
    void precondition( const Values& r, const Values& diagonal,
                       Values& z ) const
    {
        z = r;
        for ( std::size_t i = 0; i < _interior; ++i )
        {
            const auto& f = _faces[i];
            z[f.b[0]] += f.conductance * ( z[f.a] / diagonal[f.a] );
        }
        for ( int i = 0; i < _owned; ++i )
            z[i] /= diagonal[i];
        for ( std::size_t i = _interior; i-- > 0; )
        {
            const auto& f = _faces[i];
            z[f.a] += f.conductance * z[f.b[0]] / diagonal[f.a];
        }
    }

    Scalar dot( const Values& a, const Values& b ) const
    {
        const Scalar local = std::inner_product( a.begin(), a.begin() + _owned,
                                                 b.begin(), Scalar( 0 ) );
        Scalar total;
        MPI_Allreduce( &local, &total, 1, MPI_DOUBLE, MPI_SUM, _comm );
        return total;
    }

    Scalar defect( const Values& r, Scalar dt ) const
    {
        Scalar local = 0, global;
        for ( int i = 0; i < _owned; ++i )
        {
            const Scalar h = _h[i];
            const Scalar value = dt * std::abs( r[i] ) / ( h * h * h );
            local = std::isfinite( value )
                        ? std::max( local, value )
                        : std::numeric_limits<Scalar>::infinity();
        }
        MPI_Allreduce( &local, &global, 1, MPI_DOUBLE, MPI_MAX, _comm );
        return global;
    }

    //! Fix the pressure null mode for closed and periodic domains.
    void removeMean( Values& x ) const
    {
        Scalar moments[2]{};
        for ( int i = 0; i < _owned; ++i )
        {
            const Scalar vol = _h[i] * _h[i] * _h[i];
            moments[0] += vol * x[i];
            moments[1] += vol;
        }
        MPI_Allreduce( MPI_IN_PLACE, moments, 2, MPI_DOUBLE, MPI_SUM, _comm );
        for ( int i = 0; i < _owned; ++i )
            x[i] -= moments[0] / moments[1];
    }

    int solve( Values& x, const Values& rhs, const Values& diagonal, Scalar dt,
               Scalar tolerance, int max_iterations )
    {
        Values r( _owned ), z( _owned ), ap( _owned ), direction( x.size() );
        auto residual = [&]()
        {
            removeMean( x );
            apply( x, ap );
            for ( int i = 0; i < _owned; ++i )
                r[i] = rhs[i] - ap[i];
            return defect( r, dt );
        };
        Scalar error = residual();
        if ( error <= tolerance )
            return 0;
        Scalar prev = 0;
        for ( int it = 1; it <= max_iterations; ++it )
        {
            precondition( r, diagonal, z );
            const Scalar rz = dot( r, z );
            const Scalar beta = prev > 0 ? rz / prev : 0;
            for ( int i = 0; i < _owned; ++i )
                direction[i] = z[i] + beta * direction[i];
            apply( direction, ap );
            const Scalar denom = dot( direction, ap );
            if ( !( denom > 0 ) || !std::isfinite( denom ) )
                break;
            const Scalar alpha = rz / denom;
            for ( int i = 0; i < _owned; ++i )
            {
                x[i] += alpha * direction[i];
                r[i] -= alpha * ap[i];
            }
            prev = rz;
            error = defect( r, dt );
            if ( error <= tolerance )
            {
                // Recurrence residuals can drift at a large density ratio.
                error = residual();
                if ( error <= tolerance )
                    return it;
                prev = 0;
            }
        }
        throw std::runtime_error(
            "VOF projection failed to converge, max |dt div u| / tolerance = " +
            std::to_string( error / tolerance ) );
    }

    std::shared_ptr<Mesh::GlobalGrid> _grid;
    MPI_Comm _comm;
    int _ng;
    Index _n;
    int _size, _owned;
    std::size_t _interior;
    std::vector<Face> _faces;
    Values _h;
    std::vector<int> _imports, _exports, _begin_import, _begin_export, _ghost,
        _source;
    Values _outgoing, _incoming;
};

} // namespace vof
} // namespace heliosk

#endif // end HELIOSK_VOF_PRESSURE_PROJECTION_HPP

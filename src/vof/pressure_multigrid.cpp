//---------------------------------------------------------------------------//
/*!
  \file pressure_multigrid.cpp
  \brief Geometric pressure restriction, Galerkin assembly and relaxation.
*/
#include "vof/pressure_multigrid.hpp"

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace heliosk
{
namespace vof
{

//---------------------------------------------------------------------------//
void PressureMultigrid::build(
    const Mesh& mesh,
    const PressureProjection::Neighbors::host_mirror_type& neighbor,
    const std::vector<PressureProjection::CoarseFace>& transitions )
{
    if ( mesh.globalGrid()->commSize() != 1 )
        throw std::invalid_argument( "Pressure multigrid requires one rank" );
    const int cells = neighbor.extent_int( 0 );
    const auto n = mesh.blockCells();
    _offset = { 0 };
    int count = cells;
    for ( int scale = 2;
          n[0] % scale == 0 && n[1] % scale == 0 && n[2] % scale == 0;
          scale *= 2 )
    {
        count /= 8;
        if ( count <= 1 )
            break;
        _offset.push_back( _offset.back() + count );
    }
    const int levels = _offset.size() - 1;
    const int coarse = _offset.back();
    _ancestor = decltype( _ancestor )( "pressure_ancestors", cells, levels );
    _child = decltype( _child )( "pressure_children", coarse );
    auto ancestor = Kokkos::create_mirror_view( _ancestor );
    auto child = Kokkos::create_mirror_view( _child );
    for ( int i = 0; i < cells; ++i )
    {
        const int z = i % n[2], y = i / n[2] % n[1], x = i / ( n[2] * n[1] );
        int index = i;
        for ( int l = 0; l < levels; ++l )
        {
            const int shift = l + 1;
            const int parent =
                _offset[l] +
                ( ( ( x >> shift ) * ( n[1] >> shift ) + ( y >> shift ) ) *
                      ( n[2] >> shift ) +
                  ( z >> shift ) );
            ancestor( i, l ) = parent;
            const int octant = 4 * ( ( x >> l ) & 1 ) + 2 * ( ( y >> l ) & 1 ) +
                               ( ( z >> l ) & 1 );
            child( parent, octant ) = index;
            index = parent;
        }
    }
    Kokkos::deep_copy( _ancestor, ancestor );
    Kokkos::deep_copy( _child, child );

    // At a 2:1 transition the four fine pressures share one parent,
    // so their average is that parent's pressure. Keep one positive
    // conductance from the coarse side for both incident rows.
    std::vector<std::vector<std::pair<int, int>>> links( coarse );
    for ( int i = 0; i < cells; ++i )
        for ( int f = 0; f < 6; ++f )
        {
            const int code = neighbor( i, f );
            int j = code - 1;
            if ( code < 0 )
            {
                const auto& face = transitions[-code - 1];
                if ( i != face.a )
                    continue;
                j = face.b[0];
            }
            else if ( j <= i )
                continue;
            for ( int l = 0; l < levels; ++l )
            {
                const int a = ancestor( i, l ), b = ancestor( j, l );
                if ( a == b )
                    break;
                links[a].emplace_back( b, 6 * i + f );
                links[b].emplace_back( a, 6 * i + f );
            }
        }
    std::vector<int> row{ 0 }, column, first, face;
    for ( auto& incident : links )
    {
        std::sort( incident.begin(), incident.end() );
        int last = -1;
        for ( auto [j, f] : incident )
        {
            if ( j != last )
            {
                first.push_back( face.size() );
                column.push_back( j );
                last = j;
            }
            face.push_back( f );
        }
        row.push_back( column.size() );
    }
    first.push_back( face.size() );
    const auto copy = []( const char* label, const std::vector<int>& data )
    {
        Kokkos::View<int*> v( Kokkos::ViewAllocateWithoutInitializing( label ),
                              data.size() );
        Kokkos::deep_copy( v, Kokkos::View<const int*, Kokkos::HostSpace,
                                           Kokkos::MemoryUnmanaged>(
                                  data.data(), data.size() ) );
        return v;
    };
    _row = copy( "pressure_row", row );
    _column = copy( "pressure_column", column );
    _first = copy( "pressure_first_face", first );
    _face = copy( "pressure_faces", face );
    _conductance = Values( "coarse_conductance", column.size() );
    _inverse = Values( "coarse_inverse_diagonal", coarse );
    _sum = Values( "restricted_pressure_residual", coarse );
    _correction = Values( "coarse_pressure_correction", coarse );
}

//---------------------------------------------------------------------------//
void PressureMultigrid::update( const ExecutionSpace& exec,
                                const Values& diagonal,
                                const PressureProjection::Weights& weight )
{
    _diagonal = diagonal;
    const auto row = _row, first = _first, face = _face;
    const auto inverse = _inverse, g = _conductance;
    using Range = Kokkos::RangePolicy<ExecutionSpace, Kokkos::IndexType<int>>;
    Kokkos::parallel_for(
        "vof_galerkin_conductance", Range( exec, 0, _offset.back() ),
        KOKKOS_LAMBDA( int i ) {
            Scalar d = 0;
            for ( int e = row( i ); e < row( i + 1 ); ++e )
            {
                Scalar sum = 0;
                for ( int f = first( e ); f < first( e + 1 ); ++f )
                {
                    const int id = face( f );
                    sum += weight( id / 6, id % 6 );
                }
                d += sum;
                g( e ) = sum;
            }
            inverse( i ) = d > 0 ? 1 / d : 0;
        } );
}

//---------------------------------------------------------------------------//
void PressureMultigrid::apply( const ExecutionSpace& exec,
                               const Values& residual, const Values& z,
                               const Kokkos::View<Scalar>& rz ) const
{
    using Range = Kokkos::RangePolicy<ExecutionSpace, Kokkos::IndexType<int>>;
    const auto child = _child;
    const auto ancestor = _ancestor;
    const auto d = _diagonal, inverse = _inverse, g = _conductance;
    const auto sum = _sum, correction = _correction;
    const auto row = _row, column = _column;
    const int levels = ancestor.extent_int( 1 );
    for ( int l = 0; l < levels; ++l )
    {
        const auto fine = l == 0 ? residual : sum;
        Kokkos::parallel_for(
            "vof_restrict_pressure", Range( exec, _offset[l], _offset[l + 1] ),
            KOKKOS_LAMBDA( int i ) {
                Scalar r = 0;
                for ( int j = 0; j < 8; ++j )
                    r += fine( child( i, j ) );
                sum( i ) = r;
            } );
    }
    // Two damped Jacobi sweeps from zero give a positive symmetric
    // polynomial in D^(-1/2) A D^(-1/2), whose spectrum lies in [0,2].
    Kokkos::parallel_for(
        "vof_coarse_pressure", Range( exec, 0, _offset.back() ),
        KOKKOS_LAMBDA( int i ) {
            constexpr Scalar omega = 0.8;
            Scalar s = 0;
            for ( int e = row( i ); e < row( i + 1 ); ++e )
            {
                const int j = column( e );
                s += g( e ) * inverse( j ) * sum( j );
            }
            correction( i ) =
                omega * inverse( i ) * ( ( 2 - omega ) * sum( i ) + omega * s );
        } );
    Kokkos::parallel_reduce(
        "vof_prolong_pressure", Range( exec, 0, residual.extent_int( 0 ) ),
        KOKKOS_LAMBDA( int i, Scalar& dot ) {
            Scalar value = residual( i ) / d( i );
            for ( int l = 0; l < levels; ++l )
                value += correction( ancestor( i, l ) );
            z( i ) = value;
            dot += value * residual( i );
        },
        rz );
}

} // namespace vof
} // namespace heliosk

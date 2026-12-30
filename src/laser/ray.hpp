//---------------------------------------------------------------------------//
/*! \file ray.hpp
    \brief Migratable ray particles and device-resident adaptive leaf addresses.
 */
#ifndef HELIOSK_LASER_RAY_HPP
#define HELIOSK_LASER_RAY_HPP

#include "math/precision.hpp"
#include "physics/physical_constants.hpp"
#include <Cabana_Core.hpp>
#include <Kokkos_Core.hpp>
#include <algorithm>
#include <vector>
namespace heliosk
{
namespace laser
{
enum RayStatus : int
{
    Active,
    NeedMigrate,
    Absorbed,
    Exited,
    Failed
};
enum RayAttr : int
{
    Position,
    Velocity,
    Power,
    InitialPower,
    PFraction, //!< Fraction of this branch's power in p polarization.
    CriticalDensity,
    Omega,
    PreviousDensity,
    Leaf,
    EntryFace,
    InSubstrate, //!< Last propagating medium is the matched wave substrate.
    BeamId,
    Status,
    Steps,
    Id
};
using RayFields = Cabana::MemberTypes<Scalar[Dim], Scalar[Dim], Scalar, Scalar,
                                      Scalar, Scalar, Scalar, Scalar, int, int,
                                      int, int, int, int, int>;
template <class Space>
using Rays = Cabana::AoSoA<RayFields, Space>;

template <class Space>
struct LeafGeometry
{
    // Address columns: level, coordinates[Dim], owner, local index, global id.
    Kokkos::View<int**, Kokkos::LayoutRight, Space> address;
    Kokkos::View<Scalar**, Kokkos::LayoutRight, Space> low;
    Kokkos::View<Scalar**, Kokkos::LayoutRight, Space> dx;
    Kokkos::Array<Scalar, Dim> domain_low, domain_high, root_width;
    Kokkos::Array<int, Dim> block_cells, refine_ratio, root_blocks;
    int max_level = 0;
    bool axisymmetric = false;

    KOKKOS_INLINE_FUNCTION int cellIndex( int leaf, int d, Scalar x ) const
    {
        const int c = static_cast<int>(
            Kokkos::floor( ( x - low( leaf, d ) ) / dx( leaf, d ) ) );
        return Kokkos::clamp( c, 0, block_cells[d] - 1 );
    }

    KOKKOS_INLINE_FUNCTION Scalar cellVolume( int leaf, int j ) const
    {
        Scalar volume = dx( leaf, 0 ) * dx( leaf, 1 );
        if constexpr ( Dim == 3 )
            volume *= dx( leaf, 2 );
        else if ( axisymmetric )
            volume *= 2 * physics::pi *
                      ( low( leaf, 1 ) + ( j + 0.5 ) * dx( leaf, 1 ) );
        return volume;
    }

    KOKKOS_INLINE_FUNCTION int locate( const Scalar* x ) const
    {
        for ( std::size_t d = 0; d < Dim; ++d )
            if ( x[d] < domain_low[d] || x[d] >= domain_high[d] )
                return -1;
        for ( int level = max_level; level >= 0; --level )
        {
            int coord[Dim];
            for ( std::size_t d = 0; d < Dim; ++d )
                coord[d] = static_cast<int>( Kokkos::floor(
                    ( x[d] - domain_low[d] ) / root_width[d] *
                    ( refine_ratio[d] == 2 ? Kokkos::ldexp( 1.0, level )
                                           : 1.0 ) ) );
            // With no refinement the sorted leaf list is the complete
            // lexicographic product of the root block coordinates.
            if ( max_level == 0 )
            {
                int leaf = 0;
                for ( std::size_t d = 0; d < Dim; ++d )
                {
                    if ( coord[d] < 0 || coord[d] >= root_blocks[d] )
                        return -1;
                    leaf = leaf * root_blocks[d] + coord[d];
                }
                return leaf;
            }
            int first = 0, last = address.extent_int( 0 );
            while ( first < last )
            {
                const int mid = first + ( last - first ) / 2;
                int cmp = address( mid, 0 ) < level
                              ? -1
                              : ( address( mid, 0 ) > level ? 1 : 0 );
                for ( std::size_t d = 0; d < Dim && cmp == 0; ++d )
                    cmp = address( mid, d + 1 ) < coord[d]
                              ? -1
                              : ( address( mid, d + 1 ) > coord[d] ? 1 : 0 );
                if ( cmp < 0 )
                    first = mid + 1;
                else if ( cmp > 0 )
                    last = mid;
                else
                    return mid;
            }
        }
        return -1;
    }
};

template <class Space, class Mesh>
LeafGeometry<Space> makeLeafGeometry( const Mesh& mesh )
{
    LeafGeometry<Space> g;
    g.axisymmetric = mesh.axisymmetric();
    const auto& grid = *mesh.globalGrid();
    std::vector<int> sorted( grid.numGlobalLeaves() );
    for ( int i = 0; i < static_cast<int>( sorted.size() ); ++i )
        sorted[i] = i;
    std::sort( sorted.begin(), sorted.end(),
               [&]( int a, int b )
               {
                   const auto& x = grid.globalLeaf( a );
                   const auto& y = grid.globalLeaf( b );
                   if ( x.level != y.level )
                       return x.level < y.level;
                   return x.coord < y.coord;
               } );
    g.address =
        decltype( g.address )( "laser_leaf_address", sorted.size(), Dim + 4 );
    g.low = decltype( g.low )( "laser_leaf_low", sorted.size(), Dim );
    g.dx = decltype( g.dx )( "laser_leaf_dx", sorted.size(), Dim );
    auto address = Kokkos::create_mirror_view( g.address );
    auto low = Kokkos::create_mirror_view( g.low );
    auto dx = Kokkos::create_mirror_view( g.dx );
    for ( std::size_t i = 0; i < sorted.size(); ++i )
    {
        const int gid = sorted[i];
        const auto& leaf = grid.globalLeaf( gid );
        address( i, 0 ) = leaf.level;
        address( i, Dim + 1 ) = grid.ownerRank( gid );
        address( i, Dim + 2 ) = grid.ownerRank( gid ) == grid.commRank()
                                    ? grid.globalToLocal( gid )
                                    : -1;
        address( i, Dim + 3 ) = gid;
        const auto corner = grid.blockLowCorner( leaf );
        for ( std::size_t d = 0; d < Dim; ++d )
        {
            address( i, d + 1 ) = leaf.coord[d];
            low( i, d ) = corner[d];
            dx( i, d ) = mesh.cellSize( leaf.level, d );
        }
    }
    Kokkos::deep_copy( g.address, address );
    Kokkos::deep_copy( g.low, low );
    Kokkos::deep_copy( g.dx, dx );
    g.max_level = mesh.maxLevel();
    for ( std::size_t d = 0; d < Dim; ++d )
    {
        g.domain_low[d] = mesh.globalMesh()->lowCorner( d );
        g.domain_high[d] = mesh.globalMesh()->highCorner( d );
        g.block_cells[d] = mesh.blockCells()[d];
        g.root_blocks[d] = mesh.blockShape().root_blocks[d];
        g.root_width[d] = mesh.cellSize( d ) * g.block_cells[d];
        g.refine_ratio[d] = mesh.blockShape().refine_ratio[d];
    }
    return g;
}

//! Device field data stay on device; migration is host-staged for portable
//! MPI without requiring CUDA-aware MPI or a site-specific UCX workaround.
template <class Space>
void migrateRays( MPI_Comm comm, Rays<Space>& rays,
                  const Kokkos::View<int*, Space>& destinations,
                  bool device_aware = false )
{
    if ( device_aware )
    {
        Cabana::Distributor<Space> plan( comm, destinations );
        Cabana::migrate( plan, rays );
        return;
    }
    Rays<Kokkos::HostSpace> host( "laser_mpi_rays", rays.size() );
    Cabana::deep_copy( host, rays );
    auto ranks = Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(),
                                                      destinations );
    Cabana::Distributor<Kokkos::HostSpace> plan( comm, ranks );
    Cabana::migrate( plan, host );
    rays.resize( host.size() );
    Cabana::deep_copy( rays, host );
}
} // namespace laser
} // namespace heliosk

#endif // end HELIOSK_LASER_RAY_HPP

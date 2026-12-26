//---------------------------------------------------------------------------//
/*!
  \file fragments.hpp
  \brief Three-dimensional face-connected liquid components on AMR leaves.
*/
#ifndef HELIOSK_VOF_FRAGMENTS_HPP
#define HELIOSK_VOF_FRAGMENTS_HPP

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <limits>
#include <ostream>
#include <stdexcept>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

#include <mpi.h>

#include "physics/physical_constants.hpp"
#include "vof/mixture_fields.hpp"

namespace heliosk
{
namespace vof
{

//---------------------------------------------------------------------------//
//! Owned liquid cell contributing to a connected fragment.
struct FragmentCell
{
    int block, cell;
    Scalar fraction, momentum[3];
};

//---------------------------------------------------------------------------//
/*!
  \brief Write volume-ordered connected liquid fragments at one output time.

  Collective on the mesh communicator. The stream is used on rank zero only.
  A fragment contains cells with C >= 1/2 sharing positive-area grid faces.
  Integral properties use liquid volume C dV within those cells. The fragment
  number is a rank by volume within this snapshot, without temporal tracking.

  Each rank labels its blocks locally. Only one set of moments per component
  per block and occupied boundary-cell labels are gathered on the root rank.
*/
inline void writeFragments( std::ostream& output, const MixtureState& state,
                            const Mesh& mesh, const PhaseProperties& properties,
                            Scalar time, int step, bool first_frame = false )
{
    using Index = std::array<int, 3>;
    struct Portion
    {
        std::uint64_t cells = 0;
        Scalar volume = 0;
        std::array<Scalar, 3> position{}, velocity{};
    };
    struct BoundaryCell
    {
        int gid, cell, portion;
    };

    const auto grid = mesh.globalGrid();
    const auto n = mesh.blockCells();
    const int g = mesh.haloWidth();
    const int count = n[0] * n[1] * n[2];
    const Index stride{ n[1] * n[2], n[2], 1 };
    const auto coordinates = [&]( int cell )
    { return Index{ cell / stride[0], cell / n[2] % n[1], cell % n[2] }; };
    // Compact occupied cells in block and lexicographic cell order. This
    // preserves flood-fill order without copying dry cells or any halos.
    const auto q = state.view();
    std::size_t occupied = 0;
    Kokkos::parallel_reduce(
        "vof_count_fragment_cells", cellRange( mesh ),
        KOKKOS_LAMBDA( int b, int i, int j, int k, std::size_t& total ) {
            total += q( b, i, j, k, 0 ) >= 0.5;
        },
        occupied );
    Kokkos::View<FragmentCell*> liquid(
        Kokkos::view_alloc( Kokkos::WithoutInitializing, "vof_fragment_cells" ),
        occupied );
    if ( occupied )
    {
        const std::size_t cells =
            static_cast<std::size_t>( mesh.numLocalBlocks() ) * count;
        Kokkos::parallel_scan(
            "vof_fragment_cells", cells,
            KOKKOS_LAMBDA( std::size_t index, std::size_t& offset,
                           bool final_pass ) {
                const int b = index / count, cell = index % count;
                const int i = g + cell / stride[0], j = g + cell / n[2] % n[1],
                          k = g + cell % n[2];
                const Scalar c = q( b, i, j, k, 0 );
                if ( !( c >= 0.5 ) )
                    return;
                if ( final_pass )
                {
                    auto& entry = liquid( offset );
                    entry.block = b;
                    entry.cell = cell;
                    entry.fraction = c;
                    for ( int d = 0; d < 3; ++d )
                        entry.momentum[d] = q( b, i, j, k, d + 1 );
                }
                ++offset;
            } );
    }
    const auto wet =
        Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(), liquid );
    std::vector<Portion> portions;
    std::vector<BoundaryCell> faces;
    std::vector<const FragmentCell*> unvisited( count );
    std::vector<const FragmentCell*> connected;
    for ( std::size_t begin = 0, end = 0; begin < occupied; begin = end )
    {
        const int b = wet( begin ).block;
        while ( end < occupied && wet( end ).block == b )
        {
            const auto& entry = wet( end++ );
            unvisited[entry.cell] = &entry;
        }
        const auto& block = grid->localLeaf( b );
        const auto low = grid->blockLowCorner( block );
        std::array<Scalar, 3> dx;
        for ( int d = 0; d < 3; ++d )
            dx[d] = grid->cellSize( block.level, d );
        for ( auto s = begin; s < end; ++s )
        {
            const int seed = wet( s ).cell;
            if ( !unvisited[seed] )
                continue;
            const int label = static_cast<int>( portions.size() );
            Portion part;
            connected.clear();
            connected.push_back( std::exchange( unvisited[seed], nullptr ) );
            for ( std::size_t i = 0; i < connected.size(); ++i )
            {
                const auto& entry = *connected[i];
                const int cell = entry.cell;
                const auto p = coordinates( cell );
                const Scalar c = entry.fraction;
                const Scalar volume = c * dx[0] * dx[1] * dx[2];
                const Scalar rho = properties.density( c );
                ++part.cells;
                part.volume += volume;
                bool boundary = false;
                for ( int d = 0; d < 3; ++d )
                {
                    part.position[d] +=
                        volume * ( low[d] + ( p[d] + 0.5 ) * dx[d] );
                    part.velocity[d] += volume * entry.momentum[d] / rho;
                    for ( int side : { -1, 1 } )
                    {
                        if ( p[d] + side < 0 || p[d] + side >= n[d] )
                        {
                            boundary = true;
                            continue;
                        }
                        const int other = cell + side * stride[d];
                        if ( unvisited[other] )
                            connected.push_back(
                                std::exchange( unvisited[other], nullptr ) );
                    }
                }
                if ( boundary )
                    faces.push_back(
                        { grid->localBeginGid() + b, cell, label } );
            }
            portions.push_back( part );
        }
    }

    // Offsets follow rank and block order, independent of rank partitions.
    const int rank = grid->commRank();
    const int size = grid->commSize();
    auto collect = [&]<class Record>( std::vector<Record>& records )
    {
        static_assert( std::is_trivially_copyable_v<Record> );
        if ( size == 1 )
            return 0;
        const auto local = static_cast<unsigned long long>( records.size() );
        std::vector<unsigned long long> sizes( size );
        MPI_Allgather( &local, 1, MPI_UNSIGNED_LONG_LONG, sizes.data(), 1,
                       MPI_UNSIGNED_LONG_LONG, grid->comm() );
        std::vector<int> counts( size ), offsets( size );
        int total = 0;
        for ( int r = 0; r < size; ++r )
        {
            if ( sizes[r] > static_cast<unsigned long long>(
                                std::numeric_limits<int>::max() - total ) )
                throw std::overflow_error( "Too many AMR fragment records" );
            offsets[r] = total;
            counts[r] = static_cast<int>( sizes[r] );
            total += counts[r];
        }
        std::vector<Record> all( rank == 0 ? total : 0 );
        MPI_Datatype type;
        MPI_Type_contiguous( sizeof( Record ), MPI_BYTE, &type );
        MPI_Type_commit( &type );
        MPI_Gatherv( records.data(), counts[rank], type, all.data(),
                     counts.data(), offsets.data(), type, 0, grid->comm() );
        MPI_Type_free( &type );
        records.swap( all );
        return offsets[rank];
    };
    const int first = collect( portions );
    for ( auto& face : faces )
        face.portion += first;
    collect( faces );
    if ( rank != 0 )
        return;

    // Connect two block-local portions through a common occupied subface.
    // The parent offset in domain lengths unwraps periodic fragments before
    // averaging. A component winding around the domain has no unique lift.
    struct Image
    {
        int parent = -1; // Negative tree size at a root.
        Index offset{};
        std::array<bool, 3> winding{};
    };
    std::vector<Image> images( portions.size() );
    auto locate = [&]( int p )
    {
        Index shift{};
        while ( images[p].parent >= 0 )
        {
            for ( int d = 0; d < 3; ++d )
                shift[d] += images[p].offset[d];
            p = images[p].parent;
        }
        return std::pair{ p, shift };
    };
    auto join = [&]( int a, int b, int axis, int wrap )
    {
        auto [left, x] = locate( a );
        auto [right, y] = locate( b );
        x[axis] += wrap;
        if ( left == right )
        {
            for ( int d = 0; d < 3; ++d )
                if ( x[d] != y[d] )
                    images[left].winding[d] = true;
            return;
        }
        if ( images[left].parent > images[right].parent )
        {
            std::swap( left, right );
            std::swap( x, y );
        }
        images[left].parent += images[right].parent;
        images[right].parent = left;
        for ( int d = 0; d < 3; ++d )
        {
            images[right].offset[d] = x[d] - y[d];
            images[left].winding[d] =
                images[left].winding[d] || images[right].winding[d];
        }
    };
    const auto key = [count]( int gid, int cell )
    { return static_cast<std::uint64_t>( gid ) * count + cell; };
    std::unordered_map<std::uint64_t, int> label;
    label.reserve( faces.size() );
    for ( const auto& f : faces )
        label.emplace( key( f.gid, f.cell ), f.portion );
    using Kind = Cabana::Grid::AdaptiveNeighborKind;
    const auto ratio = mesh.blockShape().refine_ratio;
    for ( const auto& f : faces )
    {
        const auto p = coordinates( f.cell );
        const auto& block = grid->globalLeaf( f.gid );
        for ( int d = 0; d < 3; ++d )
            for ( int side : { -1, 1 } )
            {
                if ( p[d] + side >= 0 && p[d] + side < n[d] )
                    continue;
                Index delta{};
                delta[d] = side;
                const auto next = grid->queryNeighbor( block, delta );
                // Process each level jump from the fine side and each
                // same-level face from the cell with positive outward sign.
                if ( next.kind == Kind::PhysicalBoundary ||
                     next.kind == Kind::Finer ||
                     ( next.kind == Kind::SameLevel && side < 0 ) )
                    continue;
                auto q = p;
                q[d] = side > 0 ? 0 : n[d] - 1;
                int target = 0;
                for ( int a = 0; a < 3; ++a )
                {
                    if ( next.kind == Kind::Coarser )
                        q[a] = ( q[a] + n[a] * next.coarse_child_pos[a] ) /
                               ratio[a];
                    target += q[a] * stride[a];
                }
                const auto hit = label.find( key( next.gid, target ) );
                if ( hit == label.end() )
                    continue;
                const int raw = static_cast<int>( block.coord[d] ) + side;
                const int wrap =
                    raw < 0 || raw >= grid->numBlocks( block.level, d ) ? side
                                                                        : 0;
                join( f.portion, hit->second, d, wrap );
            }
    }

    const auto low = mesh.globalMesh()->lowCorner();
    const auto high = mesh.globalMesh()->highCorner();
    std::vector<Portion> drops( portions.size() );
    for ( std::size_t i = 0; i < portions.size(); ++i )
    {
        const auto [root, shift] = locate( static_cast<int>( i ) );
        auto& drop = drops[root];
        const auto& part = portions[i];
        drop.cells += part.cells;
        drop.volume += part.volume;
        for ( int d = 0; d < 3; ++d )
        {
            // With nonzero winding, take the centroid in the native box.
            const Scalar offset =
                images[root].winding[d] ? 0 : shift[d] * ( high[d] - low[d] );
            drop.position[d] += part.position[d] + offset * part.volume;
            drop.velocity[d] += part.velocity[d];
        }
    }
    std::erase_if( drops, []( const Portion& p ) { return p.cells == 0; } );
    std::stable_sort( drops.begin(), drops.end(),
                      []( const Portion& a, const Portion& b )
                      { return a.volume > b.volume; } );
    if ( step == 0 || first_frame )
        output << "step,time,fragment,cells,volume,equivalent_radius,x,y,z,vx,"
                  "vy,vz\n";
    const auto precision = output.precision();
    output << std::setprecision( std::numeric_limits<Scalar>::max_digits10 );
    int id = 0;
    for ( const auto& drop : drops )
    {
        output << step << ',' << time << ',' << ++id << ',' << drop.cells << ','
               << drop.volume << ','
               << std::cbrt( 3 * drop.volume / ( 4 * physics::pi ) );
        for ( int d = 0; d < 3; ++d )
        {
            Scalar x = drop.position[d] / drop.volume;
            if ( grid->isPeriodic( d ) )
            {
                const Scalar length = high[d] - low[d];
                x -= std::floor( ( x - low[d] ) / length ) * length;
            }
            output << ',' << x;
        }
        for ( Scalar u : drop.velocity )
            output << ',' << u / drop.volume;
        output << '\n';
    }
    output.precision( precision );
}

} // namespace vof
} // namespace heliosk
#endif // end HELIOSK_VOF_FRAGMENTS_HPP

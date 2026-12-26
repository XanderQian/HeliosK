//---------------------------------------------------------------------------//
/*!
  \file vof_checkpoint.hpp
  \brief Restart a projected two-phase state on a repartitioned octree.
*/
#ifndef HELIOSK_IO_VOF_CHECKPOINT_HPP
#define HELIOSK_IO_VOF_CHECKPOINT_HPP

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include <mpi.h>

#include "vof/droplet_input.hpp"

namespace heliosk
{
namespace vof
{
namespace checkpoint
{
//---------------------------------------------------------------------------//
//! Physical time at the end of a complete step, before the next regrid.
struct Instant
{
    int step = 0, iterations = 0;
    Scalar time = 0, dt = 0, initial_volume = 0;
};

//! Native binary format. No pointers, rank IDs, ghost values or padding.
struct Header
{
    std::uint64_t signature = 0x484b564f46000001ULL;
    Instant instant;
    std::array<Scalar, 3> low, high;
    std::array<Scalar, 5> phases;
    std::array<int, 3> cells, blocks;
    int periodic, count;
};

using Leaf = Mesh::BlockId;
static_assert( sizeof( Header ) == 160 && sizeof( Leaf ) == 16 &&
               std::is_trivially_copyable_v<Header> &&
               std::is_trivially_copyable_v<Leaf> && sizeof( Scalar ) == 8 );

//---------------------------------------------------------------------------//
//! FNV-1a detects partial records and accidental corruption.
inline std::uint64_t checksum( const void* data, std::size_t bytes,
                               std::uint64_t digest = 14695981039346656037ULL )
{
    const auto* p = static_cast<const unsigned char*>( data );
    for ( std::size_t i = 0; i < bytes; ++i )
        digest = ( digest ^ p[i] ) * 1099511628211ULL;
    return digest;
}

inline Header describe( const DropletInput& cfg, const Instant& instant,
                        int count )
{
    const auto& l = cfg.properties;
    Header header{};
    header.instant = instant;
    header.low = cfg.low;
    header.high = cfg.high;
    header.phases = { l.rho_liquid, l.rho_gas, l.mu_liquid, l.mu_gas, l.sigma };
    header.cells = cfg.cells;
    header.blocks = cfg.blocks;
    header.periodic =
        cfg.periodic[0] + 2 * cfg.periodic[1] + 4 * cfg.periodic[2];
    header.count = count;
    return header;
}

//! Include both copies of shared MAC faces and one checksum per leaf.
inline std::size_t recordSize( const Mesh& mesh )
{
    const auto n = mesh.blockCells();
    const std::size_t x = n[0], y = n[1], z = n[2];
    return 8 * x * y * z + x * y + x * z + y * z + 1;
}

inline std::size_t prefixSize( int count )
{
    return sizeof( Header ) + sizeof( Leaf ) * count + sizeof( std::uint64_t );
}

//! Make all ranks follow the same failure path before the next collective.
inline void requireAll( MPI_Comm comm, int ok, const std::string& message )
{
    MPI_Allreduce( MPI_IN_PLACE, &ok, 1, MPI_INT, MPI_MIN, comm );
    if ( !ok )
        throw std::runtime_error( message );
}

//---------------------------------------------------------------------------//
/*!
  \brief Verify the file and restore the tree before allocating flow fields.
  The configured maximum level may grow. All stored leaves must fit the
  requested mesh. The new communicator determines the partition.
*/
inline Instant restoreMesh( Mesh& mesh, const DropletInput& cfg )
{
    const auto grid = mesh.globalGrid();
    const int rank = grid->commRank();
    const auto comm = grid->comm();
    Header h{};
    std::vector<Leaf> leaves;
    int ok = 1;
    if ( rank == 0 )
    {
        std::ifstream in( cfg.restart, std::ios::binary | std::ios::ate );
        const auto length = in.tellg();
        in.seekg( 0 );
        in.read( reinterpret_cast<char*>( &h ), sizeof( h ) );
        ok = in.good() && !cfg.restart.ends_with( ".part" ) &&
             h.signature == Header{}.signature && h.count > 0 &&
             h.count <=
                 std::numeric_limits<int>::max() / int( sizeof( Leaf ) ) &&
             length > 0 &&
             static_cast<std::size_t>( length ) ==
                 prefixSize( h.count ) +
                     h.count * recordSize( mesh ) * sizeof( Scalar );
        if ( ok )
        {
            leaves.resize( h.count );
            const auto bytes = sizeof( Leaf ) * leaves.size();
            in.read( reinterpret_cast<char*>( leaves.data() ), bytes );
            std::uint64_t digest = 0;
            in.read( reinterpret_cast<char*>( &digest ), sizeof( digest ) );
            ok = in.good() && digest == checksum( leaves.data(), bytes,
                                                  checksum( &h, sizeof( h ) ) );
        }
    }
    requireAll( comm, ok,
                "Invalid or incomplete VOF checkpoint " + cfg.restart );
    MPI_Bcast( &h, sizeof( h ), MPI_BYTE, 0, comm );
    const auto expected = describe( cfg, {}, 0 );
    const auto& t = h.instant;
    if ( h.low != expected.low || h.high != expected.high ||
         h.phases != expected.phases || h.cells != expected.cells ||
         h.blocks != expected.blocks || h.periodic != expected.periodic ||
         !( t.time > 0 && t.time <= cfg.end && t.dt > 0 && t.dt <= t.time &&
            t.initial_volume > 0 && std::isfinite( t.initial_volume ) ) ||
         t.step < 1 || t.step > cfg.max_steps || t.iterations < 0 )
        throw std::invalid_argument(
            "Incompatible VOF checkpoint mesh, phases or clock" );
    leaves.resize( h.count );
    MPI_Bcast( leaves.data(), sizeof( Leaf ) * leaves.size(), MPI_BYTE, 0,
               comm );
    mesh.restoreLeaves( std::move( leaves ) );
    return t;
}

//---------------------------------------------------------------------------//
/*!
  \brief Stream disjoint Morton ranges with bounded temporary memory.
  Cell momentum cannot reconstruct the projected MAC speeds. Store all
  owned faces, including the upper plane of each block. Halo exchanges,
  curvature and the pressure operator are reconstructed on the new grid.
*/
template <bool Reading>
void transferFields( const std::string& path, const Mesh& mesh,
                     const MixtureState& state, const Cells<1>& pressure,
                     const Faces<1>& velocity )
{
    const auto grid = mesh.globalGrid();
    const auto comm = grid->comm();
    const auto n = mesh.blockCells();
    const int g = mesh.haloWidth();
    const auto q = state.view(), p = pressure.view();
    const auto w = faceViews( velocity );
    const auto stride = recordSize( mesh );
    const auto bytes = stride * sizeof( Scalar );
    if ( bytes > std::numeric_limits<int>::max() )
        throw std::overflow_error( "VOF block exceeds MPI count range" );
    const int batch = std::max<std::size_t>( 1, ( 4u << 20 ) / bytes );
    const auto offset = prefixSize( mesh.numGlobalBlocks() );
    Kokkos::View<Scalar*, MixtureState::FieldMemory> leaves(
        Kokkos::ViewAllocateWithoutInitializing( "vof_checkpoint" ),
        stride * std::min( mesh.numLocalBlocks(), batch ) );
    const auto records = Kokkos::create_mirror_view( leaves );
    // Keep the original i,j,k record order and both copies of shared faces.
    // Each cell or face owns one disjoint range in the block record.
    const auto transfer = [&]( int first, int count )
    {
        const auto span = std::make_pair( std::size_t( 0 ), count * stride );
        const auto host = Kokkos::subview( records, span );
        const auto values = Kokkos::subview( leaves, span );
        if constexpr ( Reading )
            Kokkos::deep_copy( values, host );
        Kokkos::parallel_for(
            "vof_checkpoint_fields",
            Kokkos::MDRangePolicy<Kokkos::Rank<4>, Kokkos::IndexType<int>>(
                { 0, 0, 0, 0 }, { count, n[0] + 1, n[1] + 1, n[2] + 1 } ),
            KOKKOS_LAMBDA( int l, int i, int j, int k ) {
                const int b = first + l;
                Scalar* row = values.data() + l * stride;
                const auto visit = [&]( int pos, Scalar& value )
                {
                    if constexpr ( Reading )
                        value = row[pos];
                    else
                        row[pos] = value;
                };
                if ( i < n[0] && j < n[1] && k < n[2] )
                {
                    const int index = 5 * ( ( i * n[1] + j ) * n[2] + k );
                    for ( int m = 0; m < 4; ++m )
                        visit( index + m, q( b, i + g, j + g, k + g, m ) );
                    visit( index + 4, p( b, i + g, j + g, k + g, 0 ) );
                }
                int start = 5 * n[0] * n[1] * n[2];
                for ( int d = 0; d < 3; ++d )
                {
                    const int nx = n[0] + ( d == 0 ), ny = n[1] + ( d == 1 ),
                              nz = n[2] + ( d == 2 );
                    if ( i < nx && j < ny && k < nz )
                        visit( start + ( i * ny + j ) * nz + k,
                               w[d]( b, i + g, j + g, k + g, 0 ) );
                    start += nx * ny * nz;
                }
            } );
        if constexpr ( !Reading )
            Kokkos::deep_copy( host, values );
    };
    MPI_File file;
    const int mode = Reading ? MPI_MODE_RDONLY : MPI_MODE_WRONLY;
    int ok = MPI_File_open( comm, path.c_str(), mode, MPI_INFO_NULL, &file ) ==
             MPI_SUCCESS;
    requireAll( comm, ok, "Cannot open VOF fields " + path );
    Kokkos::fence();
    for ( int first = 0; first < mesh.numLocalBlocks() && ok; first += batch )
    {
        const int count = std::min( batch, mesh.numLocalBlocks() - first );
        const int gid = grid->localBeginGid() + first;
        const MPI_Offset position = offset + gid * bytes;
        const int size = count * bytes;
        MPI_Status status;
        if constexpr ( Reading )
            ok = MPI_File_read_at( file, position, records.data(), size,
                                   MPI_BYTE, &status ) == MPI_SUCCESS;
        else
            transfer( first, count );
        for ( int l = 0; l < count && ok; ++l )
        {
            Scalar* row = records.data() + l * stride;
            auto digest = [&]()
            {
                return checksum( row, bytes - sizeof( Scalar ),
                                 14695981039346656037ULL ^ ( gid + l ) );
            };
            if constexpr ( Reading )
                if ( std::bit_cast<std::uint64_t>( row[stride - 1] ) !=
                     digest() )
                {
                    ok = 0;
                    break;
                }
            if constexpr ( !Reading )
                row[stride - 1] = std::bit_cast<Scalar>( digest() );
        }
        if constexpr ( !Reading )
            ok = MPI_File_write_at( file, position, records.data(), size,
                                    MPI_BYTE, &status ) == MPI_SUCCESS;
        int transferred = 0;
        ok = ok &&
             MPI_Get_count( &status, MPI_BYTE, &transferred ) == MPI_SUCCESS &&
             transferred == size;
        if constexpr ( Reading )
            if ( ok )
                transfer( first, count );
    }
    if constexpr ( !Reading )
        ok = MPI_File_sync( file ) == MPI_SUCCESS && ok;
    ok = MPI_File_close( &file ) == MPI_SUCCESS && ok;
    requireAll( comm, ok, "VOF field transfer or checksum failed in " + path );
}

//---------------------------------------------------------------------------//
//! Publish only after every rank has synced and closed its portion.
inline std::string write( const Mesh& mesh, const MixtureState& state,
                          const Cells<1>& pressure, const Faces<1>& velocity,
                          const DropletInput& cfg, const Instant& instant )
{
    const auto grid = mesh.globalGrid();
    const auto comm = grid->comm();
    std::ostringstream name;
    name << cfg.output.output_dir << "/chk" << std::setw( 8 )
         << std::setfill( '0' ) << instant.step << ".hkv";
    const auto path = name.str();
    const auto pending = path + ".part";
    const int count = mesh.numGlobalBlocks();
    int ok = 1;
    if ( grid->commRank() == 0 )
    {
        const auto h = describe( cfg, instant, count );
        std::vector<Leaf> leaves( count );
        for ( int i = 0; i < count; ++i )
            leaves[i] = grid->globalLeaf( i );
        const auto bytes = sizeof( Leaf ) * leaves.size();
        const auto digest =
            checksum( leaves.data(), bytes, checksum( &h, sizeof( h ) ) );
        std::ofstream out( pending, std::ios::binary | std::ios::trunc );
        out.write( reinterpret_cast<const char*>( &h ), sizeof( h ) );
        out.write( reinterpret_cast<const char*>( leaves.data() ), bytes );
        out.write( reinterpret_cast<const char*>( &digest ), sizeof( digest ) );
        out.close();
        ok = out.good();
    }
    requireAll( comm, ok, "Cannot write VOF checkpoint " + pending );
    transferFields<false>( pending, mesh, state, pressure, velocity );
    if ( grid->commRank() == 0 )
    {
        std::error_code ec;
        std::filesystem::rename( pending, path, ec );
        ok = !ec;
    }
    requireAll( comm, ok, "Cannot publish VOF checkpoint " + path );
    return path;
}

} // namespace checkpoint
} // namespace vof
} // namespace heliosk
#endif // end HELIOSK_IO_VOF_CHECKPOINT_HPP

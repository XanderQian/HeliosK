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
    return io::checkpoint::prefixSize<Header, Mesh>( count );
}

//---------------------------------------------------------------------------//
/*!
  \brief Verify the file and restore the tree before allocating flow fields.
  The configured maximum level may grow. All stored leaves must fit the
  requested mesh. The new communicator determines the partition.
*/
inline Instant restoreMesh( Mesh& mesh, const DropletInput& cfg )
{
    return io::checkpoint::restoreForest<Header>(
               cfg.restart, mesh, recordSize( mesh ),
               [&]( const Header& h )
               {
                   const auto expected = describe( cfg, {}, 0 );
                   const auto& t = h.instant;
                   return h.low == expected.low && h.high == expected.high &&
                          h.phases == expected.phases &&
                          h.cells == expected.cells &&
                          h.blocks == expected.blocks &&
                          h.periodic == expected.periodic && t.time > 0 &&
                          t.time <= cfg.end && t.dt > 0 && t.dt <= t.time &&
                          t.initial_volume > 0 &&
                          std::isfinite( t.initial_volume ) && t.step >= 1 &&
                          t.step <= cfg.max_steps && t.iterations >= 0;
               } )
        .instant;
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
    const auto n = mesh.blockCells();
    const int g = mesh.haloWidth();
    const auto q = state.view(), p = pressure.view();
    const auto w = faceViews( velocity );
    const auto stride = recordSize( mesh );
    io::checkpoint::transferRecords<Reading>(
        path, mesh, prefixSize( mesh.numGlobalBlocks() ), stride,
        [&]( int first, int count,
             const Kokkos::View<Scalar*, MixtureState::FieldMemory>& values )
        {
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
                        const int nx = n[0] + ( d == 0 ),
                                  ny = n[1] + ( d == 1 ),
                                  nz = n[2] + ( d == 2 );
                        if ( i < nx && j < ny && k < nz )
                            visit( start + ( i * ny + j ) * nz + k,
                                   w[d]( b, i + g, j + g, k + g, 0 ) );
                        start += nx * ny * nz;
                    }
                } );
        } );
}

//---------------------------------------------------------------------------//
//! Publish only after every rank has synced and closed its portion.
inline std::string write( const Mesh& mesh, const MixtureState& state,
                          const Cells<1>& pressure, const Faces<1>& velocity,
                          const DropletInput& cfg, const Instant& instant )
{
    const auto& directory = cfg.checkpoint_directory.empty()
                                ? cfg.output.output_dir
                                : cfg.checkpoint_directory;
    return io::checkpoint::publish(
        mesh, describe( cfg, instant, mesh.numGlobalBlocks() ), directory,
        instant.step, ".hkv",
        [&]( const std::string& pending )
        {
            transferFields<false>( pending, mesh, state, pressure, velocity );
        } );
}

} // namespace checkpoint
} // namespace vof
} // namespace heliosk
#endif // end HELIOSK_IO_VOF_CHECKPOINT_HPP

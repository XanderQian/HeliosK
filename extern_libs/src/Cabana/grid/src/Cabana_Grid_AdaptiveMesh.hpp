/****************************************************************************
 * Copyright (c) 2018-2025 by the Cabana authors                            *
 * All rights reserved.                                                     *
 *                                                                          *
 * This file is part of the Cabana library. Cabana is distributed under a   *
 * BSD 3-clause license. For the licensing terms see the LICENSE file in    *
 * the top-level directory.                                                 *
 *                                                                          *
 * SPDX-License-Identifier: BSD-3-Clause                                    *
 ****************************************************************************/

/*!
  \file Cabana_Grid_AdaptiveMesh.hpp
  \brief Block-based octree/quadtree GlobalMesh, GlobalGrid, and LocalGrid.
*/
#ifndef CABANA_GRID_ADAPTIVEMESH_HPP
#define CABANA_GRID_ADAPTIVEMESH_HPP

#include <Cabana_Grid_GlobalGrid.hpp>
#include <Cabana_Grid_GlobalMesh.hpp>
#include <Cabana_Grid_IndexSpace.hpp>
#include <Cabana_Grid_LocalGrid.hpp>
#include <Cabana_Grid_Types.hpp>

#include <Kokkos_Core.hpp>
#include <mpi.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace Cabana
{
namespace Grid
{

//---------------------------------------------------------------------------//
//! Spatial ordering of leaf blocks before contiguous MPI partitioning.
enum class AdaptiveBlockOrder
{
    Morton,
    Hilbert
};

//! Logical coordinate of one block inside an octree/quadtree hierarchy.
template <std::size_t NumSpaceDim>
struct AdaptiveBlockId
{
    int level = 0;
    std::array<std::uint32_t, NumSpaceDim> coord{};

    bool operator==( const AdaptiveBlockId& other ) const = default;
};

template <std::size_t NumSpaceDim>
struct AdaptiveBlockIdHash
{
    std::size_t
    operator()( const AdaptiveBlockId<NumSpaceDim>& id ) const noexcept
    {
        std::uint64_t h =
            static_cast<std::uint64_t>( id.level ) * 0x9e3779b97f4a7c15ULL;
        for ( std::size_t d = 0; d < NumSpaceDim; ++d )
        {
            std::uint64_t v = id.coord[d];
            v ^= h + 0x9e3779b97f4a7c15ULL + ( h << 6 ) + ( h >> 2 );
            h = v;
        }
        return static_cast<std::size_t>( h );
    }
};

namespace Impl
{

constexpr std::uint64_t mortonPart1By1( std::uint32_t x ) noexcept
{
    std::uint64_t v = x;
    v = ( v | ( v << 16 ) ) & 0x0000FFFF0000FFFFULL;
    v = ( v | ( v << 8 ) ) & 0x00FF00FF00FF00FFULL;
    v = ( v | ( v << 4 ) ) & 0x0F0F0F0F0F0F0F0FULL;
    v = ( v | ( v << 2 ) ) & 0x3333333333333333ULL;
    v = ( v | ( v << 1 ) ) & 0x5555555555555555ULL;
    return v;
}

constexpr std::uint64_t mortonPart1By2( std::uint32_t x ) noexcept
{
    std::uint64_t v = x & 0x1FFFFFU;
    v = ( v | ( v << 32 ) ) & 0x1F00000000FFFFULL;
    v = ( v | ( v << 16 ) ) & 0x1F0000FF0000FFULL;
    v = ( v | ( v << 8 ) ) & 0x100F00F00F00F00FULL;
    v = ( v | ( v << 4 ) ) & 0x10C30C30C30C30C3ULL;
    v = ( v | ( v << 2 ) ) & 0x1249249249249249ULL;
    return v;
}

template <std::size_t NumSpaceDim>
constexpr std::uint64_t
mortonEncode( const std::array<std::uint32_t, NumSpaceDim>& c ) noexcept
{
    if constexpr ( 2 == NumSpaceDim )
    {
        return mortonPart1By1( c[0] ) | ( mortonPart1By1( c[1] ) << 1 );
    }
    else
    {
        return mortonPart1By2( c[0] ) | ( mortonPart1By2( c[1] ) << 1 ) |
               ( mortonPart1By2( c[2] ) << 2 );
    }
}

//! Axes to transposed Hilbert distance (Skilling, 2004). All leaves use
//! the same enclosing power-of-two cube and finest-level coordinates.
template <std::size_t D>
constexpr std::uint64_t hilbertEncode( std::array<std::uint32_t, D> x,
                                       unsigned bits ) noexcept
{
    const std::uint32_t top = std::uint32_t{ 1 } << ( bits - 1 );
    for ( auto q = top; q > 1; q >>= 1 )
        for ( std::size_t d = 0; d < D; ++d )
        {
            if ( x[d] & q )
                x[0] ^= q - 1;
            else
            {
                const auto swap = ( x[0] ^ x[d] ) & ( q - 1 );
                x[0] ^= swap;
                x[d] ^= swap;
            }
        }
    for ( std::size_t d = 1; d < D; ++d )
        x[d] ^= x[d - 1];
    std::uint32_t mask = 0;
    for ( auto q = top; q > 1; q >>= 1 )
        if ( x[D - 1] & q )
            mask ^= q - 1;
    std::array<std::uint32_t, D> digits{};
    for ( std::size_t d = 0; d < D; ++d )
        digits[D - 1 - d] = x[d] ^ mask;
    return mortonEncode<D>( digits );
}

template <std::size_t NumSpaceDim>
constexpr bool
adaptiveMortonLess( const AdaptiveBlockId<NumSpaceDim>& a,
                    const AdaptiveBlockId<NumSpaceDim>& b, const int max_level,
                    const std::array<int, NumSpaceDim>& refine_ratio ) noexcept
{
    std::array<std::uint32_t, NumSpaceDim> anchor_a{}, anchor_b{};
    const int sa = max_level - a.level;
    const int sb = max_level - b.level;
    for ( std::size_t d = 0; d < NumSpaceDim; ++d )
    {
        anchor_a[d] =
            ( refine_ratio[d] == 2 ) ? ( a.coord[d] << sa ) : a.coord[d];
        anchor_b[d] =
            ( refine_ratio[d] == 2 ) ? ( b.coord[d] << sb ) : b.coord[d];
    }
    const std::uint64_t ka = mortonEncode<NumSpaceDim>( anchor_a );
    const std::uint64_t kb = mortonEncode<NumSpaceDim>( anchor_b );
    if ( ka != kb )
        return ka < kb;
    return a.level < b.level;
}

} // namespace Impl

//---------------------------------------------------------------------------//
//! Per-block adaptation action flag.
enum class RefineFlag : signed char
{
    Derefine = -1,
    Keep = 0,
    Refine = 1
};

//! Neighbor topology classification across a 2:1-balanced block forest.
enum class AdaptiveNeighborKind : signed char
{
    PhysicalBoundary = 0,
    SameLevel = 1,
    Coarser = 2,
    Finer = 3
};

template <std::size_t NumSpaceDim>
struct AdaptiveNeighborInfo
{
    AdaptiveNeighborKind kind = AdaptiveNeighborKind::PhysicalBoundary;
    int gid = -1;
    std::array<std::uint32_t, NumSpaceDim> wrapped_same_coord{};
    std::array<int, NumSpaceDim> coarse_child_pos{};
};

//---------------------------------------------------------------------------//
//! Resolved root tiling and per-axis refinement ratio.
template <std::size_t NumSpaceDim>
struct AdaptiveBlockShape
{
    std::array<int, NumSpaceDim> root_blocks{};
    std::array<int, NumSpaceDim> block_cells{};
    std::array<int, NumSpaceDim> refine_ratio{};

    AdaptiveBlockOrder order = AdaptiveBlockOrder::Morton;
    //! Revolve a 2D (z,r) mesh about r = 0 when averaging or splitting cells.
    bool axisymmetric = false;

    int numChildren() const noexcept
    {
        int n = 1;
        for ( std::size_t d = 0; d < NumSpaceDim; ++d )
            n *= refine_ratio[d];
        return n;
    }
};

//---------------------------------------------------------------------------//
/*!
  \brief Resolve fixed small-tile block sizing and per-axis refinement ratios.

  Always tiles the domain into fixed small blocks (preferring 16, 8, 32, ...)
  even when max_level == 0, while gracefully handling narrow or 1-cell
  quasi-lower-dimensional axes.
*/
template <std::size_t NumSpaceDim>
AdaptiveBlockShape<NumSpaceDim> resolveAdaptiveBlockShape(
    const std::array<int, NumSpaceDim>& global_num_cell, const int halo_width,
    const int max_level = 0,
    const std::array<int, NumSpaceDim>& block_cells_hint = {},
    const std::array<bool, NumSpaceDim>& refine_dim =
        []
    {
        std::array<bool, NumSpaceDim> a{};
        a.fill( true );
        return a;
    }() )
{
    if ( halo_width < 0 )
    {
        throw std::runtime_error(
            "Cabana::Grid::resolveAdaptiveBlockShape: negative halo_width" );
    }
    if ( max_level < 0 || max_level > 16 )
    {
        throw std::runtime_error(
            "Cabana::Grid::resolveAdaptiveBlockShape: max_level must be in "
            "[0, 16]" );
    }

    AdaptiveBlockShape<NumSpaceDim> shape;
    const int hw = std::max( halo_width, 1 );
    const int min_refinable = 2 * hw;

    for ( std::size_t d = 0; d < NumSpaceDim; ++d )
    {
        const int nc = global_num_cell[d];
        if ( nc <= 0 )
        {
            throw std::runtime_error(
                "Cabana::Grid::resolveAdaptiveBlockShape: global_num_cell "
                "entries must be positive" );
        }

        int bc = block_cells_hint[d];
        bool want_refine = refine_dim[d] && ( max_level > 0 );

        if ( bc == 0 )
        {
            if ( want_refine )
            {
                if ( nc < min_refinable )
                {
                    bc = nc;
                    want_refine = false;
                }
                else
                {
                    constexpr int candidates[] = { 16, 8, 32, 12, 24, 64 };
                    for ( int cand : candidates )
                    {
                        if ( cand >= min_refinable && ( nc % cand == 0 ) )
                        {
                            bc = cand;
                            break;
                        }
                    }
                    if ( bc == 0 )
                    {
                        for ( int cand = min_refinable + ( min_refinable % 2 );
                              cand <= nc; cand += 2 )
                        {
                            if ( nc % cand == 0 )
                            {
                                bc = cand;
                                break;
                            }
                        }
                    }
                    if ( bc == 0 )
                    {
                        throw std::runtime_error(
                            "Cabana::Grid::resolveAdaptiveBlockShape: "
                            "ncells[" +
                            std::to_string( d ) +
                            "] = " + std::to_string( nc ) +
                            " has no even divisor >= 2 * halo_width (" +
                            std::to_string( min_refinable ) + ")" );
                    }
                }
            }
            else
            {
                // Fixed small-block tiling for non-AMR (max_level == 0) or
                // unrefined axes.
                if ( nc < hw )
                {
                    bc = nc;
                }
                else
                {
                    constexpr int candidates[] = { 16, 8, 32, 12, 24, 4, 64 };
                    for ( int cand : candidates )
                    {
                        if ( cand >= hw && cand <= nc && ( nc % cand == 0 ) )
                        {
                            bc = cand;
                            break;
                        }
                    }
                    if ( bc == 0 )
                    {
                        for ( int cand = hw; cand <= nc; ++cand )
                        {
                            if ( nc % cand == 0 )
                            {
                                bc = cand;
                                break;
                            }
                        }
                    }
                }
            }
        }
        else
        {
            if ( bc <= 0 || ( nc % bc != 0 ) )
            {
                throw std::runtime_error(
                    "Cabana::Grid::resolveAdaptiveBlockShape: ncells[" +
                    std::to_string( d ) + "] = " + std::to_string( nc ) +
                    " is not divisible by block_cells[" + std::to_string( d ) +
                    "] = " + std::to_string( bc ) );
            }
            if ( bc == 1 && nc == 1 )
                want_refine = false;
        }

        const int rb = nc / bc;
        if ( want_refine )
        {
            if ( ( bc % 2 != 0 ) || ( bc < min_refinable ) )
            {
                throw std::runtime_error(
                    "Cabana::Grid::resolveAdaptiveBlockShape: refinable axis " +
                    std::to_string( d ) + " requires even block_cells >= " +
                    std::to_string( min_refinable ) + ", got " +
                    std::to_string( bc ) );
            }
            shape.refine_ratio[d] = 2;
        }
        else
        {
            if ( rb > 1 && bc < halo_width )
            {
                throw std::runtime_error(
                    "Cabana::Grid::resolveAdaptiveBlockShape: multi-block "
                    "axis " +
                    std::to_string( d ) + " requires block_cells >= " +
                    std::to_string( halo_width ) );
            }
            shape.refine_ratio[d] = 1;
        }

        shape.block_cells[d] = bc;
        shape.root_blocks[d] = rb;
    }

    if ( max_level > 0 && shape.numChildren() == 1 )
    {
        throw std::runtime_error(
            "Cabana::Grid::resolveAdaptiveBlockShape: max_level > 0 requires "
            "at least one refinable spatial dimension" );
    }

    return shape;
}

//---------------------------------------------------------------------------//
/*!
  \brief GlobalMesh specialization for AdaptiveMesh.
*/
template <class Scalar, std::size_t NumSpaceDim>
class GlobalMesh<AdaptiveMesh<Scalar, NumSpaceDim>>
{
    static_assert( NumSpaceDim == 2 || NumSpaceDim == 3,
                   "GlobalMesh<AdaptiveMesh>: only 2D and 3D are supported" );

  public:
    using mesh_type = AdaptiveMesh<Scalar, NumSpaceDim>;
    using scalar_type = Scalar;
    static constexpr std::size_t num_space_dim = NumSpaceDim;

    GlobalMesh( const std::array<Scalar, NumSpaceDim>& global_low_corner,
                const std::array<Scalar, NumSpaceDim>& global_high_corner,
                const AdaptiveBlockShape<NumSpaceDim>& shape,
                const int max_level = 0 )
        : _low_corner( global_low_corner )
        , _high_corner( global_high_corner )
        , _shape( shape )
        , _max_level( max_level )
    {
        for ( std::size_t d = 0; d < NumSpaceDim; ++d )
        {
            if ( !( _high_corner[d] > _low_corner[d] ) )
            {
                throw std::logic_error(
                    "Cabana::Grid::GlobalMesh<AdaptiveMesh>: invalid bounds" );
            }
        }
    }

    scalar_type lowCorner( const std::size_t dim ) const
    {
        return _low_corner[dim];
    }
    scalar_type highCorner( const std::size_t dim ) const
    {
        return _high_corner[dim];
    }
    const std::array<Scalar, NumSpaceDim>& lowCorner() const
    {
        return _low_corner;
    }
    const std::array<Scalar, NumSpaceDim>& highCorner() const
    {
        return _high_corner;
    }

    scalar_type extent( const std::size_t dim ) const
    {
        return _high_corner[dim] - _low_corner[dim];
    }

    //! Root-level global cell count along dim.
    int globalNumCell( const std::size_t dim ) const
    {
        return _shape.root_blocks[dim] * _shape.block_cells[dim];
    }

    //! Number of logical blocks along dim at refinement level.
    int numBlocks( const int level, const std::size_t dim ) const
    {
        const int scale =
            ( _shape.refine_ratio[dim] == 2 ) ? ( 1 << level ) : 1;
        return _shape.root_blocks[dim] * scale;
    }

    //! Root-level cell size along dim (matches UniformMesh::cellSize(dim)).
    scalar_type cellSize( const std::size_t dim ) const
    {
        return cellSize( 0, dim );
    }

    //! Cell size along dim at the specified refinement level.
    scalar_type cellSize( const int level, const std::size_t dim ) const
    {
        const scalar_type n = static_cast<scalar_type>(
            numBlocks( level, dim ) * _shape.block_cells[dim] );
        return extent( dim ) / n;
    }

    const AdaptiveBlockShape<NumSpaceDim>& blockShape() const { return _shape; }
    const std::array<int, NumSpaceDim>& blockCells() const
    {
        return _shape.block_cells;
    }
    int maxLevel() const { return _max_level; }

  private:
    std::array<Scalar, NumSpaceDim> _low_corner{};
    std::array<Scalar, NumSpaceDim> _high_corner{};
    AdaptiveBlockShape<NumSpaceDim> _shape{};
    int _max_level = 0;
};

template <class Scalar, std::size_t NumSpaceDim>
std::shared_ptr<GlobalMesh<AdaptiveMesh<Scalar, NumSpaceDim>>>
createAdaptiveGlobalMesh( const std::array<Scalar, NumSpaceDim>& low_corner,
                          const std::array<Scalar, NumSpaceDim>& high_corner,
                          const AdaptiveBlockShape<NumSpaceDim>& shape,
                          const int max_level = 0 )
{
    return std::make_shared<GlobalMesh<AdaptiveMesh<Scalar, NumSpaceDim>>>(
        low_corner, high_corner, shape, max_level );
}

//---------------------------------------------------------------------------//
/*!
  \brief GlobalGrid specialization for AdaptiveMesh: 2:1-balanced block forest.
*/
template <class Scalar, std::size_t NumSpaceDim>
class GlobalGrid<AdaptiveMesh<Scalar, NumSpaceDim>>
{
  public:
    using mesh_type = AdaptiveMesh<Scalar, NumSpaceDim>;
    using scalar_type = Scalar;
    static constexpr std::size_t num_space_dim = NumSpaceDim;
    using block_id_type = AdaptiveBlockId<NumSpaceDim>;

    GlobalGrid( MPI_Comm comm,
                const std::shared_ptr<GlobalMesh<mesh_type>>& global_mesh,
                const std::array<bool, NumSpaceDim>& periodic )
        : _comm( comm )
        , _global_mesh( global_mesh )
        , _periodic( periodic )
    {
        MPI_Comm_rank( _comm, &_comm_rank );
        MPI_Comm_size( _comm, &_comm_size );
        buildRootLeaves();
    }

    /*!
      \brief Recover a complete forest in checkpoint order.

      All ranks supply the same global leaves in strictly increasing curve
      order. Their indices are preserved as global ids for the field records.
      Ownership is recomputed for the current communicator.
    */
    GlobalGrid( MPI_Comm comm,
                const std::shared_ptr<GlobalMesh<mesh_type>>& global_mesh,
                const std::array<bool, NumSpaceDim>& periodic,
                std::vector<block_id_type> leaves )
        : _comm( comm )
        , _global_mesh( global_mesh )
        , _periodic( periodic )
    {
        if ( leaves.empty() || leaves.size() > std::numeric_limits<int>::max() )
            throw std::runtime_error( "AdaptiveMesh: invalid leaf count" );
        MPI_Comm_rank( _comm, &_comm_rank );
        MPI_Comm_size( _comm, &_comm_size );
        installLeaves( std::move( leaves ) );
        validateForest();
    }

    MPI_Comm comm() const { return _comm; }
    int commRank() const { return _comm_rank; }
    int commSize() const { return _comm_size; }

    const GlobalMesh<mesh_type>& globalMesh() const { return *_global_mesh; }
    std::shared_ptr<GlobalMesh<mesh_type>> globalMeshPtr() const
    {
        return _global_mesh;
    }

    bool isPeriodic( const int dim ) const { return _periodic[dim]; }
    const std::array<bool, NumSpaceDim>& periodic() const { return _periodic; }
    int maxLevel() const { return _global_mesh->maxLevel(); }
    const AdaptiveBlockShape<NumSpaceDim>& shape() const
    {
        return _global_mesh->blockShape();
    }

    int totalNumBlock() const { return static_cast<int>( _leaves.size() ); }
    int numGlobalLeaves() const { return static_cast<int>( _leaves.size() ); }
    int numLocalLeaves() const
    {
        return _rank_offsets[_comm_rank + 1] - _rank_offsets[_comm_rank];
    }
    int localBeginGid() const { return _rank_offsets[_comm_rank]; }
    int localEndGid() const { return _rank_offsets[_comm_rank + 1]; }

    const block_id_type& globalLeaf( const int gid ) const
    {
        return _leaves[gid];
    }
    const block_id_type& localLeaf( const int lid ) const
    {
        return _leaves[_rank_offsets[_comm_rank] + lid];
    }
    int ownerRank( const int gid ) const { return _owner_rank[gid]; }
    int globalToLocal( const int gid ) const
    {
        return gid - _rank_offsets[_owner_rank[gid]];
    }
    const std::vector<int>& rankOffsets() const { return _rank_offsets; }

    int findLeafGid( const block_id_type& id ) const
    {
        const auto it = _leaf_map.find( id );
        return ( it != _leaf_map.end() ) ? it->second : -1;
    }

    int numBlocks( const int level, const std::size_t dim ) const
    {
        return _global_mesh->numBlocks( level, dim );
    }

    Scalar cellSize( const int level, const std::size_t dim ) const
    {
        return _global_mesh->cellSize( level, dim );
    }

    std::array<Scalar, NumSpaceDim>
    blockLowCorner( const block_id_type& id ) const
    {
        std::array<Scalar, NumSpaceDim> x0{};
        const auto& bc = shape().block_cells;
        for ( std::size_t d = 0; d < NumSpaceDim; ++d )
        {
            const Scalar bsize =
                cellSize( id.level, d ) * static_cast<Scalar>( bc[d] );
            x0[d] = _global_mesh->lowCorner( d ) +
                    static_cast<Scalar>( id.coord[d] ) * bsize;
        }
        return x0;
    }

    bool isPhysicalBoundary( const block_id_type& id, const int dim,
                             const int side ) const
    {
        if ( _periodic[dim] )
            return false;
        if ( side == 0 )
            return id.coord[dim] == 0;
        return static_cast<int>( id.coord[dim] ) + 1 ==
               numBlocks( id.level, dim );
    }

    block_id_type childId( const block_id_type& parent, const int child ) const
    {
        block_id_type cid;
        cid.level = parent.level + 1;
        int rem = child;
        const auto& rr = shape().refine_ratio;
        for ( std::size_t d = 0; d < NumSpaceDim; ++d )
        {
            const int r = rr[d];
            const int off = rem % r;
            rem /= r;
            cid.coord[d] = parent.coord[d] * static_cast<std::uint32_t>( r ) +
                           static_cast<std::uint32_t>( off );
        }
        return cid;
    }

    block_id_type parentId( const block_id_type& child ) const
    {
        block_id_type pid;
        pid.level = child.level - 1;
        const auto& rr = shape().refine_ratio;
        for ( std::size_t d = 0; d < NumSpaceDim; ++d )
        {
            pid.coord[d] = child.coord[d] / static_cast<std::uint32_t>( rr[d] );
        }
        return pid;
    }

    AdaptiveNeighborInfo<NumSpaceDim>
    queryNeighbor( const block_id_type& blk,
                   const std::array<int, NumSpaceDim>& delta ) const
    {
        AdaptiveNeighborInfo<NumSpaceDim> info;
        for ( std::size_t d = 0; d < NumSpaceDim; ++d )
        {
            const int nb = numBlocks( blk.level, d );
            int raw = static_cast<int>( blk.coord[d] ) + delta[d];
            if ( raw < 0 || raw >= nb )
            {
                if ( !_periodic[d] )
                {
                    info.kind = AdaptiveNeighborKind::PhysicalBoundary;
                    return info;
                }
                raw = ( ( raw % nb ) + nb ) % nb;
            }
            info.wrapped_same_coord[d] = static_cast<std::uint32_t>( raw );
        }

        block_id_type same_id{ blk.level, info.wrapped_same_coord };
        const int same_gid = findLeafGid( same_id );
        if ( same_gid >= 0 )
        {
            info.kind = AdaptiveNeighborKind::SameLevel;
            info.gid = same_gid;
            return info;
        }

        if ( blk.level > 0 )
        {
            block_id_type coarse_id;
            coarse_id.level = blk.level - 1;
            const auto& rr = shape().refine_ratio;
            for ( std::size_t d = 0; d < NumSpaceDim; ++d )
            {
                const int r = rr[d];
                coarse_id.coord[d] = info.wrapped_same_coord[d] /
                                     static_cast<std::uint32_t>( r );
                info.coarse_child_pos[d] =
                    static_cast<int>( info.wrapped_same_coord[d] ) % r;
            }
            const int coarse_gid = findLeafGid( coarse_id );
            if ( coarse_gid >= 0 )
            {
                info.kind = AdaptiveNeighborKind::Coarser;
                info.gid = coarse_gid;
                return info;
            }
        }

        info.kind = AdaptiveNeighborKind::Finer;
        return info;
    }

    int findFinerNeighborChild(
        const int coarse_level,
        const std::array<std::uint32_t, NumSpaceDim>& wrapped_same_coord,
        const std::array<int, NumSpaceDim>& child_off ) const
    {
        block_id_type fine_id;
        fine_id.level = coarse_level + 1;
        const auto& rr = shape().refine_ratio;
        for ( std::size_t d = 0; d < NumSpaceDim; ++d )
        {
            fine_id.coord[d] =
                wrapped_same_coord[d] * static_cast<std::uint32_t>( rr[d] ) +
                static_cast<std::uint32_t>( child_off[d] );
        }
        const int gid = findLeafGid( fine_id );
        if ( gid < 0 )
        {
            throw std::runtime_error(
                "Cabana::Grid::GlobalGrid<AdaptiveMesh>: 2:1 balance "
                "invariant violated" );
        }
        return gid;
    }

    bool adapt( const std::vector<RefineFlag>& local_flags,
                const int safety_zone = 1 )
    {
        if ( static_cast<int>( local_flags.size() ) != numLocalLeaves() )
        {
            throw std::runtime_error(
                "Cabana::Grid::GlobalGrid<AdaptiveMesh>::adapt: local_flags "
                "size mismatch" );
        }

        const int nglob = numGlobalLeaves();
        std::vector<signed char> send_buf( local_flags.size() );
        for ( std::size_t i = 0; i < local_flags.size(); ++i )
            send_buf[i] = static_cast<signed char>( local_flags[i] );

        std::vector<int> counts( _comm_size ), displs( _comm_size );
        for ( int r = 0; r < _comm_size; ++r )
        {
            counts[r] = _rank_offsets[r + 1] - _rank_offsets[r];
            displs[r] = _rank_offsets[r];
        }

        std::vector<signed char> global_raw( nglob );
        MPI_Allgatherv( send_buf.data(), static_cast<int>( send_buf.size() ),
                        MPI_SIGNED_CHAR, global_raw.data(), counts.data(),
                        displs.data(), MPI_SIGNED_CHAR, _comm );

        const int max_lvl = maxLevel();
        if ( max_lvl == 0 )
            return false;

        std::vector<RefineFlag> flags( nglob );
        for ( int g = 0; g < nglob; ++g )
            flags[g] = static_cast<RefineFlag>( global_raw[g] );

        expandSafetyZone( flags, safety_zone );

        using LeafSet =
            std::unordered_set<block_id_type, AdaptiveBlockIdHash<NumSpaceDim>>;
        LeafSet active_set;
        active_set.reserve( static_cast<std::size_t>( nglob ) * 2 );

        LeafSet derefine_candidates;
        const int nchild = shape().numChildren();

        for ( int g = 0; g < nglob; ++g )
        {
            const auto& blk = _leaves[g];
            if ( flags[g] == RefineFlag::Refine && blk.level < max_lvl )
            {
                for ( int c = 0; c < nchild; ++c )
                    active_set.insert( childId( blk, c ) );
            }
            else
            {
                active_set.insert( blk );
                if ( flags[g] == RefineFlag::Derefine && blk.level > 0 )
                    derefine_candidates.insert( blk );
            }
        }

        enforceBalance( active_set );
        coarsenSiblings( active_set, derefine_candidates );

        std::vector<block_id_type> next_leaves( active_set.begin(),
                                                active_set.end() );
        sortLeaves( next_leaves );

        if ( next_leaves == _leaves )
            return false;

        installLeaves( std::move( next_leaves ) );
        return true;
    }

    bool checkBalanceInvariant() const
    {
        for ( const auto& blk : _leaves )
        {
            bool ok = true;
            forEachNeighborOffset(
                [&]( const std::array<int, NumSpaceDim>& delta )
                {
                    std::array<std::uint32_t, NumSpaceDim> wrapped{};
                    if ( !wrapCoord( blk.level, blk.coord, delta, wrapped ) )
                        return;
                    const int cov_lvl =
                        coveringLeafLevel( _leaf_map, blk.level, wrapped );
                    if ( cov_lvl >= 0 && ( blk.level - cov_lvl > 1 ) )
                        ok = false;
                } );
            if ( !ok )
                return false;
        }
        return true;
    }

  private:
    MPI_Comm _comm;
    int _comm_rank = 0;
    int _comm_size = 1;
    std::shared_ptr<GlobalMesh<mesh_type>> _global_mesh;
    std::array<bool, NumSpaceDim> _periodic{};

    std::vector<block_id_type> _leaves;
    std::unordered_map<block_id_type, int, AdaptiveBlockIdHash<NumSpaceDim>>
        _leaf_map;
    std::vector<int> _owner_rank;
    std::vector<int> _rank_offsets;

    template <class Fn>
    static void forEachNeighborOffset( Fn&& fn )
    {
        if constexpr ( 3 == NumSpaceDim )
        {
            for ( int dz = -1; dz <= 1; ++dz )
                for ( int dy = -1; dy <= 1; ++dy )
                    for ( int dx = -1; dx <= 1; ++dx )
                    {
                        if ( dx == 0 && dy == 0 && dz == 0 )
                            continue;
                        fn( std::array<int, 3>{ dx, dy, dz } );
                    }
        }
        else
        {
            for ( int dy = -1; dy <= 1; ++dy )
                for ( int dx = -1; dx <= 1; ++dx )
                {
                    if ( dx == 0 && dy == 0 )
                        continue;
                    fn( std::array<int, 2>{ dx, dy } );
                }
        }
    }

    bool wrapCoord( const int level,
                    const std::array<std::uint32_t, NumSpaceDim>& base,
                    const std::array<int, NumSpaceDim>& delta,
                    std::array<std::uint32_t, NumSpaceDim>& out ) const
    {
        for ( std::size_t d = 0; d < NumSpaceDim; ++d )
        {
            const int nb = numBlocks( level, d );
            int raw = static_cast<int>( base[d] ) + delta[d];
            if ( raw < 0 || raw >= nb )
            {
                if ( !_periodic[d] )
                    return false;
                raw = ( ( raw % nb ) + nb ) % nb;
            }
            out[d] = static_cast<std::uint32_t>( raw );
        }
        return true;
    }

    template <class MapOrSet>
    int coveringLeafLevel(
        const MapOrSet& container, const int query_level,
        const std::array<std::uint32_t, NumSpaceDim>& query_coord ) const
    {
        const auto& rr = shape().refine_ratio;
        for ( int lvl = query_level; lvl >= 0; --lvl )
        {
            block_id_type cand;
            cand.level = lvl;
            const int shift = query_level - lvl;
            for ( std::size_t d = 0; d < NumSpaceDim; ++d )
            {
                cand.coord[d] = ( rr[d] == 2 ) ? ( query_coord[d] >> shift )
                                               : query_coord[d];
            }
            if ( container.find( cand ) != container.end() )
                return lvl;
        }
        return -1;
    }

    template <class LeafSet>
    bool findCoveringCoarseLeaf(
        const LeafSet& set, const int query_level,
        const std::array<std::uint32_t, NumSpaceDim>& query_coord,
        block_id_type& found ) const
    {
        const auto& rr = shape().refine_ratio;
        for ( int lvl = query_level; lvl >= 0; --lvl )
        {
            block_id_type cand;
            cand.level = lvl;
            const int shift = query_level - lvl;
            for ( std::size_t d = 0; d < NumSpaceDim; ++d )
            {
                cand.coord[d] = ( rr[d] == 2 ) ? ( query_coord[d] >> shift )
                                               : query_coord[d];
            }
            if ( set.find( cand ) != set.end() )
            {
                found = cand;
                return true;
            }
        }
        return false;
    }

    void expandSafetyZone( std::vector<RefineFlag>& flags,
                           const int safety_zone ) const
    {
        const int nglob = numGlobalLeaves();
        const int max_lvl = maxLevel();
        const int nchild = shape().numChildren();

        for ( int g = 0; g < nglob; ++g )
        {
            if ( flags[g] != RefineFlag::Refine )
                continue;
            const auto& blk = _leaves[g];
            forEachNeighborOffset(
                [&]( const std::array<int, NumSpaceDim>& delta )
                {
                    const auto nb = queryNeighbor( blk, delta );
                    if ( nb.kind == AdaptiveNeighborKind::SameLevel ||
                         nb.kind == AdaptiveNeighborKind::Coarser )
                    {
                        if ( flags[nb.gid] == RefineFlag::Derefine )
                            flags[nb.gid] = RefineFlag::Keep;
                    }
                } );
        }

        std::vector<RefineFlag> cur = flags;
        for ( int pass = 0; pass < safety_zone; ++pass )
        {
            std::vector<RefineFlag> next = cur;
            for ( int g = 0; g < nglob; ++g )
            {
                if ( cur[g] != RefineFlag::Refine ||
                     _leaves[g].level >= max_lvl )
                {
                    continue;
                }
                const auto& blk = _leaves[g];
                forEachNeighborOffset(
                    [&]( const std::array<int, NumSpaceDim>& delta )
                    {
                        const auto nb = queryNeighbor( blk, delta );
                        if ( nb.kind == AdaptiveNeighborKind::SameLevel ||
                             nb.kind == AdaptiveNeighborKind::Coarser )
                        {
                            next[nb.gid] = RefineFlag::Refine;
                        }
                        else if ( nb.kind == AdaptiveNeighborKind::Finer )
                        {
                            block_id_type parent{ blk.level,
                                                  nb.wrapped_same_coord };
                            for ( int c = 0; c < nchild; ++c )
                            {
                                const int fgid =
                                    findLeafGid( childId( parent, c ) );
                                if ( fgid >= 0 &&
                                     next[fgid] == RefineFlag::Derefine )
                                {
                                    next[fgid] = RefineFlag::Keep;
                                }
                            }
                        }
                    } );
            }
            cur.swap( next );
        }
        flags.swap( cur );
    }

    template <class LeafSet>
    void enforceBalance( LeafSet& set ) const
    {
        const int nchild = shape().numChildren();
        bool changed = true;
        while ( changed )
        {
            changed = false;
            std::vector<block_id_type> snapshot( set.begin(), set.end() );
            for ( const auto& blk : snapshot )
            {
                if ( blk.level < 2 || set.find( blk ) == set.end() )
                    continue;

                forEachNeighborOffset(
                    [&]( const std::array<int, NumSpaceDim>& delta )
                    {
                        std::array<std::uint32_t, NumSpaceDim> wrapped{};
                        if ( !wrapCoord( blk.level, blk.coord, delta,
                                         wrapped ) )
                        {
                            return;
                        }
                        block_id_type cov;
                        if ( findCoveringCoarseLeaf( set, blk.level, wrapped,
                                                     cov ) &&
                             cov.level < blk.level - 1 )
                        {
                            set.erase( cov );
                            for ( int c = 0; c < nchild; ++c )
                                set.insert( childId( cov, c ) );
                            changed = true;
                        }
                    } );
            }
        }
    }

    template <class LeafSet>
    void coarsenSiblings( LeafSet& set,
                          const LeafSet& derefine_candidates ) const
    {
        const int nchild = shape().numChildren();
        const auto& rr = shape().refine_ratio;
        LeafSet visited_parents;
        std::vector<block_id_type> snapshot( derefine_candidates.begin(),
                                             derefine_candidates.end() );

        for ( const auto& cand : snapshot )
        {
            if ( cand.level == 0 || set.find( cand ) == set.end() )
                continue;
            const block_id_type pid = parentId( cand );
            if ( !visited_parents.insert( pid ).second )
                continue;

            bool all_siblings_ready = true;
            for ( int c = 0; c < nchild; ++c )
            {
                const block_id_type sib = childId( pid, c );
                if ( set.find( sib ) == set.end() ||
                     derefine_candidates.find( sib ) ==
                         derefine_candidates.end() )
                {
                    all_siblings_ready = false;
                    break;
                }
            }
            if ( !all_siblings_ready )
                continue;

            bool safe_to_merge = true;
            forEachNeighborOffset(
                [&]( const std::array<int, NumSpaceDim>& delta )
                {
                    if ( !safe_to_merge )
                        return;
                    std::array<std::uint32_t, NumSpaceDim> wrapped_p{};
                    if ( !wrapCoord( pid.level, pid.coord, delta, wrapped_p ) )
                        return;

                    block_id_type nb_parent{ pid.level, wrapped_p };
                    if ( set.find( nb_parent ) != set.end() )
                        return;
                    if ( pid.level > 0 &&
                         set.find( parentId( nb_parent ) ) != set.end() )
                    {
                        return;
                    }

                    for ( int c = 0; c < nchild; ++c )
                    {
                        const block_id_type ch = childId( nb_parent, c );
                        bool touches = true;
                        for ( std::size_t d = 0; d < NumSpaceDim; ++d )
                        {
                            const int r = rr[d];
                            const int pos = static_cast<int>( ch.coord[d] ) % r;
                            if ( delta[d] == -1 && pos != r - 1 )
                                touches = false;
                            if ( delta[d] == 1 && pos != 0 )
                                touches = false;
                        }
                        if ( touches && set.find( ch ) == set.end() )
                        {
                            safe_to_merge = false;
                            break;
                        }
                    }
                } );

            if ( safe_to_merge )
            {
                for ( int c = 0; c < nchild; ++c )
                    set.erase( childId( pid, c ) );
                set.insert( pid );
            }
        }
    }

    unsigned hilbertBits() const
    {
        unsigned bits = 1;
        for ( std::size_t d = 0; d < NumSpaceDim; ++d )
        {
            const auto count =
                std::uint64_t( shape().root_blocks[d] )
                << ( shape().refine_ratio[d] == 2 ? maxLevel() : 0 );
            while ( ( std::uint64_t{ 1 } << bits ) < count )
                ++bits;
        }
        if ( bits > 64 / NumSpaceDim )
            throw std::runtime_error(
                "AdaptiveMesh: Hilbert index exceeds 64 bits" );
        return bits;
    }

    std::uint64_t hilbertKey( const block_id_type& leaf, unsigned bits ) const
    {
        auto anchor = leaf.coord;
        for ( std::size_t d = 0; d < NumSpaceDim; ++d )
            if ( shape().refine_ratio[d] == 2 )
                anchor[d] <<= maxLevel() - leaf.level;
        return Impl::hilbertEncode( anchor, bits );
    }

    void sortLeaves( std::vector<block_id_type>& leaves ) const
    {
        if ( shape().order == AdaptiveBlockOrder::Morton )
        {
            std::sort( leaves.begin(), leaves.end(),
                       [this]( const auto& a, const auto& b )
                       {
                           return Impl::adaptiveMortonLess<NumSpaceDim>(
                               a, b, maxLevel(), shape().refine_ratio );
                       } );
            return;
        }

        // Compute the rotation and reflection sequence once per leaf.
        const unsigned bits = hilbertBits();
        std::vector<std::pair<std::uint64_t, block_id_type>> keyed;
        keyed.reserve( leaves.size() );
        for ( const auto& leaf : leaves )
            keyed.emplace_back( hilbertKey( leaf, bits ), leaf );
        std::sort( keyed.begin(), keyed.end(),
                   []( const auto& a, const auto& b )
                   { return a.first < b.first; } );
        for ( std::size_t i = 0; i < leaves.size(); ++i )
            leaves[i] = keyed[i].second;
    }

    void buildRootLeaves()
    {
        const auto& rb = shape().root_blocks;
        std::vector<block_id_type> roots;
        if constexpr ( 3 == NumSpaceDim )
        {
            roots.reserve( static_cast<std::size_t>( rb[0] ) * rb[1] * rb[2] );
            for ( int k = 0; k < rb[2]; ++k )
                for ( int j = 0; j < rb[1]; ++j )
                    for ( int i = 0; i < rb[0]; ++i )
                    {
                        roots.push_back( block_id_type{
                            0,
                            { static_cast<std::uint32_t>( i ),
                              static_cast<std::uint32_t>( j ),
                              static_cast<std::uint32_t>( k ) } } );
                    }
        }
        else
        {
            roots.reserve( static_cast<std::size_t>( rb[0] ) * rb[1] );
            for ( int j = 0; j < rb[1]; ++j )
                for ( int i = 0; i < rb[0]; ++i )
                {
                    roots.push_back(
                        block_id_type{ 0,
                                       { static_cast<std::uint32_t>( i ),
                                         static_cast<std::uint32_t>( j ) } } );
                }
        }

        sortLeaves( roots );
        installLeaves( std::move( roots ) );
    }

    //! Reject holes, overlaps and inadmissible neighbors before exposing gids.
    void validateForest() const
    {
        const auto bits =
            shape().order == AdaptiveBlockOrder::Hilbert ? hilbertBits() : 0u;
        std::vector<std::size_t> counts( maxLevel() + 1 );
        for ( int g = 0; g < numGlobalLeaves(); ++g )
        {
            const auto& blk = _leaves[g];
            if ( blk.level < 0 || blk.level > maxLevel() )
                throw std::runtime_error( "AdaptiveMesh: invalid leaf level" );
            for ( std::size_t d = 0; d < NumSpaceDim; ++d )
                if ( blk.coord[d] >=
                     static_cast<std::uint32_t>( numBlocks( blk.level, d ) ) )
                    throw std::runtime_error(
                        "AdaptiveMesh: leaf outside domain" );
            if ( g > 0 && !( bits ? hilbertKey( _leaves[g - 1], bits ) <
                                        hilbertKey( blk, bits )
                                  : Impl::adaptiveMortonLess<NumSpaceDim>(
                                        _leaves[g - 1], blk, maxLevel(),
                                        shape().refine_ratio ) ) )
                throw std::runtime_error( "AdaptiveMesh: leaves must be unique "
                                          "and in the configured curve order" );
            if ( blk.level > 0 &&
                 coveringLeafLevel( _leaf_map, blk.level - 1,
                                    parentId( blk ).coord ) >= 0 )
                throw std::runtime_error( "AdaptiveMesh: overlapping leaves" );
            ++counts[blk.level];
        }

        // Disjoint dyadic leaves cover the box iff their total volume equals
        // that of the roots. Sum in whole blocks to avoid roundoff at depth.
        const auto children = shape().numChildren();
        for ( int l = maxLevel(); l > 0; --l )
        {
            if ( counts[l] % children != 0 )
                throw std::runtime_error( "AdaptiveMesh: incomplete subtree" );
            counts[l - 1] += counts[l] / children;
        }
        std::size_t roots = 1;
        for ( const int n : shape().root_blocks )
            roots *= n;
        if ( counts[0] != roots )
            throw std::runtime_error( "AdaptiveMesh: incomplete forest" );
        if ( !checkBalanceInvariant() )
            throw std::runtime_error( "AdaptiveMesh: unbalanced forest" );
    }

    void installLeaves( std::vector<block_id_type>&& sorted_leaves )
    {
        _leaves = std::move( sorted_leaves );
        const int nglob = static_cast<int>( _leaves.size() );

        _leaf_map.clear();
        _leaf_map.reserve( static_cast<std::size_t>( nglob ) * 2 );
        for ( int g = 0; g < nglob; ++g )
            _leaf_map.emplace( _leaves[g], g );

        _rank_offsets.assign( _comm_size + 1, 0 );
        _owner_rank.resize( nglob );
        const int base = nglob / _comm_size;
        const int rem = nglob % _comm_size;
        for ( int r = 0; r < _comm_size; ++r )
        {
            const int cnt = base + ( r < rem ? 1 : 0 );
            _rank_offsets[r + 1] = _rank_offsets[r] + cnt;
            for ( int g = _rank_offsets[r]; g < _rank_offsets[r + 1]; ++g )
                _owner_rank[g] = r;
        }
    }
};

template <class Scalar, std::size_t NumSpaceDim>
std::shared_ptr<GlobalGrid<AdaptiveMesh<Scalar, NumSpaceDim>>>
createAdaptiveGlobalGrid(
    MPI_Comm comm,
    const std::shared_ptr<GlobalMesh<AdaptiveMesh<Scalar, NumSpaceDim>>>&
        global_mesh,
    const std::array<bool, NumSpaceDim>& periodic )
{
    return std::make_shared<GlobalGrid<AdaptiveMesh<Scalar, NumSpaceDim>>>(
        comm, global_mesh, periodic );
}

//---------------------------------------------------------------------------//
/*!
  \brief LocalGrid specialization for AdaptiveMesh.

  Index spaces have rank NumSpaceDim + 1 with the local block index as axis 0:
  (block, i, j[, k]). Owned entities occupy [halo_width, halo_width + N_d) in
  each spatial direction (+1 on the staggered normal/tangential axes of
  Face<Dir>, Node, and Edge<Dir>), matching Cabana's structured indexing.
*/
template <class Scalar, std::size_t NumSpaceDim>
class LocalGrid<AdaptiveMesh<Scalar, NumSpaceDim>>
{
  public:
    using mesh_type = AdaptiveMesh<Scalar, NumSpaceDim>;
    using scalar_type = Scalar;
    static constexpr std::size_t num_space_dim = NumSpaceDim;
    using block_id_type = AdaptiveBlockId<NumSpaceDim>;

    LocalGrid( const std::shared_ptr<GlobalGrid<mesh_type>>& global_grid,
               const int halo_cell_width )
        : _global_grid( global_grid )
        , _halo_cell_width( halo_cell_width )
    {
        if ( halo_cell_width < 0 )
        {
            throw std::invalid_argument(
                "Cabana::Grid::LocalGrid<AdaptiveMesh>: negative halo width" );
        }
        cacheGeometryHost();
    }

    const GlobalGrid<mesh_type>& globalGrid() const { return *_global_grid; }
    GlobalGrid<mesh_type>& globalGrid() { return *_global_grid; }
    std::shared_ptr<GlobalGrid<mesh_type>> globalGridPtr() const
    {
        return _global_grid;
    }

    int haloCellWidth() const { return _halo_cell_width; }
    int numLocalBlocks() const { return _global_grid->numLocalLeaves(); }
    const std::array<int, NumSpaceDim>& blockCells() const
    {
        return _global_grid->shape().block_cells;
    }

    //! Refresh cached per-block coordinates after GlobalGrid::adapt().
    void refreshFromGlobalGrid() { cacheGeometryHost(); }

    //! Device view (numLocalBlocks, NumSpaceDim) of 1/dx per local block.
    template <class MemorySpace>
    Kokkos::View<Scalar**, Kokkos::LayoutRight, MemorySpace>
    blockInvCellSizes() const
    {
        Kokkos::View<Scalar**, Kokkos::LayoutRight, MemorySpace> dev(
            "cabana_adaptive_inv_dx", _inv_dx_host.extent( 0 ), NumSpaceDim );
        Kokkos::deep_copy( dev, _inv_dx_host );
        return dev;
    }

    //! Device view (numLocalBlocks, NumSpaceDim) of physical low corners.
    template <class MemorySpace>
    Kokkos::View<Scalar**, Kokkos::LayoutRight, MemorySpace>
    blockLowCorners() const
    {
        Kokkos::View<Scalar**, Kokkos::LayoutRight, MemorySpace> dev(
            "cabana_adaptive_x0", _low_corner_host.extent( 0 ), NumSpaceDim );
        Kokkos::deep_copy( dev, _low_corner_host );
        return dev;
    }

    //! Device view (numLocalBlocks, NumSpaceDim) of cell sizes dx.
    template <class MemorySpace>
    Kokkos::View<Scalar**, Kokkos::LayoutRight, MemorySpace>
    blockCellSizes() const
    {
        Kokkos::View<Scalar**, Kokkos::LayoutRight, MemorySpace> dev(
            "cabana_adaptive_dx", _dx_host.extent( 0 ), NumSpaceDim );
        Kokkos::deep_copy( dev, _dx_host );
        return dev;
    }

    //! Device mask (numLocalBlocks) == 1 if block touches physical face.
    template <class MemorySpace>
    Kokkos::View<int*, MemorySpace> physicalBoundaryMask( const int dim,
                                                          const int side ) const
    {
        const int nlocal = numLocalBlocks();
        Kokkos::View<int*, MemorySpace> dev( "cabana_adaptive_bc_mask",
                                             nlocal );
        auto h = Kokkos::create_mirror_view( dev );
        for ( int b = 0; b < nlocal; ++b )
        {
            h( b ) = _global_grid->isPhysicalBoundary(
                         _global_grid->localLeaf( b ), dim, side )
                         ? 1
                         : 0;
        }
        Kokkos::deep_copy( dev, h );
        return dev;
    }

    template <class DecompositionTag, class EntityType>
    IndexSpace<static_cast<long>( NumSpaceDim + 1 )>
    indexSpace( DecompositionTag, EntityType, Local ) const
    {
        static_assert( std::is_same_v<DecompositionTag, Own> ||
                           std::is_same_v<DecompositionTag, Ghost>,
                       "LocalGrid<AdaptiveMesh>: invalid DecompositionTag" );

        constexpr long rank = static_cast<long>( NumSpaceDim + 1 );
        std::array<long, rank> lo{}, hi{};
        lo[0] = 0;
        hi[0] = numLocalBlocks();

        const auto& bc = blockCells();
        const int ng = _halo_cell_width;
        for ( std::size_t d = 0; d < NumSpaceDim; ++d )
        {
            const int extra = entityExtraAlongAxis<EntityType>( d );
            if constexpr ( std::is_same_v<DecompositionTag, Own> )
            {
                lo[d + 1] = ng;
                hi[d + 1] = ng + bc[d] + extra;
            }
            else
            {
                lo[d + 1] = 0;
                hi[d + 1] = bc[d] + 2 * ng + extra;
            }
        }
        return IndexSpace<rank>( lo, hi );
    }

  private:
    template <class EntityType>
    static constexpr int entityExtraAlongAxis( const std::size_t d ) noexcept
    {
        if constexpr ( isCell<EntityType>::value )
            return 0;
        else if constexpr ( isNode<EntityType>::value )
            return 1;
        else if constexpr ( isFace<EntityType>::value )
            return ( static_cast<int>( d ) == EntityType::dim ) ? 1 : 0;
        else if constexpr ( isEdge<EntityType>::value )
            return ( static_cast<int>( d ) != EntityType::dim ) ? 1 : 0;
        else
            return 0;
    }

    void cacheGeometryHost()
    {
        const int nlocal = _global_grid->numLocalLeaves();
        _inv_dx_host =
            Kokkos::View<Scalar**, Kokkos::LayoutRight, Kokkos::HostSpace>(
                "cabana_adaptive_inv_dx_h", nlocal, NumSpaceDim );
        _dx_host =
            Kokkos::View<Scalar**, Kokkos::LayoutRight, Kokkos::HostSpace>(
                "cabana_adaptive_dx_h", nlocal, NumSpaceDim );
        _low_corner_host =
            Kokkos::View<Scalar**, Kokkos::LayoutRight, Kokkos::HostSpace>(
                "cabana_adaptive_x0_h", nlocal, NumSpaceDim );

        for ( int b = 0; b < nlocal; ++b )
        {
            const auto& blk = _global_grid->localLeaf( b );
            const auto x0 = _global_grid->blockLowCorner( blk );
            for ( std::size_t d = 0; d < NumSpaceDim; ++d )
            {
                const Scalar dx = _global_grid->cellSize( blk.level, d );
                _dx_host( b, d ) = dx;
                _inv_dx_host( b, d ) = Scalar( 1.0 ) / dx;
                _low_corner_host( b, d ) = x0[d];
            }
        }
    }

    std::shared_ptr<GlobalGrid<mesh_type>> _global_grid;
    int _halo_cell_width = 0;
    Kokkos::View<Scalar**, Kokkos::LayoutRight, Kokkos::HostSpace> _inv_dx_host;
    Kokkos::View<Scalar**, Kokkos::LayoutRight, Kokkos::HostSpace> _dx_host;
    Kokkos::View<Scalar**, Kokkos::LayoutRight, Kokkos::HostSpace>
        _low_corner_host;
};

} // namespace Grid
} // namespace Cabana

#endif // end CABANA_GRID_ADAPTIVEMESH_HPP

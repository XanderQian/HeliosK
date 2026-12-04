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
  \file Cabana_Grid_AdaptiveHalo.hpp
  \brief Multi-resolution Halo, coarse-fine FaceFlux sync, and Regrid transfer.
*/
#ifndef CABANA_GRID_ADAPTIVEHALO_HPP
#define CABANA_GRID_ADAPTIVEHALO_HPP

#include <Cabana_Grid_AdaptiveArray.hpp>
#include <Cabana_Grid_AdaptiveMesh.hpp>
#include <Cabana_Grid_HaloBase.hpp>
#include <Cabana_Grid_MpiTraits.hpp>

#include <Kokkos_Core.hpp>
#include <mpi.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <map>
#include <memory>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace Cabana
{
namespace Grid
{

namespace Impl
{

template <class Scalar>
KOKKOS_INLINE_FUNCTION Scalar adaptiveMinmod( const Scalar a,
                                              const Scalar b ) noexcept
{
    if ( a * b <= Scalar( 0 ) )
        return Scalar( 0 );
    return ( Kokkos::fabs( a ) < Kokkos::fabs( b ) ) ? a : b;
}

inline int wrapOwnedCell( const int raw_idx, const int ng,
                          const int width ) noexcept
{
    const int rel = ( ( raw_idx - ng ) % width + width ) % width;
    return ng + rel;
}

} // namespace Impl

//---------------------------------------------------------------------------//
/*!
  \brief Multi-resolution halo communicator for Array<..., AdaptiveMesh, ...>.

  Supports both standard Cabana gather()/scatter() calls and level-interleaved
  exchangeWithBoundaries() with caller-provided slope admissibility and
  per-level physical boundary callbacks.
*/
template <class ArrayType>
class AdaptiveHalo
{
  public:
    using array_type = ArrayType;
    using value_type = typename ArrayType::value_type;
    using mesh_type = typename ArrayType::mesh_type;
    using memory_space = typename ArrayType::memory_space;
    static constexpr std::size_t num_space_dim = ArrayType::num_space_dim;

  private:
    enum class PatchOp : signed char
    {
        SameCopy = 0,
        FineToCoarse = 1,
        CoarseToFine = 2
    };

    struct PatchTask
    {
        PatchOp op = PatchOp::SameCopy;
        int src_gid = -1;
        int dst_gid = -1;
        int src_rank = 0;
        int dst_rank = 0;
        std::array<int, num_space_dim> delta{};
        std::array<int, num_space_dim> dst_lo{};
        std::array<int, num_space_dim> dst_hi{};
        std::array<int, num_space_dim> coarse_pos{};
        std::size_t buf_offset = 0;
        std::size_t scalar_count = 0;
    };

    struct RankExchangePlan
    {
        std::vector<PatchTask> local_tasks;
        std::vector<PatchTask> send_tasks;
        std::vector<PatchTask> recv_tasks;
        std::vector<int> send_ranks;
        std::vector<std::size_t> send_offsets;
        std::vector<int> recv_ranks;
        std::vector<std::size_t> recv_offsets;
    };

  public:
    AdaptiveHalo() = default;

    AdaptiveHalo( const int width, const ArrayType& array )
    {
        rebuild( *array.layout()->localGrid(), width,
                 array.layout()->dofsPerEntity() );
    }

    void rebuild( const LocalGrid<mesh_type>& local_grid, const int width,
                  const int num_comp )
    {
        const auto& ggrid = local_grid.globalGrid();
        if ( width > local_grid.haloCellWidth() )
        {
            throw std::runtime_error(
                "Cabana::Grid::AdaptiveHalo: requested width exceeds "
                "LocalGrid halo width" );
        }

        _comm = ggrid.comm();
        _comm_rank = ggrid.commRank();
        _halo_width = width;
        _num_comp = num_comp;
        _max_level = ggrid.maxLevel();
        _shape = ggrid.shape();
        _periodic = ggrid.periodic();

        _level_num_blocks.resize( _max_level + 1 );
        for ( int lvl = 0; lvl <= _max_level; ++lvl )
        {
            for ( std::size_t d = 0; d < num_space_dim; ++d )
                _level_num_blocks[lvl][d] = ggrid.numBlocks( lvl, d );
        }

        _local_levels.resize( ggrid.numLocalLeaves() );
        for ( int lid = 0; lid < ggrid.numLocalLeaves(); ++lid )
            _local_levels[lid] = ggrid.localLeaf( lid ).level;

        _phase1_plan = RankExchangePlan{};
        _coarse_to_fine_plans.assign( _max_level + 1, RankExchangePlan{} );

        std::vector<PatchTask> p1_raw;
        std::vector<std::vector<PatchTask>> c2f_raw( _max_level + 1 );

        const int nglob = ggrid.numGlobalLeaves();
        for ( int dst_gid = 0; dst_gid < nglob; ++dst_gid )
        {
            const auto& dst_blk = ggrid.globalLeaf( dst_gid );
            const int dst_rank = ggrid.ownerRank( dst_gid );

            forEachDelta(
                [&]( const std::array<int, num_space_dim>& delta )
                {
                    const auto nb = ggrid.queryNeighbor( dst_blk, delta );
                    if ( nb.kind == AdaptiveNeighborKind::PhysicalBoundary )
                        return;

                    std::array<int, num_space_dim> base_lo{}, base_hi{};
                    const int pad = local_grid.haloCellWidth() - _halo_width;
                    for ( std::size_t d = 0; d < num_space_dim; ++d )
                    {
                        const int ng = local_grid.haloCellWidth();
                        const int bc = _shape.block_cells[d];
                        if ( delta[d] == -1 )
                        {
                            base_lo[d] = pad;
                            base_hi[d] = ng;
                        }
                        else if ( delta[d] == 0 )
                        {
                            base_lo[d] = ng;
                            base_hi[d] = ng + bc;
                        }
                        else
                        {
                            base_lo[d] = ng + bc;
                            base_hi[d] = ng + bc + _halo_width;
                        }
                    }

                    if ( nb.kind == AdaptiveNeighborKind::SameLevel )
                    {
                        const int src_rank = ggrid.ownerRank( nb.gid );
                        if ( src_rank != _comm_rank && dst_rank != _comm_rank )
                            return;
                        PatchTask t;
                        t.op = PatchOp::SameCopy;
                        t.src_gid = nb.gid;
                        t.dst_gid = dst_gid;
                        t.src_rank = src_rank;
                        t.dst_rank = dst_rank;
                        t.delta = delta;
                        t.dst_lo = base_lo;
                        t.dst_hi = base_hi;
                        t.scalar_count =
                            boxCells( base_lo, base_hi ) * _num_comp;
                        p1_raw.push_back( t );
                    }
                    else if ( nb.kind == AdaptiveNeighborKind::Coarser )
                    {
                        const int src_rank = ggrid.ownerRank( nb.gid );
                        if ( src_rank != _comm_rank && dst_rank != _comm_rank )
                            return;
                        PatchTask t;
                        t.op = PatchOp::CoarseToFine;
                        t.src_gid = nb.gid;
                        t.dst_gid = dst_gid;
                        t.src_rank = src_rank;
                        t.dst_rank = dst_rank;
                        t.delta = delta;
                        t.dst_lo = base_lo;
                        t.dst_hi = base_hi;
                        t.coarse_pos = nb.coarse_child_pos;
                        t.scalar_count =
                            boxCells( base_lo, base_hi ) * _num_comp;
                        c2f_raw[dst_blk.level].push_back( t );
                    }
                    else if ( nb.kind == AdaptiveNeighborKind::Finer )
                    {
                        enumerateFinerTasks( ggrid, local_grid.haloCellWidth(),
                                             dst_blk, dst_gid, dst_rank, delta,
                                             nb.wrapped_same_coord, p1_raw );
                    }
                } );
        }

        _array_ng = local_grid.haloCellWidth();
        finalizePlan( ggrid, p1_raw, _phase1_plan );
        for ( int lvl = 1; lvl <= _max_level; ++lvl )
            finalizePlan( ggrid, c2f_raw[lvl], _coarse_to_fine_plans[lvl] );
    }

    //! Standard Cabana Halo::gather interface (unconstrained TVD slopes).
    template <class ExecutionSpace>
    void gather( const ExecutionSpace&, ArrayType& array ) const
    {
        exchangeWithBoundaries(
            array, []( const value_type* ) { return true; },
            []( const int ) {} );
    }

    //! Standard Cabana Halo::scatter interface (no-op: ghosts already written).
    template <class ExecutionSpace, class ReduceOp>
    void scatter( const ExecutionSpace&, ReduceOp, ArrayType& ) const
    {
    }

    /*!
      \brief Full two-phase multi-resolution ghost exchange.
      \param array          Target cell array.
      \param is_admissible  Predicate (const value_type* u) -> bool validating
                            prolonged child states; returns false to trigger
                            piecewise-constant parent fallback.
      \param fill_level_bc  Callback (int level) invoked right after interior
                            ghosts at that level are ready.
    */
    template <class AdmissiblePred, class LevelBcFn>
    void exchangeWithBoundaries( ArrayType& array,
                                 AdmissiblePred&& is_admissible,
                                 LevelBcFn&& fill_level_bc ) const
    {
        auto dev_view = array.view();
        auto host_view = Kokkos::create_mirror_view( dev_view );
        Kokkos::deep_copy( host_view, dev_view );

        executePlan( _phase1_plan, host_view, is_admissible, 3100 );

        Kokkos::deep_copy( dev_view, host_view );
        Kokkos::fence();
        fill_level_bc( 0 );

        if ( _max_level > 0 )
        {
            Kokkos::deep_copy( host_view, dev_view );
            for ( int lvl = 1; lvl <= _max_level; ++lvl )
            {
                executePlan( _coarse_to_fine_plans[lvl], host_view,
                             is_admissible, 3200 + lvl );
                Kokkos::deep_copy( dev_view, host_view );
                Kokkos::fence();
                fill_level_bc( lvl );
                if ( lvl < _max_level )
                    Kokkos::deep_copy( host_view, dev_view );
            }
        }
    }

  private:
    MPI_Comm _comm = MPI_COMM_NULL;
    int _comm_rank = 0;
    int _halo_width = 0;
    int _array_ng = 0;
    int _num_comp = 0;
    int _max_level = 0;
    AdaptiveBlockShape<num_space_dim> _shape{};
    std::array<bool, num_space_dim> _periodic{};
    std::vector<std::array<int, num_space_dim>> _level_num_blocks;
    std::vector<int> _local_levels;

    RankExchangePlan _phase1_plan;
    std::vector<RankExchangePlan> _coarse_to_fine_plans;

    template <class Fn>
    static void forEachDelta( Fn&& fn )
    {
        if constexpr ( 3 == num_space_dim )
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

    static std::size_t boxCells( const std::array<int, num_space_dim>& lo,
                                 const std::array<int, num_space_dim>& hi )
    {
        std::size_t n = 1;
        for ( std::size_t d = 0; d < num_space_dim; ++d )
            n *= static_cast<std::size_t>( hi[d] - lo[d] );
        return n;
    }

    void enumerateFinerTasks(
        const GlobalGrid<mesh_type>& ggrid, const int ng,
        const AdaptiveBlockId<num_space_dim>& dst_blk, const int dst_gid,
        const int dst_rank, const std::array<int, num_space_dim>& delta,
        const std::array<std::uint32_t, num_space_dim>& wrapped_same_coord,
        std::vector<PatchTask>& out ) const
    {
        std::array<int, num_space_dim> cmin{}, cmax{};
        for ( std::size_t d = 0; d < num_space_dim; ++d )
        {
            const int r = _shape.refine_ratio[d];
            if ( delta[d] == -1 )
            {
                cmin[d] = r - 1;
                cmax[d] = r;
            }
            else if ( delta[d] == 1 )
            {
                cmin[d] = 0;
                cmax[d] = 1;
            }
            else
            {
                cmin[d] = 0;
                cmax[d] = r;
            }
        }

        const int pad = ng - _halo_width;
        auto addChildTask = [&]( const std::array<int, num_space_dim>& coff )
        {
            const int src_gid = ggrid.findFinerNeighborChild(
                dst_blk.level, wrapped_same_coord, coff );
            const int src_rank = ggrid.ownerRank( src_gid );
            if ( src_rank != _comm_rank && dst_rank != _comm_rank )
                return;

            PatchTask t;
            t.op = PatchOp::FineToCoarse;
            t.src_gid = src_gid;
            t.dst_gid = dst_gid;
            t.src_rank = src_rank;
            t.dst_rank = dst_rank;
            t.delta = delta;
            for ( std::size_t d = 0; d < num_space_dim; ++d )
            {
                const int bc = _shape.block_cells[d];
                const int r = _shape.refine_ratio[d];
                if ( delta[d] == -1 )
                {
                    t.dst_lo[d] = pad;
                    t.dst_hi[d] = ng;
                }
                else if ( delta[d] == 1 )
                {
                    t.dst_lo[d] = ng + bc;
                    t.dst_hi[d] = ng + bc + _halo_width;
                }
                else
                {
                    const int half = bc / r;
                    t.dst_lo[d] = ng + coff[d] * half;
                    t.dst_hi[d] = ng + ( coff[d] + 1 ) * half;
                }
            }
            t.scalar_count = boxCells( t.dst_lo, t.dst_hi ) * _num_comp;
            out.push_back( t );
        };

        if constexpr ( 3 == num_space_dim )
        {
            for ( int cz = cmin[2]; cz < cmax[2]; ++cz )
                for ( int cy = cmin[1]; cy < cmax[1]; ++cy )
                    for ( int cx = cmin[0]; cx < cmax[0]; ++cx )
                        addChildTask( { cx, cy, cz } );
        }
        else
        {
            for ( int cy = cmin[1]; cy < cmax[1]; ++cy )
                for ( int cx = cmin[0]; cx < cmax[0]; ++cx )
                    addChildTask( { cx, cy } );
        }
    }

    void finalizePlan( const GlobalGrid<mesh_type>& ggrid,
                       const std::vector<PatchTask>& raw_tasks,
                       RankExchangePlan& plan ) const
    {
        std::map<int, std::vector<PatchTask>> by_dst_rank;
        std::map<int, std::vector<PatchTask>> by_src_rank;

        for ( PatchTask t : raw_tasks )
        {
            const int orig_src = t.src_gid;
            const int orig_dst = t.dst_gid;
            t.src_gid = ggrid.globalToLocal( orig_src );
            t.dst_gid = ggrid.globalToLocal( orig_dst );

            if ( t.src_rank == _comm_rank && t.dst_rank == _comm_rank )
                plan.local_tasks.push_back( t );
            else if ( t.src_rank == _comm_rank )
                by_dst_rank[t.dst_rank].push_back( t );
            else if ( t.dst_rank == _comm_rank )
                by_src_rank[t.src_rank].push_back( t );
        }

        plan.send_offsets.push_back( 0 );
        for ( auto& [rk, list] : by_dst_rank )
        {
            plan.send_ranks.push_back( rk );
            std::size_t off = plan.send_offsets.back();
            for ( auto& t : list )
            {
                t.buf_offset = off;
                off += t.scalar_count;
                plan.send_tasks.push_back( t );
            }
            plan.send_offsets.push_back( off );
        }

        plan.recv_offsets.push_back( 0 );
        for ( auto& [rk, list] : by_src_rank )
        {
            plan.recv_ranks.push_back( rk );
            std::size_t off = plan.recv_offsets.back();
            for ( auto& t : list )
            {
                t.buf_offset = off;
                off += t.scalar_count;
                plan.recv_tasks.push_back( t );
            }
            plan.recv_offsets.push_back( off );
        }
    }

    template <class HostView, class AdmissiblePred>
    void packTask( const PatchTask& t, const HostView& u, value_type* out,
                   AdmissiblePred&& is_admissible ) const
    {
        const int sb = t.src_gid;
        const int src_lvl = _local_levels[sb];
        const int ng = _array_ng;
        const int hw = _halo_width;
        const int ncomp = _num_comp;

        if ( t.op == PatchOp::SameCopy )
        {
            auto mapIdx = [&]( const std::size_t d, const int p )
            {
                const int bc = _shape.block_cells[d];
                int raw =
                    ( t.delta[d] == -1 ) ? ( ng + bc - hw + p ) : ( ng + p );
                if ( _periodic[d] && _level_num_blocks[src_lvl][d] == 1 )
                    raw = Impl::wrapOwnedCell( raw, ng, bc );
                return raw;
            };

            std::size_t ptr = 0;
            if constexpr ( 3 == num_space_dim )
            {
                for ( int k = t.dst_lo[2]; k < t.dst_hi[2]; ++k )
                {
                    const int sk = mapIdx( 2, k - t.dst_lo[2] );
                    for ( int j = t.dst_lo[1]; j < t.dst_hi[1]; ++j )
                    {
                        const int sj = mapIdx( 1, j - t.dst_lo[1] );
                        for ( int i = t.dst_lo[0]; i < t.dst_hi[0]; ++i )
                        {
                            const int si = mapIdx( 0, i - t.dst_lo[0] );
                            for ( int m = 0; m < ncomp; ++m )
                                out[ptr++] = u( sb, si, sj, sk, m );
                        }
                    }
                }
            }
            else
            {
                for ( int j = t.dst_lo[1]; j < t.dst_hi[1]; ++j )
                {
                    const int sj = mapIdx( 1, j - t.dst_lo[1] );
                    for ( int i = t.dst_lo[0]; i < t.dst_hi[0]; ++i )
                    {
                        const int si = mapIdx( 0, i - t.dst_lo[0] );
                        for ( int m = 0; m < ncomp; ++m )
                            out[ptr++] = u( sb, si, sj, m );
                    }
                }
            }
        }
        else if ( t.op == PatchOp::FineToCoarse )
        {
            const value_type inv_nchild =
                value_type( 1 ) /
                static_cast<value_type>( _shape.numChildren() );
            auto fineBase = [&]( const std::size_t d, const int q )
            {
                const int bc = _shape.block_cells[d];
                const int r = _shape.refine_ratio[d];
                if ( r == 2 )
                {
                    if ( t.delta[d] == -1 )
                        return ng + bc - 2 * hw + 2 * q;
                    return ng + 2 * q;
                }
                int raw =
                    ( t.delta[d] == -1 ) ? ( ng + bc - hw + q ) : ( ng + q );
                if ( _periodic[d] && _level_num_blocks[src_lvl][d] == 1 )
                    raw = Impl::wrapOwnedCell( raw, ng, bc );
                return raw;
            };

            std::size_t ptr = 0;
            std::vector<value_type> acc( ncomp );
            if constexpr ( 3 == num_space_dim )
            {
                const int rx = _shape.refine_ratio[0];
                const int ry = _shape.refine_ratio[1];
                const int rz = _shape.refine_ratio[2];
                for ( int k = t.dst_lo[2]; k < t.dst_hi[2]; ++k )
                {
                    const int fk0 = fineBase( 2, k - t.dst_lo[2] );
                    for ( int j = t.dst_lo[1]; j < t.dst_hi[1]; ++j )
                    {
                        const int fj0 = fineBase( 1, j - t.dst_lo[1] );
                        for ( int i = t.dst_lo[0]; i < t.dst_hi[0]; ++i )
                        {
                            const int fi0 = fineBase( 0, i - t.dst_lo[0] );
                            std::fill( acc.begin(), acc.end(),
                                       value_type( 0 ) );
                            for ( int oz = 0; oz < rz; ++oz )
                                for ( int oy = 0; oy < ry; ++oy )
                                    for ( int ox = 0; ox < rx; ++ox )
                                        for ( int m = 0; m < ncomp; ++m )
                                        {
                                            acc[m] += u( sb, fi0 + ox, fj0 + oy,
                                                         fk0 + oz, m );
                                        }
                            for ( int m = 0; m < ncomp; ++m )
                                out[ptr++] = acc[m] * inv_nchild;
                        }
                    }
                }
            }
            else
            {
                const int rx = _shape.refine_ratio[0];
                const int ry = _shape.refine_ratio[1];
                for ( int j = t.dst_lo[1]; j < t.dst_hi[1]; ++j )
                {
                    const int fj0 = fineBase( 1, j - t.dst_lo[1] );
                    for ( int i = t.dst_lo[0]; i < t.dst_hi[0]; ++i )
                    {
                        const int fi0 = fineBase( 0, i - t.dst_lo[0] );
                        std::fill( acc.begin(), acc.end(), value_type( 0 ) );
                        for ( int oy = 0; oy < ry; ++oy )
                            for ( int ox = 0; ox < rx; ++ox )
                                for ( int m = 0; m < ncomp; ++m )
                                    acc[m] += u( sb, fi0 + ox, fj0 + oy, m );
                        for ( int m = 0; m < ncomp; ++m )
                            out[ptr++] = acc[m] * inv_nchild;
                    }
                }
            }
        }
        else
        {
            auto mapCoarse = [&]( const std::size_t d, const int p, int& c_idx,
                                  value_type& sign )
            {
                const int bc = _shape.block_cells[d];
                const int r = _shape.refine_ratio[d];
                const int qf = ( t.delta[d] == -1 ) ? ( bc - hw + p ) : p;
                if ( r == 2 )
                {
                    c_idx = ng + t.coarse_pos[d] * ( bc / 2 ) + ( qf / 2 );
                    sign = ( qf % 2 == 0 ) ? value_type( -1 ) : value_type( 1 );
                }
                else
                {
                    int raw = ( t.delta[d] == -1 ) ? ( ng + bc - hw + p )
                                                   : ( ng + p );
                    if ( _periodic[d] && _level_num_blocks[src_lvl][d] == 1 )
                        raw = Impl::wrapOwnedCell( raw, ng, bc );
                    c_idx = raw;
                    sign = value_type( 0 );
                }
            };

            std::size_t ptr = 0;
            std::vector<value_type> uc( ncomp ), gx( ncomp ), gy( ncomp ),
                gz( ncomp ), utest( ncomp );

            if constexpr ( 3 == num_space_dim )
            {
                for ( int k = t.dst_lo[2]; k < t.dst_hi[2]; ++k )
                {
                    int ck = 0;
                    value_type sz = 0;
                    mapCoarse( 2, k - t.dst_lo[2], ck, sz );
                    for ( int j = t.dst_lo[1]; j < t.dst_hi[1]; ++j )
                    {
                        int cj = 0;
                        value_type sy = 0;
                        mapCoarse( 1, j - t.dst_lo[1], cj, sy );
                        for ( int i = t.dst_lo[0]; i < t.dst_hi[0]; ++i )
                        {
                            int ci = 0;
                            value_type sx = 0;
                            mapCoarse( 0, i - t.dst_lo[0], ci, sx );

                            for ( int m = 0; m < ncomp; ++m )
                            {
                                uc[m] = u( sb, ci, cj, ck, m );
                                gx[m] = ( _shape.refine_ratio[0] == 2 )
                                            ? Impl::adaptiveMinmod(
                                                  u( sb, ci + 1, cj, ck, m ) -
                                                      uc[m],
                                                  uc[m] - u( sb, ci - 1, cj, ck,
                                                             m ) )
                                            : value_type( 0 );
                                gy[m] = ( _shape.refine_ratio[1] == 2 )
                                            ? Impl::adaptiveMinmod(
                                                  u( sb, ci, cj + 1, ck, m ) -
                                                      uc[m],
                                                  uc[m] - u( sb, ci, cj - 1, ck,
                                                             m ) )
                                            : value_type( 0 );
                                gz[m] = ( _shape.refine_ratio[2] == 2 )
                                            ? Impl::adaptiveMinmod(
                                                  u( sb, ci, cj, ck + 1, m ) -
                                                      uc[m],
                                                  uc[m] - u( sb, ci, cj, ck - 1,
                                                             m ) )
                                            : value_type( 0 );
                            }

                            bool ok = true;
                            for ( int tz = -1; tz <= 1 && ok; tz += 2 )
                                for ( int ty = -1; ty <= 1 && ok; ty += 2 )
                                    for ( int tx = -1; tx <= 1 && ok; tx += 2 )
                                    {
                                        for ( int m = 0; m < ncomp; ++m )
                                        {
                                            utest[m] =
                                                uc[m] +
                                                value_type( 0.25 ) *
                                                    ( value_type( tx ) * gx[m] +
                                                      value_type( ty ) * gy[m] +
                                                      value_type( tz ) *
                                                          gz[m] );
                                        }
                                        if ( !is_admissible( utest.data() ) )
                                            ok = false;
                                    }

                            for ( int m = 0; m < ncomp; ++m )
                            {
                                out[ptr++] = ok ? ( uc[m] + value_type( 0.25 ) *
                                                                ( sx * gx[m] +
                                                                  sy * gy[m] +
                                                                  sz * gz[m] ) )
                                                : uc[m];
                            }
                        }
                    }
                }
            }
            else
            {
                for ( int j = t.dst_lo[1]; j < t.dst_hi[1]; ++j )
                {
                    int cj = 0;
                    value_type sy = 0;
                    mapCoarse( 1, j - t.dst_lo[1], cj, sy );
                    for ( int i = t.dst_lo[0]; i < t.dst_hi[0]; ++i )
                    {
                        int ci = 0;
                        value_type sx = 0;
                        mapCoarse( 0, i - t.dst_lo[0], ci, sx );

                        for ( int m = 0; m < ncomp; ++m )
                        {
                            uc[m] = u( sb, ci, cj, m );
                            gx[m] = ( _shape.refine_ratio[0] == 2 )
                                        ? Impl::adaptiveMinmod(
                                              u( sb, ci + 1, cj, m ) - uc[m],
                                              uc[m] - u( sb, ci - 1, cj, m ) )
                                        : value_type( 0 );
                            gy[m] = ( _shape.refine_ratio[1] == 2 )
                                        ? Impl::adaptiveMinmod(
                                              u( sb, ci, cj + 1, m ) - uc[m],
                                              uc[m] - u( sb, ci, cj - 1, m ) )
                                        : value_type( 0 );
                        }

                        bool ok = true;
                        for ( int ty = -1; ty <= 1 && ok; ty += 2 )
                            for ( int tx = -1; tx <= 1 && ok; tx += 2 )
                            {
                                for ( int m = 0; m < ncomp; ++m )
                                {
                                    utest[m] = uc[m] +
                                               value_type( 0.25 ) *
                                                   ( value_type( tx ) * gx[m] +
                                                     value_type( ty ) * gy[m] );
                                }
                                if ( !is_admissible( utest.data() ) )
                                    ok = false;
                            }

                        for ( int m = 0; m < ncomp; ++m )
                        {
                            out[ptr++] =
                                ok ? ( uc[m] + value_type( 0.25 ) *
                                                   ( sx * gx[m] + sy * gy[m] ) )
                                   : uc[m];
                        }
                    }
                }
            }
        }
    }

    template <class HostView>
    void unpackTask( const PatchTask& t, HostView& u,
                     const value_type* in ) const
    {
        const int db = t.dst_gid;
        const int ncomp = _num_comp;
        std::size_t ptr = 0;
        if constexpr ( 3 == num_space_dim )
        {
            for ( int k = t.dst_lo[2]; k < t.dst_hi[2]; ++k )
                for ( int j = t.dst_lo[1]; j < t.dst_hi[1]; ++j )
                    for ( int i = t.dst_lo[0]; i < t.dst_hi[0]; ++i )
                        for ( int m = 0; m < ncomp; ++m )
                            u( db, i, j, k, m ) = in[ptr++];
        }
        else
        {
            for ( int j = t.dst_lo[1]; j < t.dst_hi[1]; ++j )
                for ( int i = t.dst_lo[0]; i < t.dst_hi[0]; ++i )
                    for ( int m = 0; m < ncomp; ++m )
                        u( db, i, j, m ) = in[ptr++];
        }
    }

    template <class HostView, class AdmissiblePred>
    void executePlan( const RankExchangePlan& plan, HostView& u,
                      AdmissiblePred&& is_admissible, const int mpi_tag ) const
    {
        std::size_t local_total = 0;
        std::vector<std::size_t> local_off( plan.local_tasks.size() );
        for ( std::size_t idx = 0; idx < plan.local_tasks.size(); ++idx )
        {
            local_off[idx] = local_total;
            local_total += plan.local_tasks[idx].scalar_count;
        }
        std::vector<value_type> local_scratch( local_total );
        for ( std::size_t idx = 0; idx < plan.local_tasks.size(); ++idx )
        {
            packTask( plan.local_tasks[idx], u,
                      local_scratch.data() + local_off[idx], is_admissible );
        }

        const std::size_t send_total =
            plan.send_offsets.empty() ? 0 : plan.send_offsets.back();
        const std::size_t recv_total =
            plan.recv_offsets.empty() ? 0 : plan.recv_offsets.back();
        std::vector<value_type> send_buf( send_total );
        std::vector<value_type> recv_buf( recv_total );

        for ( const auto& t : plan.send_tasks )
            packTask( t, u, send_buf.data() + t.buf_offset, is_admissible );

        const MPI_Datatype mpi_type = MpiTraits<value_type>::type();
        std::vector<MPI_Request> reqs;
        reqs.reserve( plan.recv_ranks.size() + plan.send_ranks.size() );

        for ( std::size_t i = 0; i < plan.recv_ranks.size(); ++i )
        {
            const int cnt = static_cast<int>( plan.recv_offsets[i + 1] -
                                              plan.recv_offsets[i] );
            MPI_Request req;
            MPI_Irecv( recv_buf.data() + plan.recv_offsets[i], cnt, mpi_type,
                       plan.recv_ranks[i], mpi_tag, _comm, &req );
            reqs.push_back( req );
        }
        for ( std::size_t i = 0; i < plan.send_ranks.size(); ++i )
        {
            const int cnt = static_cast<int>( plan.send_offsets[i + 1] -
                                              plan.send_offsets[i] );
            MPI_Request req;
            MPI_Isend( send_buf.data() + plan.send_offsets[i], cnt, mpi_type,
                       plan.send_ranks[i], mpi_tag, _comm, &req );
            reqs.push_back( req );
        }

        for ( std::size_t idx = 0; idx < plan.local_tasks.size(); ++idx )
        {
            unpackTask( plan.local_tasks[idx], u,
                        local_scratch.data() + local_off[idx] );
        }

        if ( !reqs.empty() )
            MPI_Waitall( static_cast<int>( reqs.size() ), reqs.data(),
                         MPI_STATUSES_IGNORE );

        for ( const auto& t : plan.recv_tasks )
            unpackTask( t, u, recv_buf.data() + t.buf_offset );
    }
};

//---------------------------------------------------------------------------//
//! createHalo overload for Array<..., AdaptiveMesh, ...>.
template <class CommSpaceType = Mpi, class Pattern, class ValueType,
          class EntityType, class MeshScalar, std::size_t NumSpaceDim,
          class... Params>
auto createHalo(
    const Pattern& /*pattern*/, const int width,
    const Array<ValueType, EntityType, AdaptiveMesh<MeshScalar, NumSpaceDim>,
                Params...>& array )
{
    using array_t = Array<ValueType, EntityType,
                          AdaptiveMesh<MeshScalar, NumSpaceDim>, Params...>;
    return std::make_shared<AdaptiveHalo<array_t>>( width, array );
}

//---------------------------------------------------------------------------//
/*!
  \brief Conservative coarse-fine interface Face<Dir> flux synchronizer.

  No-op in O(1) when max_level == 0 (uniform block mode).
*/
template <class ValueType, class MeshType>
class AdaptiveFluxSync
{
    static_assert( isAdaptiveMesh<MeshType>::value,
                   "AdaptiveFluxSync requires AdaptiveMesh" );
    static constexpr std::size_t num_space_dim = MeshType::num_space_dim;

    struct FacePatchTask
    {
        int dir = 0;
        int fine_local_id = -1;
        int coarse_local_id = -1;
        int fine_rank = 0;
        int coarse_rank = 0;
        int fine_face_idx = 0;
        int coarse_face_idx = 0;
        std::array<int, num_space_dim> coarse_lo{};
        std::array<int, num_space_dim> coarse_hi{};
        std::size_t buf_offset = 0;
        std::size_t scalar_count = 0;
    };

  public:
    AdaptiveFluxSync() = default;

    AdaptiveFluxSync( const LocalGrid<MeshType>& local_grid,
                      const int num_comp )
    {
        rebuild( local_grid, num_comp );
    }

    void rebuild( const LocalGrid<MeshType>& local_grid, const int num_comp )
    {
        const auto& ggrid = local_grid.globalGrid();
        _comm = ggrid.comm();
        _comm_rank = ggrid.commRank();
        _halo_width = local_grid.haloCellWidth();
        _num_comp = num_comp;
        _shape = ggrid.shape();

        _local_tasks.clear();
        _send_tasks.clear();
        _recv_tasks.clear();
        _send_ranks.clear();
        _send_offsets.clear();
        _recv_ranks.clear();
        _recv_offsets.clear();

        if ( ggrid.maxLevel() == 0 )
            return;

        std::map<int, std::vector<FacePatchTask>> by_dst_rank;
        std::map<int, std::vector<FacePatchTask>> by_src_rank;

        const int ng = _halo_width;
        const int nglob = ggrid.numGlobalLeaves();
        for ( int c_gid = 0; c_gid < nglob; ++c_gid )
        {
            const auto& c_blk = ggrid.globalLeaf( c_gid );
            const int c_rank = ggrid.ownerRank( c_gid );

            for ( int dir = 0; dir < static_cast<int>( num_space_dim ); ++dir )
            {
                for ( int side = 0; side < 2; ++side )
                {
                    std::array<int, num_space_dim> delta{};
                    delta[dir] = ( side == 0 ) ? -1 : 1;
                    const auto nb = ggrid.queryNeighbor( c_blk, delta );
                    if ( nb.kind != AdaptiveNeighborKind::Finer )
                        continue;

                    std::array<int, num_space_dim> cmin{}, cmax{};
                    for ( std::size_t d = 0; d < num_space_dim; ++d )
                    {
                        const int r = _shape.refine_ratio[d];
                        if ( static_cast<int>( d ) == dir )
                        {
                            cmin[d] = ( side == 0 ) ? ( r - 1 ) : 0;
                            cmax[d] = cmin[d] + 1;
                        }
                        else
                        {
                            cmin[d] = 0;
                            cmax[d] = r;
                        }
                    }

                    auto registerChild =
                        [&]( const std::array<int, num_space_dim>& coff )
                    {
                        const int f_gid = ggrid.findFinerNeighborChild(
                            c_blk.level, nb.wrapped_same_coord, coff );
                        const int f_rank = ggrid.ownerRank( f_gid );
                        if ( f_rank != _comm_rank && c_rank != _comm_rank )
                            return;

                        FacePatchTask t;
                        t.dir = dir;
                        t.fine_local_id = ggrid.globalToLocal( f_gid );
                        t.coarse_local_id = ggrid.globalToLocal( c_gid );
                        t.fine_rank = f_rank;
                        t.coarse_rank = c_rank;
                        t.fine_face_idx =
                            ng +
                            ( ( side == 0 ) ? _shape.block_cells[dir] : 0 );
                        t.coarse_face_idx =
                            ng +
                            ( ( side == 0 ) ? 0 : _shape.block_cells[dir] );

                        std::size_t nfaces = 1;
                        for ( std::size_t d = 0; d < num_space_dim; ++d )
                        {
                            if ( static_cast<int>( d ) == dir )
                            {
                                t.coarse_lo[d] = t.coarse_face_idx;
                                t.coarse_hi[d] = t.coarse_face_idx + 1;
                            }
                            else
                            {
                                const int half = _shape.block_cells[d] /
                                                 _shape.refine_ratio[d];
                                t.coarse_lo[d] = ng + coff[d] * half;
                                t.coarse_hi[d] = ng + ( coff[d] + 1 ) * half;
                                nfaces *= static_cast<std::size_t>( half );
                            }
                        }
                        t.scalar_count = nfaces * _num_comp;

                        if ( f_rank == _comm_rank && c_rank == _comm_rank )
                            _local_tasks.push_back( t );
                        else if ( f_rank == _comm_rank )
                            by_dst_rank[c_rank].push_back( t );
                        else if ( c_rank == _comm_rank )
                            by_src_rank[f_rank].push_back( t );
                    };

                    if constexpr ( 3 == num_space_dim )
                    {
                        for ( int cz = cmin[2]; cz < cmax[2]; ++cz )
                            for ( int cy = cmin[1]; cy < cmax[1]; ++cy )
                                for ( int cx = cmin[0]; cx < cmax[0]; ++cx )
                                    registerChild( { cx, cy, cz } );
                    }
                    else
                    {
                        for ( int cy = cmin[1]; cy < cmax[1]; ++cy )
                            for ( int cx = cmin[0]; cx < cmax[0]; ++cx )
                                registerChild( { cx, cy } );
                    }
                }
            }
        }

        _send_offsets.push_back( 0 );
        for ( auto& [rk, list] : by_dst_rank )
        {
            _send_ranks.push_back( rk );
            std::size_t off = _send_offsets.back();
            for ( auto& t : list )
            {
                t.buf_offset = off;
                off += t.scalar_count;
                _send_tasks.push_back( t );
            }
            _send_offsets.push_back( off );
        }

        _recv_offsets.push_back( 0 );
        for ( auto& [rk, list] : by_src_rank )
        {
            _recv_ranks.push_back( rk );
            std::size_t off = _recv_offsets.back();
            for ( auto& t : list )
            {
                t.buf_offset = off;
                off += t.scalar_count;
                _recv_tasks.push_back( t );
            }
            _recv_offsets.push_back( off );
        }
    }

    template <class FaceView>
    void
    synchronize( const std::array<FaceView, num_space_dim>& face_views ) const
    {
        if ( _local_tasks.empty() && _send_tasks.empty() &&
             _recv_tasks.empty() )
        {
            return;
        }

        Kokkos::fence();
        using host_mirror_t =
            decltype( Kokkos::create_mirror_view( std::declval<FaceView>() ) );
        std::array<host_mirror_t, num_space_dim> hflux;
        for ( std::size_t d = 0; d < num_space_dim; ++d )
        {
            hflux[d] = Kokkos::create_mirror_view( face_views[d] );
            Kokkos::deep_copy( hflux[d], face_views[d] );
        }

        const std::size_t send_total =
            _send_offsets.empty() ? 0 : _send_offsets.back();
        const std::size_t recv_total =
            _recv_offsets.empty() ? 0 : _recv_offsets.back();
        std::vector<ValueType> send_buf( send_total );
        std::vector<ValueType> recv_buf( recv_total );

        for ( const auto& t : _send_tasks )
            packFineFlux( t, hflux[t.dir], send_buf.data() + t.buf_offset );

        const MPI_Datatype mpi_type = MpiTraits<ValueType>::type();
        std::vector<MPI_Request> reqs;
        reqs.reserve( _recv_ranks.size() + _send_ranks.size() );

        for ( std::size_t i = 0; i < _recv_ranks.size(); ++i )
        {
            const int cnt =
                static_cast<int>( _recv_offsets[i + 1] - _recv_offsets[i] );
            MPI_Request req;
            MPI_Irecv( recv_buf.data() + _recv_offsets[i], cnt, mpi_type,
                       _recv_ranks[i], 3500, _comm, &req );
            reqs.push_back( req );
        }
        for ( std::size_t i = 0; i < _send_ranks.size(); ++i )
        {
            const int cnt =
                static_cast<int>( _send_offsets[i + 1] - _send_offsets[i] );
            MPI_Request req;
            MPI_Isend( send_buf.data() + _send_offsets[i], cnt, mpi_type,
                       _send_ranks[i], 3500, _comm, &req );
            reqs.push_back( req );
        }

        std::vector<ValueType> tmp;
        for ( const auto& t : _local_tasks )
        {
            tmp.resize( t.scalar_count );
            packFineFlux( t, hflux[t.dir], tmp.data() );
            unpackCoarseFlux( t, hflux[t.dir], tmp.data() );
        }

        if ( !reqs.empty() )
            MPI_Waitall( static_cast<int>( reqs.size() ), reqs.data(),
                         MPI_STATUSES_IGNORE );

        for ( const auto& t : _recv_tasks )
            unpackCoarseFlux( t, hflux[t.dir], recv_buf.data() + t.buf_offset );

        for ( std::size_t d = 0; d < num_space_dim; ++d )
            Kokkos::deep_copy( face_views[d], hflux[d] );
        Kokkos::fence();
    }

  private:
    MPI_Comm _comm = MPI_COMM_NULL;
    int _comm_rank = 0;
    int _halo_width = 0;
    int _num_comp = 0;
    AdaptiveBlockShape<num_space_dim> _shape{};

    std::vector<FacePatchTask> _local_tasks;
    std::vector<FacePatchTask> _send_tasks;
    std::vector<FacePatchTask> _recv_tasks;
    std::vector<int> _send_ranks;
    std::vector<std::size_t> _send_offsets;
    std::vector<int> _recv_ranks;
    std::vector<std::size_t> _recv_offsets;

    template <class HostFaceView>
    void packFineFlux( const FacePatchTask& t, const HostFaceView& fview,
                       ValueType* out ) const
    {
        const int fb = t.fine_local_id;
        const int ng = _halo_width;
        const int ncomp = _num_comp;
        int nsub = 1;
        for ( std::size_t d = 0; d < num_space_dim; ++d )
        {
            if ( static_cast<int>( d ) != t.dir )
                nsub *= _shape.refine_ratio[d];
        }
        const ValueType inv_nsub =
            ValueType( 1 ) / static_cast<ValueType>( nsub );

        std::size_t ptr = 0;
        std::vector<ValueType> acc( ncomp );
        if constexpr ( 3 == num_space_dim )
        {
            const int rx = ( t.dir == 0 ) ? 1 : _shape.refine_ratio[0];
            const int ry = ( t.dir == 1 ) ? 1 : _shape.refine_ratio[1];
            const int rz = ( t.dir == 2 ) ? 1 : _shape.refine_ratio[2];

            for ( int k = t.coarse_lo[2]; k < t.coarse_hi[2]; ++k )
            {
                const int fk0 = ( t.dir == 2 )
                                    ? t.fine_face_idx
                                    : ( ng + ( k - t.coarse_lo[2] ) * rz );
                for ( int j = t.coarse_lo[1]; j < t.coarse_hi[1]; ++j )
                {
                    const int fj0 = ( t.dir == 1 )
                                        ? t.fine_face_idx
                                        : ( ng + ( j - t.coarse_lo[1] ) * ry );
                    for ( int i = t.coarse_lo[0]; i < t.coarse_hi[0]; ++i )
                    {
                        const int fi0 =
                            ( t.dir == 0 )
                                ? t.fine_face_idx
                                : ( ng + ( i - t.coarse_lo[0] ) * rx );
                        std::fill( acc.begin(), acc.end(), ValueType( 0 ) );
                        for ( int oz = 0; oz < rz; ++oz )
                            for ( int oy = 0; oy < ry; ++oy )
                                for ( int ox = 0; ox < rx; ++ox )
                                    for ( int m = 0; m < ncomp; ++m )
                                    {
                                        acc[m] += fview( fb, fi0 + ox, fj0 + oy,
                                                         fk0 + oz, m );
                                    }
                        for ( int m = 0; m < ncomp; ++m )
                            out[ptr++] = acc[m] * inv_nsub;
                    }
                }
            }
        }
        else
        {
            const int rx = ( t.dir == 0 ) ? 1 : _shape.refine_ratio[0];
            const int ry = ( t.dir == 1 ) ? 1 : _shape.refine_ratio[1];

            for ( int j = t.coarse_lo[1]; j < t.coarse_hi[1]; ++j )
            {
                const int fj0 = ( t.dir == 1 )
                                    ? t.fine_face_idx
                                    : ( ng + ( j - t.coarse_lo[1] ) * ry );
                for ( int i = t.coarse_lo[0]; i < t.coarse_hi[0]; ++i )
                {
                    const int fi0 = ( t.dir == 0 )
                                        ? t.fine_face_idx
                                        : ( ng + ( i - t.coarse_lo[0] ) * rx );
                    std::fill( acc.begin(), acc.end(), ValueType( 0 ) );
                    for ( int oy = 0; oy < ry; ++oy )
                        for ( int ox = 0; ox < rx; ++ox )
                            for ( int m = 0; m < ncomp; ++m )
                                acc[m] += fview( fb, fi0 + ox, fj0 + oy, m );
                    for ( int m = 0; m < ncomp; ++m )
                        out[ptr++] = acc[m] * inv_nsub;
                }
            }
        }
    }

    template <class HostFaceView>
    void unpackCoarseFlux( const FacePatchTask& t, HostFaceView& fview,
                           const ValueType* in ) const
    {
        const int cb = t.coarse_local_id;
        const int ncomp = _num_comp;
        std::size_t ptr = 0;
        if constexpr ( 3 == num_space_dim )
        {
            for ( int k = t.coarse_lo[2]; k < t.coarse_hi[2]; ++k )
                for ( int j = t.coarse_lo[1]; j < t.coarse_hi[1]; ++j )
                    for ( int i = t.coarse_lo[0]; i < t.coarse_hi[0]; ++i )
                        for ( int m = 0; m < ncomp; ++m )
                            fview( cb, i, j, k, m ) = in[ptr++];
        }
        else
        {
            for ( int j = t.coarse_lo[1]; j < t.coarse_hi[1]; ++j )
                for ( int i = t.coarse_lo[0]; i < t.coarse_hi[0]; ++i )
                    for ( int m = 0; m < ncomp; ++m )
                        fview( cb, i, j, m ) = in[ptr++];
        }
    }
};

//---------------------------------------------------------------------------//
/*!
  \brief Conservative MPI state transfer between pre- and post-adapt LocalGrids.
*/
template <class ArrayType, class AdmissiblePred>
void transferAdaptiveArrayOnRegrid(
    const LocalGrid<typename ArrayType::mesh_type>& old_local_grid,
    const ArrayType& old_array,
    const LocalGrid<typename ArrayType::mesh_type>& new_local_grid,
    ArrayType& new_array, AdmissiblePred&& is_admissible )
{
    using value_type = typename ArrayType::value_type;
    constexpr std::size_t NumDim = ArrayType::num_space_dim;

    enum class TransferKind : signed char
    {
        SameBlock = 0,
        ProlongChild = 1,
        RestrictParent = 2
    };

    struct TransferTask
    {
        TransferKind kind = TransferKind::SameBlock;
        int src_local_id = -1;
        int dst_local_id = -1;
        int src_rank = 0;
        int dst_rank = 0;
        std::array<int, NumDim> quadrant{};
        std::array<int, NumDim> dst_lo{};
        std::array<int, NumDim> dst_hi{};
        std::size_t buf_offset = 0;
        std::size_t scalar_count = 0;
    };

    const auto& old_tree = old_local_grid.globalGrid();
    const auto& new_tree = new_local_grid.globalGrid();
    MPI_Comm comm = new_tree.comm();
    const int my_rank = new_tree.commRank();
    const auto& shape = new_tree.shape();
    const int ng = old_local_grid.haloCellWidth();
    const int ncomp = old_array.layout()->dofsPerEntity();

    std::size_t full_block_cells = 1;
    std::size_t quadrant_cells = 1;
    for ( std::size_t d = 0; d < NumDim; ++d )
    {
        full_block_cells *= static_cast<std::size_t>( shape.block_cells[d] );
        quadrant_cells *= static_cast<std::size_t>( shape.block_cells[d] /
                                                    shape.refine_ratio[d] );
    }

    std::vector<TransferTask> local_tasks;
    std::map<int, std::vector<TransferTask>> by_dst_rank;
    std::map<int, std::vector<TransferTask>> by_src_rank;

    auto recordTask = [&]( TransferTask t )
    {
        if ( t.src_rank == my_rank && t.dst_rank == my_rank )
            local_tasks.push_back( t );
        else if ( t.src_rank == my_rank )
            by_dst_rank[t.dst_rank].push_back( t );
        else if ( t.dst_rank == my_rank )
            by_src_rank[t.src_rank].push_back( t );
    };

    const int nnew = new_tree.numGlobalLeaves();
    for ( int new_gid = 0; new_gid < nnew; ++new_gid )
    {
        const auto& nblk = new_tree.globalLeaf( new_gid );
        const int dst_rank = new_tree.ownerRank( new_gid );
        const int dst_lid = new_tree.globalToLocal( new_gid );

        const int same_old_gid = old_tree.findLeafGid( nblk );
        if ( same_old_gid >= 0 )
        {
            const int src_rank = old_tree.ownerRank( same_old_gid );
            if ( src_rank != my_rank && dst_rank != my_rank )
                continue;
            TransferTask t;
            t.kind = TransferKind::SameBlock;
            t.src_local_id = old_tree.globalToLocal( same_old_gid );
            t.dst_local_id = dst_lid;
            t.src_rank = src_rank;
            t.dst_rank = dst_rank;
            for ( std::size_t d = 0; d < NumDim; ++d )
            {
                t.dst_lo[d] = ng;
                t.dst_hi[d] = ng + shape.block_cells[d];
            }
            t.scalar_count = full_block_cells * ncomp;
            recordTask( t );
            continue;
        }

        if ( nblk.level > 0 )
        {
            const auto pid = new_tree.parentId( nblk );
            const int parent_old_gid = old_tree.findLeafGid( pid );
            if ( parent_old_gid >= 0 )
            {
                const int src_rank = old_tree.ownerRank( parent_old_gid );
                if ( src_rank != my_rank && dst_rank != my_rank )
                    continue;
                TransferTask t;
                t.kind = TransferKind::ProlongChild;
                t.src_local_id = old_tree.globalToLocal( parent_old_gid );
                t.dst_local_id = dst_lid;
                t.src_rank = src_rank;
                t.dst_rank = dst_rank;
                for ( std::size_t d = 0; d < NumDim; ++d )
                {
                    t.quadrant[d] = static_cast<int>( nblk.coord[d] ) %
                                    shape.refine_ratio[d];
                    t.dst_lo[d] = ng;
                    t.dst_hi[d] = ng + shape.block_cells[d];
                }
                t.scalar_count = full_block_cells * ncomp;
                recordTask( t );
                continue;
            }
        }

        const int nchild = shape.numChildren();
        for ( int c = 0; c < nchild; ++c )
        {
            const auto cid = new_tree.childId( nblk, c );
            const int child_old_gid = old_tree.findLeafGid( cid );
            if ( child_old_gid < 0 )
            {
                throw std::runtime_error(
                    "Cabana::Grid::transferAdaptiveArrayOnRegrid: >1 level "
                    "jump between octree states" );
            }
            const int src_rank = old_tree.ownerRank( child_old_gid );
            if ( src_rank != my_rank && dst_rank != my_rank )
                continue;

            TransferTask t;
            t.kind = TransferKind::RestrictParent;
            t.src_local_id = old_tree.globalToLocal( child_old_gid );
            t.dst_local_id = dst_lid;
            t.src_rank = src_rank;
            t.dst_rank = dst_rank;
            for ( std::size_t d = 0; d < NumDim; ++d )
            {
                const int r = shape.refine_ratio[d];
                const int pos = static_cast<int>( cid.coord[d] ) % r;
                const int half = shape.block_cells[d] / r;
                t.quadrant[d] = pos;
                t.dst_lo[d] = ng + pos * half;
                t.dst_hi[d] = ng + ( pos + 1 ) * half;
            }
            t.scalar_count = quadrant_cells * ncomp;
            recordTask( t );
        }
    }

    std::vector<int> send_ranks, recv_ranks;
    std::vector<std::size_t> send_offsets = { 0 }, recv_offsets = { 0 };
    std::vector<TransferTask> send_tasks, recv_tasks;

    for ( auto& [rk, list] : by_dst_rank )
    {
        send_ranks.push_back( rk );
        std::size_t off = send_offsets.back();
        for ( auto& t : list )
        {
            t.buf_offset = off;
            off += t.scalar_count;
            send_tasks.push_back( t );
        }
        send_offsets.push_back( off );
    }
    for ( auto& [rk, list] : by_src_rank )
    {
        recv_ranks.push_back( rk );
        std::size_t off = recv_offsets.back();
        for ( auto& t : list )
        {
            t.buf_offset = off;
            off += t.scalar_count;
            recv_tasks.push_back( t );
        }
        recv_offsets.push_back( off );
    }

    auto old_dev = old_array.view();
    auto new_dev = new_array.view();
    auto u_old =
        Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(), old_dev );
    auto u_new = Kokkos::create_mirror_view( new_dev );

    const value_type inv_nchild =
        value_type( 1 ) / static_cast<value_type>( shape.numChildren() );

    auto packTransfer = [&]( const TransferTask& t, value_type* out )
    {
        const int sb = t.src_local_id;
        std::size_t ptr = 0;

        if ( t.kind == TransferKind::SameBlock )
        {
            if constexpr ( 3 == NumDim )
            {
                for ( int k = ng; k < ng + shape.block_cells[2]; ++k )
                    for ( int j = ng; j < ng + shape.block_cells[1]; ++j )
                        for ( int i = ng; i < ng + shape.block_cells[0]; ++i )
                            for ( int m = 0; m < ncomp; ++m )
                                out[ptr++] = u_old( sb, i, j, k, m );
            }
            else
            {
                for ( int j = ng; j < ng + shape.block_cells[1]; ++j )
                    for ( int i = ng; i < ng + shape.block_cells[0]; ++i )
                        for ( int m = 0; m < ncomp; ++m )
                            out[ptr++] = u_old( sb, i, j, m );
            }
        }
        else if ( t.kind == TransferKind::RestrictParent )
        {
            std::vector<value_type> acc( ncomp );
            if constexpr ( 3 == NumDim )
            {
                const int rx = shape.refine_ratio[0];
                const int ry = shape.refine_ratio[1];
                const int rz = shape.refine_ratio[2];
                const int nz = shape.block_cells[2] / rz;
                const int ny = shape.block_cells[1] / ry;
                const int nx = shape.block_cells[0] / rx;
                for ( int kz = 0; kz < nz; ++kz )
                    for ( int jy = 0; jy < ny; ++jy )
                        for ( int ix = 0; ix < nx; ++ix )
                        {
                            std::fill( acc.begin(), acc.end(),
                                       value_type( 0 ) );
                            for ( int oz = 0; oz < rz; ++oz )
                                for ( int oy = 0; oy < ry; ++oy )
                                    for ( int ox = 0; ox < rx; ++ox )
                                        for ( int m = 0; m < ncomp; ++m )
                                        {
                                            acc[m] +=
                                                u_old( sb, ng + rx * ix + ox,
                                                       ng + ry * jy + oy,
                                                       ng + rz * kz + oz, m );
                                        }
                            for ( int m = 0; m < ncomp; ++m )
                                out[ptr++] = acc[m] * inv_nchild;
                        }
            }
            else
            {
                const int rx = shape.refine_ratio[0];
                const int ry = shape.refine_ratio[1];
                const int ny = shape.block_cells[1] / ry;
                const int nx = shape.block_cells[0] / rx;
                for ( int jy = 0; jy < ny; ++jy )
                    for ( int ix = 0; ix < nx; ++ix )
                    {
                        std::fill( acc.begin(), acc.end(), value_type( 0 ) );
                        for ( int oy = 0; oy < ry; ++oy )
                            for ( int ox = 0; ox < rx; ++ox )
                                for ( int m = 0; m < ncomp; ++m )
                                {
                                    acc[m] += u_old( sb, ng + rx * ix + ox,
                                                     ng + ry * jy + oy, m );
                                }
                        for ( int m = 0; m < ncomp; ++m )
                            out[ptr++] = acc[m] * inv_nchild;
                    }
            }
        }
        else
        {
            auto mapAxis = [&]( const std::size_t d, const int qf, int& c_idx,
                                value_type& sign )
            {
                const int bc = shape.block_cells[d];
                if ( shape.refine_ratio[d] == 2 )
                {
                    c_idx = ng + t.quadrant[d] * ( bc / 2 ) + ( qf / 2 );
                    sign = ( qf % 2 == 0 ) ? value_type( -1 ) : value_type( 1 );
                }
                else
                {
                    c_idx = ng + qf;
                    sign = value_type( 0 );
                }
            };

            std::vector<value_type> uc( ncomp ), gx( ncomp ), gy( ncomp ),
                gz( ncomp ), utest( ncomp );
            if constexpr ( 3 == NumDim )
            {
                for ( int qz = 0; qz < shape.block_cells[2]; ++qz )
                {
                    int ck = 0;
                    value_type sz = 0;
                    mapAxis( 2, qz, ck, sz );
                    for ( int qy = 0; qy < shape.block_cells[1]; ++qy )
                    {
                        int cj = 0;
                        value_type sy = 0;
                        mapAxis( 1, qy, cj, sy );
                        for ( int qx = 0; qx < shape.block_cells[0]; ++qx )
                        {
                            int ci = 0;
                            value_type sx = 0;
                            mapAxis( 0, qx, ci, sx );

                            for ( int m = 0; m < ncomp; ++m )
                            {
                                uc[m] = u_old( sb, ci, cj, ck, m );
                                gx[m] =
                                    ( shape.refine_ratio[0] == 2 )
                                        ? Impl::adaptiveMinmod(
                                              u_old( sb, ci + 1, cj, ck, m ) -
                                                  uc[m],
                                              uc[m] - u_old( sb, ci - 1, cj, ck,
                                                             m ) )
                                        : value_type( 0 );
                                gy[m] =
                                    ( shape.refine_ratio[1] == 2 )
                                        ? Impl::adaptiveMinmod(
                                              u_old( sb, ci, cj + 1, ck, m ) -
                                                  uc[m],
                                              uc[m] - u_old( sb, ci, cj - 1, ck,
                                                             m ) )
                                        : value_type( 0 );
                                gz[m] =
                                    ( shape.refine_ratio[2] == 2 )
                                        ? Impl::adaptiveMinmod(
                                              u_old( sb, ci, cj, ck + 1, m ) -
                                                  uc[m],
                                              uc[m] - u_old( sb, ci, cj, ck - 1,
                                                             m ) )
                                        : value_type( 0 );
                            }

                            bool ok = true;
                            for ( int tz = -1; tz <= 1 && ok; tz += 2 )
                                for ( int ty = -1; ty <= 1 && ok; ty += 2 )
                                    for ( int tx = -1; tx <= 1 && ok; tx += 2 )
                                    {
                                        for ( int m = 0; m < ncomp; ++m )
                                        {
                                            utest[m] =
                                                uc[m] +
                                                value_type( 0.25 ) *
                                                    ( value_type( tx ) * gx[m] +
                                                      value_type( ty ) * gy[m] +
                                                      value_type( tz ) *
                                                          gz[m] );
                                        }
                                        if ( !is_admissible( utest.data() ) )
                                            ok = false;
                                    }

                            for ( int m = 0; m < ncomp; ++m )
                            {
                                out[ptr++] = ok ? ( uc[m] + value_type( 0.25 ) *
                                                                ( sx * gx[m] +
                                                                  sy * gy[m] +
                                                                  sz * gz[m] ) )
                                                : uc[m];
                            }
                        }
                    }
                }
            }
            else
            {
                for ( int qy = 0; qy < shape.block_cells[1]; ++qy )
                {
                    int cj = 0;
                    value_type sy = 0;
                    mapAxis( 1, qy, cj, sy );
                    for ( int qx = 0; qx < shape.block_cells[0]; ++qx )
                    {
                        int ci = 0;
                        value_type sx = 0;
                        mapAxis( 0, qx, ci, sx );

                        for ( int m = 0; m < ncomp; ++m )
                        {
                            uc[m] = u_old( sb, ci, cj, m );
                            gx[m] =
                                ( shape.refine_ratio[0] == 2 )
                                    ? Impl::adaptiveMinmod(
                                          u_old( sb, ci + 1, cj, m ) - uc[m],
                                          uc[m] - u_old( sb, ci - 1, cj, m ) )
                                    : value_type( 0 );
                            gy[m] =
                                ( shape.refine_ratio[1] == 2 )
                                    ? Impl::adaptiveMinmod(
                                          u_old( sb, ci, cj + 1, m ) - uc[m],
                                          uc[m] - u_old( sb, ci, cj - 1, m ) )
                                    : value_type( 0 );
                        }

                        bool ok = true;
                        for ( int ty = -1; ty <= 1 && ok; ty += 2 )
                            for ( int tx = -1; tx <= 1 && ok; tx += 2 )
                            {
                                for ( int m = 0; m < ncomp; ++m )
                                {
                                    utest[m] = uc[m] +
                                               value_type( 0.25 ) *
                                                   ( value_type( tx ) * gx[m] +
                                                     value_type( ty ) * gy[m] );
                                }
                                if ( !is_admissible( utest.data() ) )
                                    ok = false;
                            }

                        for ( int m = 0; m < ncomp; ++m )
                        {
                            out[ptr++] =
                                ok ? ( uc[m] + value_type( 0.25 ) *
                                                   ( sx * gx[m] + sy * gy[m] ) )
                                   : uc[m];
                        }
                    }
                }
            }
        }
    };

    auto unpackTransfer = [&]( const TransferTask& t, const value_type* in )
    {
        const int db = t.dst_local_id;
        std::size_t ptr = 0;
        if constexpr ( 3 == NumDim )
        {
            for ( int k = t.dst_lo[2]; k < t.dst_hi[2]; ++k )
                for ( int j = t.dst_lo[1]; j < t.dst_hi[1]; ++j )
                    for ( int i = t.dst_lo[0]; i < t.dst_hi[0]; ++i )
                        for ( int m = 0; m < ncomp; ++m )
                            u_new( db, i, j, k, m ) = in[ptr++];
        }
        else
        {
            for ( int j = t.dst_lo[1]; j < t.dst_hi[1]; ++j )
                for ( int i = t.dst_lo[0]; i < t.dst_hi[0]; ++i )
                    for ( int m = 0; m < ncomp; ++m )
                        u_new( db, i, j, m ) = in[ptr++];
        }
    };

    std::vector<value_type> send_buf( send_offsets.back() );
    std::vector<value_type> recv_buf( recv_offsets.back() );
    for ( const auto& t : send_tasks )
        packTransfer( t, send_buf.data() + t.buf_offset );

    const MPI_Datatype mpi_type = MpiTraits<value_type>::type();
    std::vector<MPI_Request> reqs;
    reqs.reserve( recv_ranks.size() + send_ranks.size() );

    for ( std::size_t i = 0; i < recv_ranks.size(); ++i )
    {
        const int cnt =
            static_cast<int>( recv_offsets[i + 1] - recv_offsets[i] );
        MPI_Request req;
        MPI_Irecv( recv_buf.data() + recv_offsets[i], cnt, mpi_type,
                   recv_ranks[i], 3800, comm, &req );
        reqs.push_back( req );
    }
    for ( std::size_t i = 0; i < send_ranks.size(); ++i )
    {
        const int cnt =
            static_cast<int>( send_offsets[i + 1] - send_offsets[i] );
        MPI_Request req;
        MPI_Isend( send_buf.data() + send_offsets[i], cnt, mpi_type,
                   send_ranks[i], 3800, comm, &req );
        reqs.push_back( req );
    }

    std::vector<value_type> tmp;
    for ( const auto& t : local_tasks )
    {
        tmp.resize( t.scalar_count );
        packTransfer( t, tmp.data() );
        unpackTransfer( t, tmp.data() );
    }

    if ( !reqs.empty() )
        MPI_Waitall( static_cast<int>( reqs.size() ), reqs.data(),
                     MPI_STATUSES_IGNORE );

    for ( const auto& t : recv_tasks )
        unpackTransfer( t, recv_buf.data() + t.buf_offset );

    Kokkos::deep_copy( new_dev, u_new );
    Kokkos::fence();
}

} // namespace Grid
} // namespace Cabana

#endif // end CABANA_GRID_ADAPTIVEHALO_HPP

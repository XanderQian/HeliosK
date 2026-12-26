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
#include <functional>
#include <map>
#include <memory>
#include <stdexcept>
#include <tuple>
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

KOKKOS_INLINE_FUNCTION int wrapOwnedCell( const int raw_idx, const int ng,
                                          const int width ) noexcept
{
    const int rel = ( ( raw_idx - ng ) % width + width ) % width;
    return ng + rel;
}

//---------------------------------------------------------------------------//
// Device-side halo execution machinery. The host-built PatchTask plans are
// mirrored into flat device-resident tables once per regrid; pack/unpack
// kernels then execute the full exchange without any host roundtrip.

//! Geometry shared by blocks with the same neighbor and refinement pattern.
struct HaloPatchShape
{
    int op = 0; //!< 0 = SameCopy, 1 = FineToCoarse, 2 = CoarseToFine
    int delta[3] = { 0, 0, 0 };
    int dst_lo[3] = { 0, 0, 0 };
    int dst_hi[3] = { 0, 0, 0 };
    int coarse_pos[3] = { 0, 0, 0 };
    int ncells = 0;
};

struct HaloBlocks
{
    int src;
    int dst;
    long offset; //!< scalar offset in the original per-peer MPI message
};

//! Compile-time cap on components per cell for register-resident temporaries.
#ifndef CABANA_GRID_ADAPTIVE_MAX_COMPONENTS
#define CABANA_GRID_ADAPTIVE_MAX_COMPONENTS 8
#endif
inline constexpr int device_halo_max_comp = CABANA_GRID_ADAPTIVE_MAX_COMPONENTS;
static_assert( device_halo_max_comp > 0 );

//! An axial face and its adjacent cell use the same annular weights.
//! The child-centre radii are r +/- dr/2 in fine-cell units.
//! A negative origin selects the original Cartesian average.
template <class Scalar>
KOKKOS_INLINE_FUNCTION Scalar radialWeight( int origin, int fine, int child,
                                            int ratio ) noexcept
{
    if ( origin < 0 || ratio == 1 )
        return Scalar( 1 );
    return Scalar( 1 ) + ( child == 0 ? Scalar( -0.5 ) : Scalar( 0.5 ) ) /
                             ( origin + fine + 1 );
}

//! Subtract the weighted mean offset from both minmod child slopes.
//! This keeps the parent's integral unchanged even next to the axis.
template <class Scalar>
KOKKOS_INLINE_FUNCTION Scalar radialShift( int origin, int coarse ) noexcept
{
    return origin < 0
               ? Scalar( 0 )
               : Scalar( 0.25 ) / ( Scalar( origin + coarse ) + Scalar( 0.5 ) );
}

struct HaloLocation
{
    int level;
    int radial_origin; //!< First global radial cell, or -1 on Cartesian grids.
};

//! Geometry/context constants shared by all pack/unpack device kernels.
struct DeviceHaloCtx
{
    int ng = 0;    //!< array halo width of the view (ghosted lower bound)
    int hw = 0;    //!< active halo width of the exchange
    int ncomp = 0; //!< components per cell
    int nchild = 1;
    int bc[3] = { 0, 0, 0 }; //!< block cells per dim
    int rr[3] = { 0, 0, 0 }; //!< refine ratio per dim
    int periodic[3] = { 0, 0, 0 };
    //! numBlocks per level per dim, layout [level * 3 + d], max_level <= 16.
    int level_nb[17 * 3] = {};
};

//! A strip covers one or more cells on a power-of-two group of blocks.
//! For LayoutLeft, consecutive lanes access the same cell of adjacent blocks.
struct HaloStrip
{
    int shape;
    int first_block;
    int first_cell;
    int block_shift;
};

template <class Space>
struct DevicePatches
{
    static constexpr int group_size = 32;
    Kokkos::View<HaloPatchShape*, Space> shapes;
    Kokkos::View<HaloBlocks*, Space> blocks;
    Kokkos::View<HaloStrip*, Space> strips;

    long lanes() const
    {
        return static_cast<long>( strips.extent( 0 ) ) * group_size;
    }

    KOKKOS_INLINE_FUNCTION const HaloPatchShape&
    patch( const long w, int& block, int& cell ) const
    {
        const HaloStrip strip = strips( w / group_size );
        const int lane = w % group_size;
        block =
            strip.first_block + ( lane & ( ( 1 << strip.block_shift ) - 1 ) );
        cell = strip.first_cell + ( lane >> strip.block_shift );
        return shapes( strip.shape );
    }
};

//! Device-resident mirror of one RankExchangePlan plus persistent buffers.
template <class Scalar, class MemorySpace>
struct DevicePlan
{
    DevicePatches<MemorySpace> local, send, recv;
    Kokkos::View<Scalar*, MemorySpace> send_buf, recv_buf;
    std::size_t send_scalars = 0;
    std::size_t recv_scalars = 0;
};

//! Trivially-true admissibility predicate, device-callable by construction.
template <class Scalar>
struct AlwaysAdmissible
{
    KOKKOS_INLINE_FUNCTION bool operator()( const Scalar* ) const noexcept
    {
        return true;
    }
};

//! Locate the task owning flattened work item w: largest t with
//! cell_offset <= w. Hand-written binary search, no std:: in device code.
template <class TaskView>
KOKKOS_INLINE_FUNCTION int
deviceFindTask( const TaskView& tasks, const int ntasks, const long w ) noexcept
{
    int lo = 0;
    int hi = ntasks - 1;
    while ( lo < hi )
    {
        const int mid = ( lo + hi + 1 ) / 2;
        if ( tasks( mid ).cell_offset <= w )
            lo = mid;
        else
            hi = mid - 1;
    }
    return lo;
}

//---------------------------------------------------------------------------//
//! Pack a single cell at a refinement transition.
//! 1 = FineToCoarse restriction, 2 = CoarseToFine minmod-limited prolongation
//! with admissibility-driven piecewise-constant fallback. One thread handles
//! all components of the cell in registers (admissibility needs all of them).
template <std::size_t NSD, class Scalar, class UView, class LevelsView,
          class Pred>
KOKKOS_INLINE_FUNCTION void
devicePackCell( const Impl::HaloPatchShape& t, const int sb, const int i,
                const int j, const int k, const Impl::DeviceHaloCtx& ctx,
                const LevelsView& levels, const UView& u, Scalar* out,
                const Pred& is_admissible ) noexcept
{
    const int ng = ctx.ng;
    const int hw = ctx.hw;
    const int ncomp = ctx.ncomp;
    const int src_lvl = levels( sb ).level;

    if ( t.op == 1 ) // FineToCoarse restriction
    {
        const Scalar inv_nchild =
            Scalar( 1 ) / static_cast<Scalar>( ctx.nchild );
        int f0[3];
        for ( std::size_t d = 0; d < 3; ++d )
        {
            if ( d >= NSD )
            {
                f0[d] = 0;
                continue;
            }
            const int q = ( d == 0 ? i : ( d == 1 ? j : k ) ) - t.dst_lo[d];
            const int bc = ctx.bc[d];
            if ( ctx.rr[d] == 2 )
            {
                f0[d] = ( t.delta[d] == -1 ) ? ( ng + bc - 2 * hw + 2 * q )
                                             : ( ng + 2 * q );
            }
            else
            {
                int raw =
                    ( t.delta[d] == -1 ) ? ( ng + bc - hw + q ) : ( ng + q );
                if ( ctx.periodic[d] && ctx.level_nb[src_lvl * 3 + d] == 1 )
                    raw = Impl::wrapOwnedCell( raw, ng, bc );
                f0[d] = raw;
            }
        }
        Scalar acc[device_halo_max_comp];
        for ( int m = 0; m < ncomp; ++m )
            acc[m] = Scalar( 0 );
        if constexpr ( NSD == 3 )
        {
            for ( int oz = 0; oz < ctx.rr[2]; ++oz )
                for ( int oy = 0; oy < ctx.rr[1]; ++oy )
                    for ( int ox = 0; ox < ctx.rr[0]; ++ox )
                        for ( int m = 0; m < ncomp; ++m )
                            acc[m] +=
                                u( sb, f0[0] + ox, f0[1] + oy, f0[2] + oz, m );
        }
        else
        {
            for ( int oy = 0; oy < ctx.rr[1]; ++oy )
                for ( int ox = 0; ox < ctx.rr[0]; ++ox )
                    for ( int m = 0; m < ncomp; ++m )
                        acc[m] +=
                            radialWeight<Scalar>( levels( sb ).radial_origin,
                                                  f0[1] - ng, oy, ctx.rr[1] ) *
                            u( sb, f0[0] + ox, f0[1] + oy, m );
        }
        for ( int m = 0; m < ncomp; ++m )
            out[m] = acc[m] * inv_nchild;
        return;
    }

    // CoarseToFine: minmod-limited linear prolongation with fallback.
    int c[3];
    Scalar sign[3];
    for ( std::size_t d = 0; d < 3; ++d )
    {
        if ( d >= NSD )
        {
            c[d] = 0;
            sign[d] = Scalar( 0 );
            continue;
        }
        const int p = ( d == 0 ? i : ( d == 1 ? j : k ) ) - t.dst_lo[d];
        const int bc = ctx.bc[d];
        const int qf = ( t.delta[d] == -1 ) ? ( bc - hw + p ) : p;
        if ( ctx.rr[d] == 2 )
        {
            c[d] = ng + t.coarse_pos[d] * ( bc / 2 ) + ( qf / 2 );
            sign[d] = ( qf % 2 == 0 ) ? Scalar( -1 ) : Scalar( 1 );
        }
        else
        {
            int raw = ( t.delta[d] == -1 ) ? ( ng + bc - hw + p ) : ( ng + p );
            if ( ctx.periodic[d] && ctx.level_nb[src_lvl * 3 + d] == 1 )
                raw = Impl::wrapOwnedCell( raw, ng, bc );
            c[d] = raw;
            sign[d] = Scalar( 0 );
        }
    }

    // Use the same optional geometric child rule as regrid transfer. The
    // source level (including corners and physical ghosts) has already been
    // filled before this coarse-to-fine pass. Output is relative to the
    // destination cell, not the start of the exchange.
    if constexpr ( requires { is_admissible.prolong( u, sb, c, sign, out ); } )
    {
        if ( is_admissible.prolong( u, sb, c, sign, out ) )
            return;
    }

    Scalar uc[device_halo_max_comp];
    Scalar gx[device_halo_max_comp];
    Scalar gy[device_halo_max_comp];
    Scalar gz[device_halo_max_comp];
    Scalar utest[device_halo_max_comp];

    if constexpr ( NSD == 3 )
    {
        for ( int m = 0; m < ncomp; ++m )
        {
            uc[m] = u( sb, c[0], c[1], c[2], m );
            gx[m] = ( ctx.rr[0] == 2 )
                        ? Impl::adaptiveMinmod(
                              u( sb, c[0] + 1, c[1], c[2], m ) - uc[m],
                              uc[m] - u( sb, c[0] - 1, c[1], c[2], m ) )
                        : Scalar( 0 );
            gy[m] = ( ctx.rr[1] == 2 )
                        ? Impl::adaptiveMinmod(
                              u( sb, c[0], c[1] + 1, c[2], m ) - uc[m],
                              uc[m] - u( sb, c[0], c[1] - 1, c[2], m ) )
                        : Scalar( 0 );
            gz[m] = ( ctx.rr[2] == 2 )
                        ? Impl::adaptiveMinmod(
                              u( sb, c[0], c[1], c[2] + 1, m ) - uc[m],
                              uc[m] - u( sb, c[0], c[1], c[2] - 1, m ) )
                        : Scalar( 0 );
        }

        bool ok = true;
        for ( int tz = -1; tz <= 1 && ok; tz += 2 )
            for ( int ty = -1; ty <= 1 && ok; ty += 2 )
                for ( int tx = -1; tx <= 1 && ok; tx += 2 )
                {
                    for ( int m = 0; m < ncomp; ++m )
                        utest[m] =
                            uc[m] + Scalar( 0.25 ) * ( Scalar( tx ) * gx[m] +
                                                       Scalar( ty ) * gy[m] +
                                                       Scalar( tz ) * gz[m] );
                    if ( !is_admissible( utest ) )
                        ok = false;
                }

        for ( int m = 0; m < ncomp; ++m )
            out[m] = ok ? ( uc[m] + Scalar( 0.25 ) *
                                        ( sign[0] * gx[m] + sign[1] * gy[m] +
                                          sign[2] * gz[m] ) )
                        : uc[m];
    }
    else
    {
        for ( int m = 0; m < ncomp; ++m )
        {
            uc[m] = u( sb, c[0], c[1], m );
            gx[m] =
                ( ctx.rr[0] == 2 )
                    ? Impl::adaptiveMinmod( u( sb, c[0] + 1, c[1], m ) - uc[m],
                                            uc[m] - u( sb, c[0] - 1, c[1], m ) )
                    : Scalar( 0 );
            gy[m] =
                ( ctx.rr[1] == 2 )
                    ? Impl::adaptiveMinmod( u( sb, c[0], c[1] + 1, m ) - uc[m],
                                            uc[m] - u( sb, c[0], c[1] - 1, m ) )
                    : Scalar( 0 );
            gz[m] = Scalar( 0 );
        }

        const Scalar shift =
            radialShift<Scalar>( levels( sb ).radial_origin, c[1] - ng );
        sign[1] -= shift;
        bool ok = true;
        for ( int ty = -1; ty <= 1 && ok; ty += 2 )
            for ( int tx = -1; tx <= 1 && ok; tx += 2 )
            {
                for ( int m = 0; m < ncomp; ++m )
                    utest[m] = uc[m] + Scalar( 0.25 ) *
                                           ( Scalar( tx ) * gx[m] +
                                             ( Scalar( ty ) - shift ) * gy[m] );
                if ( !is_admissible( utest ) )
                    ok = false;
            }

        for ( int m = 0; m < ncomp; ++m )
            out[m] = ok ? ( uc[m] + Scalar( 0.25 ) *
                                        ( sign[0] * gx[m] + sign[1] * gy[m] ) )
                        : uc[m];
    }
}

//---------------------------------------------------------------------------//
//! Flattened pack kernel: one thread per (task, cell), comp loop inside.
//! Pack for a remote rank or write the local ghost cell directly. The
//! first pass reads only owned cells. Prolongation reads a completed coarser
//! level, so no two tasks in a pass depend on one another's output.
template <bool Local, std::size_t NSD, class Scalar, class UView,
          class LevelsView, class Pred>
struct DevicePackFunctor
{
    DevicePatches<typename UView::memory_space> patches;
    DeviceHaloCtx ctx;
    LevelsView levels;
    UView u;
    Scalar* send;
    Pred is_admissible;

    KOKKOS_INLINE_FUNCTION void operator()( const long w ) const
    {
        int block, cell;
        const auto& t = patches.patch( w, block, cell );
        if ( cell >= t.ncells )
            return;
        const auto& pair = patches.blocks( block );
        const int nx = t.dst_hi[0] - t.dst_lo[0];
        const int ny = t.dst_hi[1] - t.dst_lo[1];
        const int i = t.dst_lo[0] + cell % nx;
        const int j = t.dst_lo[1] + cell / nx % ny;
        const int k = NSD == 3 ? t.dst_lo[2] + cell / nx / ny : 0;
        if ( t.op == 0 )
        {
            // Same-level neighbors differ by one block length. Only a thin
            // periodic axis needs wrapping when the stencil spans it twice.
            int src[3] = { i, j, k };
            for ( std::size_t d = 0; d < NSD; ++d )
            {
                src[d] -= t.delta[d] * ctx.bc[d];
                if ( ctx.bc[d] < ctx.hw && ctx.periodic[d] &&
                     ctx.level_nb[levels( pair.src ).level * 3 + d] == 1 )
                    src[d] = wrapOwnedCell( src[d], ctx.ng, ctx.bc[d] );
            }
            for ( int m = 0; m < ctx.ncomp; ++m )
            {
                Scalar value;
                if constexpr ( NSD == 3 )
                    value = u( pair.src, src[0], src[1], src[2], m );
                else
                    value = u( pair.src, src[0], src[1], m );
                if constexpr ( Local )
                {
                    if constexpr ( NSD == 3 )
                        u( pair.dst, i, j, k, m ) = value;
                    else
                        u( pair.dst, i, j, m ) = value;
                }
                else
                    send[pair.offset + static_cast<long>( cell ) * ctx.ncomp +
                         m] = value;
            }
            return;
        }
        if constexpr ( Local )
        {
            Scalar value[device_halo_max_comp];
            devicePackCell<NSD, Scalar>( t, pair.src, i, j, k, ctx, levels, u,
                                         value, is_admissible );
            for ( int m = 0; m < ctx.ncomp; ++m )
            {
                if constexpr ( NSD == 3 )
                    u( pair.dst, i, j, k, m ) = value[m];
                else
                    u( pair.dst, i, j, m ) = value[m];
            }
        }
        else
            devicePackCell<NSD, Scalar>(
                t, pair.src, i, j, k, ctx, levels, u,
                send + pair.offset + static_cast<long>( cell ) * ctx.ncomp,
                is_admissible );
    }
};

template <std::size_t NSD, class Scalar, class UView>
struct DeviceUnpackFunctor
{
    DevicePatches<typename UView::memory_space> patches;
    int ncomp;
    UView u;
    const Scalar* in;

    KOKKOS_INLINE_FUNCTION void operator()( const long w ) const
    {
        int block, cell;
        const auto& t = patches.patch( w, block, cell );
        if ( cell >= t.ncells )
            return;
        const auto& pair = patches.blocks( block );
        const int nx = t.dst_hi[0] - t.dst_lo[0];
        const int ny = t.dst_hi[1] - t.dst_lo[1];
        const int i = t.dst_lo[0] + cell % nx;
        const int j = t.dst_lo[1] + cell / nx % ny;
        const int k = NSD == 3 ? t.dst_lo[2] + cell / nx / ny : 0;
        const long base = pair.offset + static_cast<long>( cell ) * ncomp;
        for ( int m = 0; m < ncomp; ++m )
        {
            if constexpr ( NSD == 3 )
                u( pair.dst, i, j, k, m ) = in[base + m];
            else
                u( pair.dst, i, j, m ) = in[base + m];
        }
    }
};

//! True when device memory may be handed directly to MPI.
template <class MemorySpace>
inline bool mpiDeviceDirect()
{
    if constexpr ( Kokkos::SpaceAccessibility<Kokkos::HostSpace,
                                              MemorySpace>::accessible )
    {
        return true;
    }
    else
    {
#if defined( MPIX_CUDA_AWARE_SUPPORT )
        return MPIX_Query_cuda_support() != 0;
#else
        return true; // UCX-based CUDA-aware OpenMPI is a documented runtime
                     // requirement for CUDA builds
#endif
    }
}

//! Decode flattened work offset c inside a [lo, hi) integer box.
template <std::size_t NSD>
KOKKOS_INLINE_FUNCTION void
deviceDecodeBoxCoord( const int lo[3], const int hi[3], long c, int& i, int& j,
                      int& k ) noexcept
{
    const int nx = hi[0] - lo[0];
    const int ny = hi[1] - lo[1];
    i = lo[0] + static_cast<int>( c % nx );
    c /= nx;
    j = lo[1] + static_cast<int>( c % ny );
    c /= ny;
    k = ( NSD == 3 ) ? ( lo[2] + static_cast<int>( c ) ) : 0;
}

//! Device-compatible coarse-fine face flux averaging descriptor.
struct DeviceFacePatchTask
{
    int dir = 0;
    int fine_local_id = -1;
    int coarse_local_id = -1;
    int fine_face_idx = 0;
    int radial_origin = -1;
    int coarse_lo[3] = { 0, 0, 0 };
    int coarse_hi[3] = { 0, 0, 0 };
    long data_offset = 0; //!< scalar offset into target value array
    long cell_offset = 0; //!< prefix offset in face units for work mapping
};

//! Average fine fluxes onto local coarse faces or into MPI messages.
//! Each interface has one coarse writer, and a fine source cannot also be
//! a coarse destination on the same oriented face.
template <std::size_t NSD, class Scalar, class TaskView, class FaceView>
struct DeviceFluxPackFunctor
{
    TaskView tasks;
    Kokkos::View<int*, typename TaskView::memory_space> face_patches;
    int ng = 0;
    int ncomp = 0;
    int rr[3] = { 1, 1, 1 };
    Kokkos::Array<FaceView, NSD> fviews;
    Scalar* send_out = nullptr;
    int num_local = 0;
    int axis = -1;

    KOKKOS_INLINE_FUNCTION void operator()( const long w ) const
    {
        const int ti = face_patches( w );
        const DeviceFacePatchTask& t = tasks( ti );
        const long base = t.data_offset + ( w - t.cell_offset ) * ncomp;
        if ( axis >= 0 && t.dir != axis )
        {
            // A split sweep only defines one directional flux. Preserve
            // MPI message offsets without reading any other direction.
            if ( ti >= num_local )
                for ( int m = 0; m < ncomp; ++m )
                    send_out[base + m] = Scalar( 0 );
            return;
        }
        int i = 0;
        int j = 0;
        int k = 0;
        deviceDecodeBoxCoord<NSD>( t.coarse_lo, t.coarse_hi, w - t.cell_offset,
                                   i, j, k );

        const int rx = ( t.dir == 0 ) ? 1 : rr[0];
        const int ry = ( t.dir == 1 ) ? 1 : rr[1];
        const int rz = ( NSD == 3 ) ? ( ( t.dir == 2 ) ? 1 : rr[2] ) : 1;

        const int fi0 = ( t.dir == 0 ) ? t.fine_face_idx
                                       : ( ng + ( i - t.coarse_lo[0] ) * rx );
        const int fj0 = ( t.dir == 1 ) ? t.fine_face_idx
                                       : ( ng + ( j - t.coarse_lo[1] ) * ry );
        const int fk0 =
            ( NSD == 3 )
                ? ( ( t.dir == 2 ) ? t.fine_face_idx
                                   : ( ng + ( k - t.coarse_lo[2] ) * rz ) )
                : 0;

        const int nsub = rx * ry * rz;
        const Scalar inv_nsub = Scalar( 1 ) / static_cast<Scalar>( nsub );

        const FaceView& fv = fviews[t.dir];
        const int fb = t.fine_local_id;
        // One scalar accumulation per component avoids the halo state's
        // register-array cap. Face fluxes may include extra capillary fields.
        for ( int m = 0; m < ncomp; ++m )
        {
            Scalar acc = Scalar( 0 );
            if constexpr ( NSD == 3 )
            {
                for ( int oz = 0; oz < rz; ++oz )
                    for ( int oy = 0; oy < ry; ++oy )
                        for ( int ox = 0; ox < rx; ++ox )
                            acc += fv( fb, fi0 + ox, fj0 + oy, fk0 + oz, m );
            }
            else
            {
                for ( int oy = 0; oy < ry; ++oy )
                    for ( int ox = 0; ox < rx; ++ox )
                        acc += radialWeight<Scalar>( t.radial_origin, fj0 - ng,
                                                     oy, ry ) *
                               fv( fb, fi0 + ox, fj0 + oy, m );
            }
            if ( ti < num_local )
            {
                if constexpr ( NSD == 3 )
                    fv( t.coarse_local_id, i, j, k, m ) = acc * inv_nsub;
                else
                    fv( t.coarse_local_id, i, j, m ) = acc * inv_nsub;
            }
            else
                send_out[base + m] = acc * inv_nsub;
        }
    }
};

//! Flattened kernel writing averaged fluxes back onto coarse block faces.
template <std::size_t NSD, class Scalar, class TaskView, class FaceView>
struct DeviceFluxUnpackFunctor
{
    TaskView tasks;
    Kokkos::View<int*, typename TaskView::memory_space> face_patches;
    int ncomp = 0;
    Kokkos::Array<FaceView, NSD> fviews;
    const Scalar* in = nullptr;
    int axis = -1;

    KOKKOS_INLINE_FUNCTION void operator()( const long w ) const
    {
        const int ti = face_patches( w );
        const DeviceFacePatchTask& t = tasks( ti );
        if ( axis >= 0 && t.dir != axis )
            return;
        int i = 0;
        int j = 0;
        int k = 0;
        deviceDecodeBoxCoord<NSD>( t.coarse_lo, t.coarse_hi, w - t.cell_offset,
                                   i, j, k );

        const FaceView& fv = fviews[t.dir];
        const int cb = t.coarse_local_id;
        const long base = t.data_offset + ( w - t.cell_offset ) * ncomp;
        if constexpr ( NSD == 3 )
        {
            for ( int m = 0; m < ncomp; ++m )
                fv( cb, i, j, k, m ) = in[base + m];
        }
        else
        {
            for ( int m = 0; m < ncomp; ++m )
                fv( cb, i, j, m ) = in[base + m];
        }
    }
};

//! Device-compatible regrid transfer descriptor.
struct DeviceTransferTask
{
    int radial_origin = -1;
    int kind = 0; //!< 0 = SameBlock, 1 = ProlongChild, 2 = RestrictParent
    int src_local_id = -1;
    int dst_local_id = -1;
    int quadrant[3] = { 0, 0, 0 };
    int dst_lo[3] = { 0, 0, 0 };
    int dst_hi[3] = { 0, 0, 0 };
    int ncells = 0;
    long data_offset = 0;
    long cell_offset = 0;
};

//! Geometry/shape constants shared by device regrid transfer kernels.
struct DeviceTransferCtx
{
    int ng = 0;
    int ncomp = 0;
    int nchild = 1;
    int bc[3] = { 1, 1, 1 };
    int rr[3] = { 1, 1, 1 };
};

//! Compute one destination cell's conservative state during regrid transfer.
template <std::size_t NSD, class Scalar, class UView, class Pred>
KOKKOS_INLINE_FUNCTION void deviceEvalTransferCell(
    const DeviceTransferTask& t, const int i, const int j, const int k,
    const DeviceTransferCtx& ctx, const UView& u_old,
    Scalar ( &out )[device_halo_max_comp], const Pred& is_admissible ) noexcept
{
    const int ng = ctx.ng;
    const int ncomp = ctx.ncomp;
    const int sb = t.src_local_id;

    if ( t.kind == 0 ) // SameBlock
    {
        if constexpr ( NSD == 3 )
        {
            for ( int m = 0; m < ncomp; ++m )
                out[m] = u_old( sb, i, j, k, m );
        }
        else
        {
            for ( int m = 0; m < ncomp; ++m )
                out[m] = u_old( sb, i, j, m );
        }
        return;
    }

    if ( t.kind == 2 ) // RestrictParent
    {
        const Scalar inv_nchild =
            Scalar( 1 ) / static_cast<Scalar>( ctx.nchild );
        const int ix = i - t.dst_lo[0];
        const int jy = j - t.dst_lo[1];
        const int kz = ( NSD == 3 ) ? ( k - t.dst_lo[2] ) : 0;
        const int rx = ctx.rr[0];
        const int ry = ctx.rr[1];
        const int rz = ( NSD == 3 ) ? ctx.rr[2] : 1;

        for ( int m = 0; m < ncomp; ++m )
            out[m] = Scalar( 0 );

        if constexpr ( NSD == 3 )
        {
            for ( int oz = 0; oz < rz; ++oz )
                for ( int oy = 0; oy < ry; ++oy )
                    for ( int ox = 0; ox < rx; ++ox )
                        for ( int m = 0; m < ncomp; ++m )
                            out[m] +=
                                u_old( sb, ng + rx * ix + ox, ng + ry * jy + oy,
                                       ng + rz * kz + oz, m );
        }
        else
        {
            for ( int oy = 0; oy < ry; ++oy )
                for ( int ox = 0; ox < rx; ++ox )
                    for ( int m = 0; m < ncomp; ++m )
                        out[m] += radialWeight<Scalar>( t.radial_origin,
                                                        ry * jy, oy, ry ) *
                                  u_old( sb, ng + rx * ix + ox,
                                         ng + ry * jy + oy, m );
        }
        for ( int m = 0; m < ncomp; ++m )
            out[m] *= inv_nchild;
        return;
    }

    // ProlongChild: minmod-limited linear prolongation with admissibility
    // check.
    int c[3] = { 0, 0, 0 };
    Scalar sign[3] = { Scalar( 0 ), Scalar( 0 ), Scalar( 0 ) };
    for ( std::size_t d = 0; d < NSD; ++d )
    {
        const int coord = ( d == 0 ) ? i : ( ( d == 1 ) ? j : k );
        const int qf = coord - ng;
        if ( ctx.rr[d] == 2 )
        {
            c[d] = ng + t.quadrant[d] * ( ctx.bc[d] / 2 ) + ( qf / 2 );
            sign[d] = ( qf % 2 == 0 ) ? Scalar( -1 ) : Scalar( 1 );
        }
        else
        {
            c[d] = ng + qf;
            sign[d] = Scalar( 0 );
        }
    }

    // A geometric interface can split a mixed parent directly. Return
    // false for smooth cells to retain the standard limited interpolation.
    if constexpr ( requires {
                       is_admissible.prolong( u_old, sb, c, sign, out );
                   } )
    {
        if ( is_admissible.prolong( u_old, sb, c, sign, out ) )
            return;
    }

    Scalar uc[device_halo_max_comp];
    Scalar gx[device_halo_max_comp];
    Scalar gy[device_halo_max_comp];
    Scalar gz[device_halo_max_comp];
    Scalar utest[device_halo_max_comp];

    if constexpr ( NSD == 3 )
    {
        for ( int m = 0; m < ncomp; ++m )
        {
            uc[m] = u_old( sb, c[0], c[1], c[2], m );
            gx[m] = ( ctx.rr[0] == 2 )
                        ? adaptiveMinmod(
                              u_old( sb, c[0] + 1, c[1], c[2], m ) - uc[m],
                              uc[m] - u_old( sb, c[0] - 1, c[1], c[2], m ) )
                        : Scalar( 0 );
            gy[m] = ( ctx.rr[1] == 2 )
                        ? adaptiveMinmod(
                              u_old( sb, c[0], c[1] + 1, c[2], m ) - uc[m],
                              uc[m] - u_old( sb, c[0], c[1] - 1, c[2], m ) )
                        : Scalar( 0 );
            gz[m] = ( ctx.rr[2] == 2 )
                        ? adaptiveMinmod(
                              u_old( sb, c[0], c[1], c[2] + 1, m ) - uc[m],
                              uc[m] - u_old( sb, c[0], c[1], c[2] - 1, m ) )
                        : Scalar( 0 );
        }

        bool ok = true;
        for ( int tz = -1; tz <= 1 && ok; tz += 2 )
            for ( int ty = -1; ty <= 1 && ok; ty += 2 )
                for ( int tx = -1; tx <= 1 && ok; tx += 2 )
                {
                    for ( int m = 0; m < ncomp; ++m )
                        utest[m] =
                            uc[m] + Scalar( 0.25 ) * ( Scalar( tx ) * gx[m] +
                                                       Scalar( ty ) * gy[m] +
                                                       Scalar( tz ) * gz[m] );
                    if ( !is_admissible( utest ) )
                        ok = false;
                }

        for ( int m = 0; m < ncomp; ++m )
            out[m] = ok ? ( uc[m] + Scalar( 0.25 ) *
                                        ( sign[0] * gx[m] + sign[1] * gy[m] +
                                          sign[2] * gz[m] ) )
                        : uc[m];
    }
    else
    {
        for ( int m = 0; m < ncomp; ++m )
        {
            uc[m] = u_old( sb, c[0], c[1], m );
            gx[m] =
                ( ctx.rr[0] == 2 )
                    ? adaptiveMinmod( u_old( sb, c[0] + 1, c[1], m ) - uc[m],
                                      uc[m] - u_old( sb, c[0] - 1, c[1], m ) )
                    : Scalar( 0 );
            gy[m] =
                ( ctx.rr[1] == 2 )
                    ? adaptiveMinmod( u_old( sb, c[0], c[1] + 1, m ) - uc[m],
                                      uc[m] - u_old( sb, c[0], c[1] - 1, m ) )
                    : Scalar( 0 );
        }
        const Scalar shift = radialShift<Scalar>( t.radial_origin, c[1] - ng );
        sign[1] -= shift;

        bool ok = true;
        for ( int ty = -1; ty <= 1 && ok; ty += 2 )
            for ( int tx = -1; tx <= 1 && ok; tx += 2 )
            {
                for ( int m = 0; m < ncomp; ++m )
                    utest[m] = uc[m] + Scalar( 0.25 ) *
                                           ( Scalar( tx ) * gx[m] +
                                             ( Scalar( ty ) - shift ) * gy[m] );
                if ( !is_admissible( utest ) )
                    ok = false;
            }

        for ( int m = 0; m < ncomp; ++m )
            out[m] = ok ? ( uc[m] + Scalar( 0.25 ) *
                                        ( sign[0] * gx[m] + sign[1] * gy[m] ) )
                        : uc[m];
    }
}

//! Direct device-to-device local regrid transfer (zero intermediate storage).
template <std::size_t NSD, class Scalar, class TaskView, class UView,
          class Pred>
struct DeviceTransferLocalFunctor
{
    TaskView tasks;
    int ntasks = 0;
    DeviceTransferCtx ctx;
    UView u_old;
    UView u_new;
    Pred is_admissible;

    KOKKOS_INLINE_FUNCTION void operator()( const long w ) const
    {
        const int ti = deviceFindTask( tasks, ntasks, w );
        const DeviceTransferTask& t = tasks( ti );
        int i = 0;
        int j = 0;
        int k = 0;
        deviceDecodeBoxCoord<NSD>( t.dst_lo, t.dst_hi, w - t.cell_offset, i, j,
                                   k );
        Scalar val[device_halo_max_comp];
        deviceEvalTransferCell<NSD, Scalar>( t, i, j, k, ctx, u_old, val,
                                             is_admissible );
        const int db = t.dst_local_id;
        if constexpr ( NSD == 3 )
        {
            for ( int m = 0; m < ctx.ncomp; ++m )
                u_new( db, i, j, k, m ) = val[m];
        }
        else
        {
            for ( int m = 0; m < ctx.ncomp; ++m )
                u_new( db, i, j, m ) = val[m];
        }
    }
};

//! Pack remote regrid transfer cells into compact MPI send values.
template <std::size_t NSD, class Scalar, class TaskView, class UView,
          class Pred>
struct DeviceTransferPackFunctor
{
    TaskView tasks;
    int ntasks = 0;
    DeviceTransferCtx ctx;
    UView u_old;
    Scalar* send_out = nullptr;
    Pred is_admissible;

    KOKKOS_INLINE_FUNCTION void operator()( const long w ) const
    {
        const int ti = deviceFindTask( tasks, ntasks, w );
        const DeviceTransferTask& t = tasks( ti );
        int i = 0;
        int j = 0;
        int k = 0;
        deviceDecodeBoxCoord<NSD>( t.dst_lo, t.dst_hi, w - t.cell_offset, i, j,
                                   k );
        Scalar val[device_halo_max_comp];
        deviceEvalTransferCell<NSD, Scalar>( t, i, j, k, ctx, u_old, val,
                                             is_admissible );
        const long base = t.data_offset + ( w - t.cell_offset ) * ctx.ncomp;
        for ( int m = 0; m < ctx.ncomp; ++m )
            send_out[base + m] = val[m];
    }
};

//! Unpack received regrid transfer values into destination block interiors.
template <std::size_t NSD, class Scalar, class TaskView, class UView>
struct DeviceTransferUnpackFunctor
{
    TaskView tasks;
    int ntasks = 0;
    int ncomp = 0;
    UView u_new;
    const Scalar* recv_in = nullptr;

    KOKKOS_INLINE_FUNCTION void operator()( const long w ) const
    {
        const int ti = deviceFindTask( tasks, ntasks, w );
        const DeviceTransferTask& t = tasks( ti );
        int i = 0;
        int j = 0;
        int k = 0;
        deviceDecodeBoxCoord<NSD>( t.dst_lo, t.dst_hi, w - t.cell_offset, i, j,
                                   k );
        const int db = t.dst_local_id;
        const long base = t.data_offset + ( w - t.cell_offset ) * ncomp;
        if constexpr ( NSD == 3 )
        {
            for ( int m = 0; m < ncomp; ++m )
                u_new( db, i, j, k, m ) = recv_in[base + m];
        }
        else
        {
            for ( int m = 0; m < ncomp; ++m )
                u_new( db, i, j, m ) = recv_in[base + m];
        }
    }
};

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
        {
            const auto& leaf = ggrid.localLeaf( lid );
            _local_levels[lid] = { leaf.level,
                                   _shape.axisymmetric
                                       ? static_cast<int>( leaf.coord[1] ) *
                                             _shape.block_cells[1]
                                       : -1 };
        }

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

        buildDevicePlans();
    }

    //! Standard Cabana Halo::gather interface (unconstrained TVD slopes).
    template <class ExecutionSpace>
    void gather( const ExecutionSpace& exec, ArrayType& array ) const
    {
        exchangeWithBoundaries(
            array, Impl::AlwaysAdmissible<value_type>{}, []( const int ) {}, {},
            exec );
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
                            piecewise-constant parent fallback. If supplied,
                            prolong(view, block, index, sign, out) can write
                            all components and return true to replace the
                            default coarse-to-fine interpolation.
      \param fill_level_bc  Callback (int level) invoked right after interior
                            ghosts at that level are ready.
      \param interior       Optional owned-only computation, called once
                            while first-phase messages are pending, or never
                            if this rank has no such messages.
      \param exec           Local updates are ordered on this instance.
                            Launch dependent boundary work on the same
                            instance or fence before switching instances.
    */
    template <class AdmissiblePred, class LevelBcFn,
              class ExecutionSpace = typename memory_space::execution_space>
    void exchangeWithBoundaries(
        ArrayType& array, AdmissiblePred&& is_admissible,
        LevelBcFn&& fill_level_bc, const std::function<void()>& interior = {},
        const ExecutionSpace& exec = ExecutionSpace{} ) const
    {
        // Device-resident execution: the full exchange runs as kernel
        // sequences on the array's own memory space with zero bulk
        // host roundtrips. Phase order is a hard data dependency: level-l
        // coarse-to-fine prolongation reads coarse ghost cells that must
        // already hold same-level exchanges and physical boundary values.
        auto dev_view = array.view();

        executePlanDevice( _dev_phase1, _phase1_plan, dev_view, is_admissible,
                           3100, exec, interior );
        fill_level_bc( 0 );

        for ( int lvl = 1; lvl <= _max_level; ++lvl )
        {
            executePlanDevice( _dev_c2f[lvl], _coarse_to_fine_plans[lvl],
                               dev_view, is_admissible, 3200 + lvl, exec );
            fill_level_bc( lvl );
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
    std::vector<Impl::HaloLocation> _local_levels;

    RankExchangePlan _phase1_plan;
    std::vector<RankExchangePlan> _coarse_to_fine_plans;

    //-----------------------------------------------------------------------//
    // Device-side execution state (built once per regrid).
    using device_memory_space = typename ArrayType::memory_space;
    using device_plan_type = Impl::DevicePlan<value_type, device_memory_space>;
    template <class T>
    using device_view = Kokkos::View<T*, device_memory_space>;

    Impl::DeviceHaloCtx _dev_ctx{};
    device_view<Impl::HaloLocation> _dev_levels;
    device_plan_type _dev_phase1;
    std::vector<device_plan_type> _dev_c2f;

    //! Build once per mesh topology. Wire offsets follow the original
    //! per-peer order, independently of the device work index.
    static Impl::DevicePatches<device_memory_space>
    uploadPatches( const std::vector<PatchTask>& tasks )
    {
        Impl::DevicePatches<device_memory_space> result;
        if ( tasks.empty() )
            return result;
        // Keep the original block order within a shape. All lanes of a
        // strip share the geometry, operation and interpolation stencil.
        using Indices = std::array<int, num_space_dim>;
        using Shape = std::tuple<PatchOp, Indices, Indices, Indices, Indices>;
        std::map<Shape, std::vector<Impl::HaloBlocks>> groups;
        for ( const auto& t : tasks )
            groups[{ t.op, t.delta, t.dst_lo, t.dst_hi, t.coarse_pos }]
                .push_back( { t.src_gid, t.dst_gid,
                              static_cast<long>( t.buf_offset ) } );

        result.shapes = device_view<Impl::HaloPatchShape>(
            Kokkos::view_alloc( Kokkos::WithoutInitializing, "halo_shapes" ),
            groups.size() );
        result.blocks = device_view<Impl::HaloBlocks>(
            Kokkos::view_alloc( Kokkos::WithoutInitializing, "halo_blocks" ),
            tasks.size() );
        auto shapes = Kokkos::create_mirror_view( result.shapes );
        auto blocks = Kokkos::create_mirror_view( result.blocks );
        std::vector<Impl::HaloStrip> strips;
        constexpr int span = decltype( result )::group_size;
        int shape = 0;
        int begin = 0;
        for ( const auto& [key, pairs] : groups )
        {
            const auto& [op, delta, lo, hi, pos] = key;
            auto& patch = shapes( shape );
            patch = Impl::HaloPatchShape{};
            patch.op = static_cast<int>( op );
            patch.ncells = static_cast<int>( boxCells( lo, hi ) );
            for ( std::size_t d = 0; d < num_space_dim; ++d )
            {
                patch.delta[d] = delta[d];
                patch.dst_lo[d] = lo[d];
                patch.dst_hi[d] = hi[d];
                patch.coarse_pos[d] = pos[d];
            }

            std::copy( pairs.begin(), pairs.end(), blocks.data() + begin );
            const int end = begin + static_cast<int>( pairs.size() );
            // Redistribute spare lanes across cells for small groups and
            // tails, including isolated corner patches at MPI boundaries.
            while ( begin < end )
            {
                int shift = 0;
                while ( ( 2 << shift ) <= std::min( span, end - begin ) )
                    ++shift;
                for ( int cell = 0; cell < patch.ncells; cell += span >> shift )
                    strips.push_back( { shape, begin, cell, shift } );
                begin += 1 << shift;
            }
            ++shape;
        }
        result.strips = device_view<Impl::HaloStrip>(
            Kokkos::view_alloc( Kokkos::WithoutInitializing, "halo_strips" ),
            strips.size() );
        auto host_strips = Kokkos::create_mirror_view( result.strips );
        std::copy( strips.begin(), strips.end(), host_strips.data() );
        Kokkos::deep_copy( result.shapes, shapes );
        Kokkos::deep_copy( result.blocks, blocks );
        Kokkos::deep_copy( result.strips, host_strips );
        return result;
    }

    static device_plan_type uploadDevicePlan( const RankExchangePlan& plan )
    {
        device_plan_type dp;
        dp.local = uploadPatches( plan.local_tasks );
        dp.send = uploadPatches( plan.send_tasks );
        dp.recv = uploadPatches( plan.recv_tasks );
        dp.send_scalars =
            plan.send_offsets.empty() ? 0 : plan.send_offsets.back();
        dp.recv_scalars =
            plan.recv_offsets.empty() ? 0 : plan.recv_offsets.back();
        if ( dp.send_scalars )
            dp.send_buf =
                device_view<value_type>( "halo_send", dp.send_scalars );
        if ( dp.recv_scalars )
            dp.recv_buf =
                device_view<value_type>( "halo_recv", dp.recv_scalars );
        return dp;
    }

    //! Build all device-side plan tables after the host plans are final.
    void buildDevicePlans()
    {
        _dev_ctx.ng = _array_ng;
        _dev_ctx.hw = _halo_width;
        _dev_ctx.ncomp = _num_comp;
        _dev_ctx.nchild = _shape.numChildren();
        for ( std::size_t d = 0; d < num_space_dim; ++d )
        {
            _dev_ctx.bc[d] = _shape.block_cells[d];
            _dev_ctx.rr[d] = _shape.refine_ratio[d];
            _dev_ctx.periodic[d] = _periodic[d] ? 1 : 0;
        }
        for ( int lvl = 0; lvl <= _max_level; ++lvl )
            for ( std::size_t d = 0; d < num_space_dim; ++d )
                _dev_ctx.level_nb[lvl * 3 + d] = _level_num_blocks[lvl][d];

        Kokkos::View<Impl::HaloLocation*, Kokkos::HostSpace> h_levels(
            "halo_levels_host", _local_levels.size() );
        for ( std::size_t idx = 0; idx < _local_levels.size(); ++idx )
            h_levels( idx ) = _local_levels[idx];
        _dev_levels = device_view<Impl::HaloLocation>( "halo_levels",
                                                       _local_levels.size() );
        Kokkos::deep_copy( _dev_levels, h_levels );

        if ( _num_comp > Impl::device_halo_max_comp )
            throw std::runtime_error(
                "Cabana::Grid::AdaptiveHalo: num_comp exceeds device "
                "register cap" );

        _dev_phase1 = uploadDevicePlan( _phase1_plan );
        _dev_c2f.clear();
        for ( int lvl = 0; lvl <= _max_level; ++lvl )
            _dev_c2f.push_back(
                uploadDevicePlan( _coarse_to_fine_plans[lvl] ) );
    }

    /*!
      \brief Device execution of one exchange plan: no host roundtrips.
      Order: post Irecv, pack remote cells on device, Isend, fill local ghosts
      while MPI flies, wait, unpack recv.
    */
    template <class DeviceViewType, class AdmissiblePred, class ExecutionSpace>
    void executePlanDevice( const device_plan_type& dp,
                            const RankExchangePlan& plan, DeviceViewType& u,
                            AdmissiblePred&& is_admissible, const int mpi_tag,
                            const ExecutionSpace& exec,
                            const std::function<void()>& interior = {} ) const
    {
        // Pass the patch description as a kernel argument so that CUDA
        // graph replay does not depend on host-side constant memory staging.
        using CellRange = Kokkos::RangePolicy<
            ExecutionSpace, long,
            Kokkos::Experimental::WorkItemProperty::HintLightWeight_t>;
        constexpr std::size_t NSD = num_space_dim;
        using send_f =
            Impl::DevicePackFunctor<false, NSD, value_type, DeviceViewType,
                                    device_view<Impl::HaloLocation>,
                                    std::decay_t<AdmissiblePred>>;
        using local_f =
            Impl::DevicePackFunctor<true, NSD, value_type, DeviceViewType,
                                    device_view<Impl::HaloLocation>,
                                    std::decay_t<AdmissiblePred>>;
        using unpack_f =
            Impl::DeviceUnpackFunctor<NSD, value_type, DeviceViewType>;

        // Local copies and level boundary kernels are stream ordered. Avoid
        // querying MPI or synchronizing the device on an all-local pass.
        auto fill_local = [&]()
        {
            if ( dp.local.lanes() > 0 )
            {
                local_f local{ dp.local, _dev_ctx, _dev_levels,
                               u,        nullptr,  is_admissible };
                Kokkos::parallel_for( "halo_local",
                                      CellRange( exec, 0, dp.local.lanes() ),
                                      local );
            }
        };
        if ( plan.recv_ranks.empty() && plan.send_ranks.empty() )
        {
            fill_local();
            return;
        }

        const bool direct = Impl::mpiDeviceDirect<device_memory_space>();
        const MPI_Datatype mpi_type = MpiTraits<value_type>::type();

        // Host staging fallback buffers for non-CUDA-aware MPI.
        std::vector<value_type> h_send, h_recv;
        const value_type* send_ptr = dp.send_buf.data();
        value_type* recv_ptr = dp.recv_buf.data();
        if ( !direct )
        {
            h_send.resize( dp.send_scalars );
            h_recv.resize( dp.recv_scalars );
            send_ptr = h_send.data();
            recv_ptr = h_recv.data();
        }

        // Post receives first: they never depend on the pack kernel.
        std::vector<MPI_Request> reqs;
        reqs.reserve( plan.recv_ranks.size() + plan.send_ranks.size() );
        for ( std::size_t idx = 0; idx < plan.recv_ranks.size(); ++idx )
        {
            const int cnt = static_cast<int>( plan.recv_offsets[idx + 1] -
                                              plan.recv_offsets[idx] );
            MPI_Request req;
            MPI_Irecv(
                const_cast<value_type*>( recv_ptr ) + plan.recv_offsets[idx],
                cnt, mpi_type, plan.recv_ranks[idx], mpi_tag, _comm, &req );
            reqs.push_back( req );
        }

        if ( dp.send.lanes() > 0 )
        {
            send_f pf{ dp.send, _dev_ctx,           _dev_levels,
                       u,       dp.send_buf.data(), is_admissible };
            Kokkos::parallel_for( "halo_dev_pack",
                                  CellRange( exec, 0, dp.send.lanes() ), pf );
        }

        // Stage send buffer through host when MPI is not device-aware.
        if ( !direct && dp.send_scalars > 0 )
        {
            Kokkos::deep_copy(
                exec,
                Kokkos::View<value_type*, Kokkos::HostSpace,
                             Kokkos::MemoryTraits<Kokkos::Unmanaged>>(
                    h_send.data(), dp.send_scalars ),
                dp.send_buf );
        }

        if ( dp.send.lanes() > 0 )
            exec.fence( "AdaptiveHalo before MPI_Isend" );
        for ( std::size_t idx = 0; idx < plan.send_ranks.size(); ++idx )
        {
            const int cnt = static_cast<int>( plan.send_offsets[idx + 1] -
                                              plan.send_offsets[idx] );
            MPI_Request req;
            MPI_Isend(
                const_cast<value_type*>( send_ptr ) + plan.send_offsets[idx],
                cnt, mpi_type, plan.send_ranks[idx], mpi_tag, _comm, &req );
            reqs.push_back( req );
        }

        // Local work can proceed while MPI owns the remote buffers.
        fill_local();

        if ( !reqs.empty() )
        {
            // Launch independent work before the host enters MPI progress.
            // No callback is supplied for the dependent prolongation passes.
            if ( interior )
                interior();
            MPI_Waitall( static_cast<int>( reqs.size() ), reqs.data(),
                         MPI_STATUSES_IGNORE );
        }

        // Move received data back to device in the staged case.
        if ( !direct && dp.recv_scalars > 0 )
        {
            Kokkos::deep_copy(
                exec, dp.recv_buf,
                Kokkos::View<const value_type*, Kokkos::HostSpace,
                             Kokkos::MemoryTraits<Kokkos::Unmanaged>>(
                    h_recv.data(), dp.recv_scalars ) );
        }

        if ( dp.recv.lanes() > 0 )
        {
            unpack_f uf{ dp.recv, _num_comp, u, dp.recv_buf.data() };
            Kokkos::parallel_for( "halo_dev_unpack_recv",
                                  CellRange( exec, 0, dp.recv.lanes() ), uf );
            // MPI may reuse the receive storage on the next exchange.
            exec.fence( "AdaptiveHalo after MPI unpack" );
        }
    }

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
template <class ValueType, class MeshType,
          class MemorySpace = Kokkos::DefaultExecutionSpace::memory_space>
class AdaptiveFluxSync
{
    static_assert( isAdaptiveMesh<MeshType>::value,
                   "AdaptiveFluxSync requires AdaptiveMesh" );
    static constexpr std::size_t num_space_dim = MeshType::num_space_dim;
    using memory_space = MemorySpace;
    using execution_space = typename MemorySpace::execution_space;
    template <class T>
    using device_view = Kokkos::View<T*, MemorySpace>;

    struct FacePatchTask
    {
        int dir = 0;
        int fine_local_id = -1;
        int coarse_local_id = -1;
        int fine_rank = 0;
        int coarse_rank = 0;
        int fine_face_idx = 0;
        int radial_origin = -1;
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
        {
            buildDeviceTables();
            return;
        }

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
                        if ( _shape.axisymmetric )
                            t.radial_origin =
                                static_cast<int>(
                                    ggrid.globalLeaf( f_gid ).coord[1] ) *
                                _shape.block_cells[1];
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

        buildDeviceTables();
    }

    template <class FaceView>
    void synchronize( const std::array<FaceView, num_space_dim>& face_views,
                      const execution_space& exec = {}, int axis = -1 ) const
    {
        if ( _dev_pack_patches.extent( 0 ) == 0 &&
             _dev_recv_patches.extent( 0 ) == 0 )
            return;

        Kokkos::Array<FaceView, num_space_dim> kfviews{};
        for ( std::size_t d = 0; d < num_space_dim; ++d )
            kfviews[d] = face_views[d];

        using pack_f =
            Impl::DeviceFluxPackFunctor<num_space_dim, ValueType,
                                        device_view<Impl::DeviceFacePatchTask>,
                                        FaceView>;
        using unpack_f = Impl::DeviceFluxUnpackFunctor<
            num_space_dim, ValueType, device_view<Impl::DeviceFacePatchTask>,
            FaceView>;

        using FaceRange = Kokkos::RangePolicy<
            execution_space, long,
            Kokkos::Experimental::WorkItemProperty::HintLightWeight_t>;
        const bool local = _send_ranks.empty() && _recv_ranks.empty();
        const bool direct = local || Impl::mpiDeviceDirect<memory_space>();
        const MPI_Datatype mpi_type =
            local ? MPI_DATATYPE_NULL : MpiTraits<ValueType>::type();

        std::vector<ValueType> h_send, h_recv;
        const ValueType* send_ptr = _dev_send_values.data();
        ValueType* recv_ptr = _dev_recv_values.data();
        if ( !direct )
        {
            h_send.resize( _send_scalars );
            h_recv.resize( _recv_scalars );
            send_ptr = h_send.data();
            recv_ptr = h_recv.data();
        }

        std::vector<MPI_Request> reqs;
        if ( !_recv_ranks.empty() || !_send_ranks.empty() )
            reqs.reserve( _recv_ranks.size() + _send_ranks.size() );

        for ( std::size_t idx = 0; idx < _recv_ranks.size(); ++idx )
        {
            const int cnt =
                static_cast<int>( _recv_offsets[idx + 1] - _recv_offsets[idx] );
            MPI_Request req;
            MPI_Irecv( const_cast<ValueType*>( recv_ptr ) + _recv_offsets[idx],
                       cnt, mpi_type, _recv_ranks[idx], 3500, _comm, &req );
            reqs.push_back( req );
        }

        if ( _dev_pack_patches.extent( 0 ) > 0 )
        {
            pack_f pf;
            pf.tasks = _dev_pack_tasks;
            pf.face_patches = _dev_pack_patches;
            pf.ng = _halo_width;
            pf.ncomp = _num_comp;
            for ( std::size_t d = 0; d < num_space_dim; ++d )
                pf.rr[d] = _shape.refine_ratio[d];
            pf.fviews = kfviews;
            pf.send_out = _dev_send_values.data();
            pf.num_local = static_cast<int>( _local_tasks.size() );
            pf.axis = axis;
            Kokkos::parallel_for(
                "flux_sync_pack",
                FaceRange( exec, 0, _dev_pack_patches.extent( 0 ) ), pf );
        }

        if ( !_send_ranks.empty() )
        {
            if ( !direct && _send_scalars > 0 )
            {
                Kokkos::deep_copy(
                    exec,
                    Kokkos::View<ValueType*, Kokkos::HostSpace,
                                 Kokkos::MemoryTraits<Kokkos::Unmanaged>>(
                        h_send.data(), _send_scalars ),
                    _dev_send_values );
            }
            exec.fence( "AdaptiveFluxSync before MPI_Isend" );
            for ( std::size_t idx = 0; idx < _send_ranks.size(); ++idx )
            {
                const int cnt = static_cast<int>( _send_offsets[idx + 1] -
                                                  _send_offsets[idx] );
                MPI_Request req;
                MPI_Isend( const_cast<ValueType*>( send_ptr ) +
                               _send_offsets[idx],
                           cnt, mpi_type, _send_ranks[idx], 3500, _comm, &req );
                reqs.push_back( req );
            }
        }

        if ( !reqs.empty() )
        {
            MPI_Waitall( static_cast<int>( reqs.size() ), reqs.data(),
                         MPI_STATUSES_IGNORE );
        }

        if ( !_recv_ranks.empty() )
        {
            if ( !direct && _recv_scalars > 0 )
            {
                Kokkos::deep_copy(
                    exec, _dev_recv_values,
                    Kokkos::View<const ValueType*, Kokkos::HostSpace,
                                 Kokkos::MemoryTraits<Kokkos::Unmanaged>>(
                        h_recv.data(), _recv_scalars ) );
            }
            if ( _dev_recv_patches.extent( 0 ) > 0 )
            {
                unpack_f uf{
                    _dev_unpack_recv, _dev_recv_patches,       _num_comp,
                    kfviews,          _dev_recv_values.data(), axis };
                Kokkos::parallel_for(
                    "flux_sync_unpack_recv",
                    FaceRange( exec, 0, _dev_recv_patches.extent( 0 ) ), uf );
                exec.fence( "AdaptiveFluxSync after MPI unpack" );
            }
        }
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

    device_view<Impl::DeviceFacePatchTask> _dev_pack_tasks;
    device_view<Impl::DeviceFacePatchTask> _dev_unpack_recv;
    device_view<int> _dev_pack_patches;
    device_view<int> _dev_recv_patches;
    device_view<ValueType> _dev_send_values;
    device_view<ValueType> _dev_recv_values;
    std::size_t _send_scalars = 0;
    std::size_t _recv_scalars = 0;

    void buildDeviceTables()
    {
        // A direct per-face index replaces a search over candidate patches.
        // The first pass combines local reflux and packing outbound faces.
        auto upload = []( const std::vector<FacePatchTask>& local,
                          const std::vector<FacePatchTask>& remote,
                          device_view<Impl::DeviceFacePatchTask>& tasks,
                          device_view<int>& patches )
        {
            const auto count = local.size() + remote.size();
            if ( count == 0 )
            {
                tasks = device_view<Impl::DeviceFacePatchTask>();
                patches = device_view<int>();
                return;
            }
            tasks = device_view<Impl::DeviceFacePatchTask>(
                Kokkos::view_alloc( Kokkos::WithoutInitializing,
                                    "flux_sync_tasks" ),
                count );
            auto host = Kokkos::create_mirror_view( tasks );
            long faces = 0;
            for ( std::size_t idx = 0; idx < count; ++idx )
            {
                const auto& t = idx < local.size() ? local[idx]
                                                   : remote[idx - local.size()];
                auto& patch = host( idx );
                patch = Impl::DeviceFacePatchTask{};
                patch.dir = t.dir;
                patch.fine_local_id = t.fine_local_id;
                patch.coarse_local_id = t.coarse_local_id;
                patch.fine_face_idx = t.fine_face_idx;
                patch.radial_origin = t.radial_origin;
                patch.cell_offset = faces;
                patch.data_offset = static_cast<long>( t.buf_offset );
                int nfaces = 1;
                for ( std::size_t d = 0; d < num_space_dim; ++d )
                {
                    patch.coarse_lo[d] = t.coarse_lo[d];
                    patch.coarse_hi[d] = t.coarse_hi[d];
                    nfaces *= t.coarse_hi[d] - t.coarse_lo[d];
                }
                faces += nfaces;
            }
            patches = device_view<int>(
                Kokkos::view_alloc( Kokkos::WithoutInitializing,
                                    "flux_face_patches" ),
                faces );
            auto indices = Kokkos::create_mirror_view( patches );
            for ( std::size_t idx = 0; idx < count; ++idx )
            {
                const long end =
                    idx + 1 < count ? host( idx + 1 ).cell_offset : faces;
                std::fill( indices.data() + host( idx ).cell_offset,
                           indices.data() + end, static_cast<int>( idx ) );
            }
            Kokkos::deep_copy( tasks, host );
            Kokkos::deep_copy( patches, indices );
        };
        upload( _local_tasks, _send_tasks, _dev_pack_tasks, _dev_pack_patches );
        upload( {}, _recv_tasks, _dev_unpack_recv, _dev_recv_patches );

        _send_scalars = _send_offsets.empty() ? 0 : _send_offsets.back();
        _recv_scalars = _recv_offsets.empty() ? 0 : _recv_offsets.back();
        _dev_send_values =
            _send_scalars
                ? device_view<ValueType>( "flux_sync_send", _send_scalars )
                : device_view<ValueType>();
        _dev_recv_values =
            _recv_scalars
                ? device_view<ValueType>( "flux_sync_recv", _recv_scalars )
                : device_view<ValueType>();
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

    if ( ncomp > Impl::device_halo_max_comp )
    {
        throw std::runtime_error(
            "Cabana::Grid::transferAdaptiveArrayOnRegrid: num_comp exceeds "
            "device register cap" );
    }

    using mem_space = typename ArrayType::memory_space;
    using exec_space = typename mem_space::execution_space;
    using task_view_t = Kokkos::View<Impl::DeviceTransferTask*, mem_space>;
    using val_view_t = Kokkos::View<value_type*, mem_space>;

    auto old_dev = old_array.view();
    auto new_dev = new_array.view();
    using uview_t = decltype( old_dev );

    Impl::DeviceTransferCtx ctx;
    ctx.ng = ng;
    ctx.ncomp = ncomp;
    ctx.nchild = shape.numChildren();
    for ( std::size_t d = 0; d < NumDim; ++d )
    {
        ctx.bc[d] = shape.block_cells[d];
        ctx.rr[d] = shape.refine_ratio[d];
    }

    auto encodeTasks = [&]( const std::vector<TransferTask>& src,
                            const bool use_buf_offset, long& total_cells )
    {
        Kokkos::View<Impl::DeviceTransferTask*, Kokkos::HostSpace> h_tasks(
            "regrid_transfer_tasks_host", src.size() );
        long cell_prefix = 0;
        for ( std::size_t idx = 0; idx < src.size(); ++idx )
        {
            const auto& t = src[idx];
            Impl::DeviceTransferTask dt;
            dt.kind = static_cast<int>( t.kind );
            dt.src_local_id = t.src_local_id;
            if ( shape.axisymmetric && t.src_rank == my_rank )
                dt.radial_origin =
                    static_cast<int>(
                        old_tree.localLeaf( t.src_local_id ).coord[1] ) *
                    shape.block_cells[1];
            dt.dst_local_id = t.dst_local_id;
            int nc = 1;
            for ( std::size_t d = 0; d < NumDim; ++d )
            {
                dt.quadrant[d] = t.quadrant[d];
                dt.dst_lo[d] = t.dst_lo[d];
                dt.dst_hi[d] = t.dst_hi[d];
                nc *= t.dst_hi[d] - t.dst_lo[d];
            }
            dt.ncells = nc;
            dt.cell_offset = cell_prefix;
            dt.data_offset =
                use_buf_offset ? static_cast<long>( t.buf_offset ) : 0;
            cell_prefix += nc;
            h_tasks( idx ) = dt;
        }
        total_cells = cell_prefix;
        task_view_t d_tasks;
        if ( !src.empty() )
        {
            d_tasks = task_view_t( "regrid_transfer_tasks", src.size() );
            Kokkos::deep_copy( d_tasks, h_tasks );
        }
        return d_tasks;
    };

    long total_local_cells = 0;
    long total_send_cells = 0;
    long total_recv_cells = 0;
    auto d_local_tasks = encodeTasks( local_tasks, false, total_local_cells );
    auto d_send_tasks = encodeTasks( send_tasks, true, total_send_cells );
    auto d_recv_tasks = encodeTasks( recv_tasks, true, total_recv_cells );

    const std::size_t send_scalars = send_offsets.back();
    const std::size_t recv_scalars = recv_offsets.back();
    val_view_t send_values;
    val_view_t recv_values;
    if ( send_scalars > 0 )
        send_values = val_view_t( "regrid_send", send_scalars );
    if ( recv_scalars > 0 )
        recv_values = val_view_t( "regrid_recv", recv_scalars );

    const bool direct = Impl::mpiDeviceDirect<mem_space>();
    const MPI_Datatype mpi_type = MpiTraits<value_type>::type();
    std::vector<value_type> h_send, h_recv;
    const value_type* send_ptr = send_values.data();
    value_type* recv_ptr = recv_values.data();
    if ( !direct )
    {
        h_send.resize( send_scalars );
        h_recv.resize( recv_scalars );
        send_ptr = h_send.data();
        recv_ptr = h_recv.data();
    }

    std::vector<MPI_Request> reqs;
    if ( !recv_ranks.empty() || !send_ranks.empty() )
        reqs.reserve( recv_ranks.size() + send_ranks.size() );

    for ( std::size_t i = 0; i < recv_ranks.size(); ++i )
    {
        const int cnt =
            static_cast<int>( recv_offsets[i + 1] - recv_offsets[i] );
        MPI_Request req;
        MPI_Irecv( const_cast<value_type*>( recv_ptr ) + recv_offsets[i], cnt,
                   mpi_type, recv_ranks[i], 3800, comm, &req );
        reqs.push_back( req );
    }

    using pred_t = std::decay_t<AdmissiblePred>;
    if ( total_send_cells > 0 )
    {
        Impl::DeviceTransferPackFunctor<NumDim, value_type, task_view_t,
                                        uview_t, pred_t>
            pf{ d_send_tasks,
                static_cast<int>( send_tasks.size() ),
                ctx,
                old_dev,
                send_values.data(),
                is_admissible };
        Kokkos::parallel_for(
            "regrid_transfer_pack",
            Kokkos::RangePolicy<exec_space, long>( 0, total_send_cells ), pf );
        Kokkos::fence();
    }

    if ( !send_ranks.empty() )
    {
        if ( !direct && send_scalars > 0 )
        {
            Kokkos::deep_copy(
                Kokkos::View<value_type*, Kokkos::HostSpace,
                             Kokkos::MemoryTraits<Kokkos::Unmanaged>>(
                    h_send.data(), send_scalars ),
                send_values );
        }
        for ( std::size_t i = 0; i < send_ranks.size(); ++i )
        {
            const int cnt =
                static_cast<int>( send_offsets[i + 1] - send_offsets[i] );
            MPI_Request req;
            MPI_Isend( const_cast<value_type*>( send_ptr ) + send_offsets[i],
                       cnt, mpi_type, send_ranks[i], 3800, comm, &req );
            reqs.push_back( req );
        }
    }

    if ( total_local_cells > 0 )
    {
        Impl::DeviceTransferLocalFunctor<NumDim, value_type, task_view_t,
                                         uview_t, pred_t>
            lf{ d_local_tasks, static_cast<int>( local_tasks.size() ),
                ctx,           old_dev,
                new_dev,       is_admissible };
        Kokkos::parallel_for(
            "regrid_transfer_local",
            Kokkos::RangePolicy<exec_space, long>( 0, total_local_cells ), lf );
    }

    if ( !reqs.empty() )
        MPI_Waitall( static_cast<int>( reqs.size() ), reqs.data(),
                     MPI_STATUSES_IGNORE );

    if ( !recv_ranks.empty() )
    {
        if ( !direct && recv_scalars > 0 )
        {
            Kokkos::deep_copy(
                recv_values,
                Kokkos::View<const value_type*, Kokkos::HostSpace,
                             Kokkos::MemoryTraits<Kokkos::Unmanaged>>(
                    h_recv.data(), recv_scalars ) );
        }
        if ( total_recv_cells > 0 )
        {
            Impl::DeviceTransferUnpackFunctor<NumDim, value_type, task_view_t,
                                              uview_t>
                uf{ d_recv_tasks, static_cast<int>( recv_tasks.size() ), ncomp,
                    new_dev, recv_values.data() };
            Kokkos::parallel_for(
                "regrid_transfer_recv",
                Kokkos::RangePolicy<exec_space, long>( 0, total_recv_cells ),
                uf );
        }
    }

    Kokkos::fence();
}

} // namespace Grid
} // namespace Cabana

#endif // end CABANA_GRID_ADAPTIVEHALO_HPP

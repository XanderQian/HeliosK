//---------------------------------------------------------------------------//
/*!
  \file conservative_mixing.hpp
  \brief Atomic-free gather conservative mixing for small cut cells.

  Distribute each small volume over its normal-aligned neighbors before
  returning the resulting conservative neighborhood averages.
*/
#ifndef HELIOSK_IBM_CONSERVATIVE_MIXING_HPP
#define HELIOSK_IBM_CONSERVATIVE_MIXING_HPP

#include <array>
#include <cmath>
#include <map>
#include <vector>

#include <Kokkos_Core.hpp>

#include "ibm/cut_cell_mesh.hpp"
#include "math/precision.hpp"
#include "mesh/field.hpp"
#include "model/euler_model.hpp"
#include "time_integrator/time_step.hpp"

namespace heliosk
{
namespace ibm
{
template <std::size_t NSD, class AlphaView, class NormView, class ApertureView,
          class PhysBcView>
KOKKOS_INLINE_FUNCTION void findMixingTargets(
    const int b, const int cb, const int i, const int j, const int k,
    const int ng, const Kokkos::Array<int, static_cast<int>( NSD )>& bc,
    const AlphaView& alpha_v, const NormView& wnorm_v, const ApertureView& ap_v,
    const PhysBcView& phys_bc, const Scalar mix_threshold, int targets_off[][3],
    Scalar weights[], int& num_targets ) noexcept
{
    constexpr int dim_int = static_cast<int>( NSD );
    const int nx_tot = bc[0] + 2 * ng;
    const int ny_tot = bc[1] + 2 * ng;
    const int nz_tot = ( NSD == 3 ) ? ( bc[2] + 2 * ng ) : 1;

    auto blockedByPhysicalBoundary = [&]( const int axis, const int step )
    {
        if ( step < 0 )
        {
            const int coord = ( axis == 0 ) ? i : ( ( axis == 1 ) ? j : k );
            return ( coord <= ng ) && ( phys_bc( b, 2 * axis ) != 0 );
        }
        if ( step > 0 )
        {
            const int coord = ( axis == 0 ) ? i : ( ( axis == 1 ) ? j : k );
            return ( coord >= ng + bc[axis] - 1 ) &&
                   ( phys_bc( b, 2 * axis + 1 ) != 0 );
        }
        return false;
    };

    auto getAlpha = [&]( const int ii, const int jj, const int kk )
    {
        if constexpr ( NSD == 3 )
            return alpha_v( cb, ii, jj, kk );
        else
            return alpha_v( cb, ii, jj );
    };

    num_targets = 0;

    Scalar raw_w[dim_int]{};
    Scalar sum_w = Scalar( 0.0 );
    for ( int d = 0; d < dim_int; ++d )
    {
        Scalar nd = Scalar( 0.0 );
        if constexpr ( NSD == 3 )
            nd = wnorm_v( cb, i, j, k, d );
        else
            nd = wnorm_v( cb, i, j, d );

        const int s = ( nd >= Scalar( 0.0 ) ) ? 1 : -1;
        if ( blockedByPhysicalBoundary( d, s ) )
            continue;

        const int ni = i + ( d == 0 ? s : 0 );
        const int nj = j + ( d == 1 ? s : 0 );
        const int nk = k + ( d == 2 ? s : 0 );
        if ( ni < 0 || ni >= nx_tot || nj < 0 || nj >= ny_tot || nk < 0 ||
             nk >= nz_tot )
            continue;

        const Scalar aj = getAlpha( ni, nj, nk );
        if ( aj < mix_threshold )
            continue;

        const int fi = i + ( ( d == 0 && s > 0 ) ? 1 : 0 );
        const int fj = j + ( ( d == 1 && s > 0 ) ? 1 : 0 );
        const int fk = k + ( ( d == 2 && s > 0 ) ? 1 : 0 );
        Scalar beta = Scalar( 0.0 );
        if constexpr ( NSD == 3 )
            beta = ap_v( cb, fi, fj, fk, d );
        else
            beta = ap_v( cb, fi, fj, d );

        if ( beta <= Scalar( 0.0 ) )
            continue;

        const Scalar w = beta * nd * nd;
        if ( w > Scalar( 1.0e-14 ) )
        {
            targets_off[num_targets][0] = ( d == 0 ? s : 0 );
            targets_off[num_targets][1] = ( d == 1 ? s : 0 );
            targets_off[num_targets][2] = ( d == 2 ? s : 0 );
            raw_w[num_targets] = w;
            sum_w += w;
            ++num_targets;
        }
    }

    if ( num_targets > 0 && sum_w > Scalar( 0.0 ) )
    {
        const Scalar inv = Scalar( 1.0 ) / sum_w;
        for ( int t = 0; t < num_targets; ++t )
            weights[t] = raw_w[t] * inv;
        return;
    }

    // Concave fallback: pick the single in-domain Moore neighbor with largest
    // regular volume fraction. Never route a donor to another donor.
    num_targets = 0;
    Scalar best_alpha = 0;
    int best_off[3] = { 0, 0, 0 };
    bool found = false;

    const int kz_min = ( NSD == 3 ) ? -1 : 0;
    const int kz_max = ( NSD == 3 ) ? 1 : 0;
    for ( int dz = kz_min; dz <= kz_max; ++dz )
    {
        if ( NSD == 3 && blockedByPhysicalBoundary( 2, dz ) )
            continue;
        for ( int dy = -1; dy <= 1; ++dy )
        {
            if ( blockedByPhysicalBoundary( 1, dy ) )
                continue;
            for ( int dx = -1; dx <= 1; ++dx )
            {
                if ( dx == 0 && dy == 0 && dz == 0 )
                    continue;
                if ( blockedByPhysicalBoundary( 0, dx ) )
                    continue;

                const int ni = i + dx;
                const int nj = j + dy;
                const int nk = k + dz;
                if ( ni < 0 || ni >= nx_tot || nj < 0 || nj >= ny_tot ||
                     nk < 0 || nk >= nz_tot )
                    continue;

                const Scalar aj = getAlpha( ni, nj, nk );
                if ( aj >= mix_threshold && aj > best_alpha )
                {
                    best_alpha = aj;
                    best_off[0] = dx;
                    best_off[1] = dy;
                    best_off[2] = dz;
                    found = true;
                }
            }
        }
    }

    if ( found )
    {
        targets_off[0][0] = best_off[0];
        targets_off[0][1] = best_off[1];
        targets_off[0][2] = best_off[2];
        weights[0] = Scalar( 1.0 );
        num_targets = 1;
    }
}

//! Use the same recipient criterion for the wall stress, the explicit
//! diffusion limit and the redistribution. An isolated sliver has no pool.
template <std::size_t NSD, class Space>
struct MixingStencil
{
    using CutCells = CutCellMesh<Scalar, NSD, Space>;
    typename CutCells::CellScalars alpha;
    typename CutCells::CellVectors normals;
    typename CutCells::FaceApertures aperture;
    typename CutCells::MixingFractions fractions;
    Kokkos::View<int**, Kokkos::LayoutRight, Space> physical;
    Kokkos::Array<int, NSD> cells{};
    int ng = 0;
    Scalar threshold = 0;

    MixingStencil() = default;
    template <class Mesh>
    MixingStencil( const Mesh& mesh, const CutCells& cut, Scalar mix_threshold )
        : alpha( cut.volumeFraction() )
        , normals( cut.wallNormal() )
        , aperture( cut.faceAperture() )
        , physical( mesh.template physicalBoundaryMasks<Space>() )
        , ng( cut.haloWidth() )
        , threshold( mix_threshold )
    {
        for ( std::size_t d = 0; d < NSD; ++d )
            cells[d] = cut.blockCells()[d];
        if ( const auto* values = cut.mixingFractions( threshold ) )
            fractions = *values;
    }

    //! Row-major cell number including just the one-layer donor halo.
    KOKKOS_INLINE_FUNCTION int mixingCell( int i, int j, int k ) const
    {
        const int first = ng - 1;
        const int plane = NSD == 3 ? ( k - first ) * ( cells[1] + 2 ) : 0;
        return ( plane + j - first ) * ( cells[0] + 2 ) + i - first;
    }

    KOKKOS_INLINE_FUNCTION int targets( int cb, int i, int j, int k,
                                        int offsets[][3],
                                        Scalar* weights ) const
    {
        int count = 0;
        const int q = mixingCell( i, j, k );
        if ( fractions( cb, q, NSD ) != 0 )
        {
            for ( int d = 0; d < 3; ++d )
                offsets[0][d] = d < static_cast<int>( NSD )
                                    ? static_cast<int>( fractions( cb, q, d ) )
                                    : 0;
            weights[0] = 1;
            return 1;
        }
        for ( int d = 0; d < static_cast<int>( NSD ); ++d )
        {
            const Scalar w = fractions( cb, q, d );
            if ( w == 0 )
                continue;
            for ( int axis = 0; axis < 3; ++axis )
                offsets[count][axis] = axis == d ? ( w > 0 ? 1 : -1 ) : 0;
            weights[count++] = Kokkos::abs( w );
        }
        return count;
    }

    KOKKOS_INLINE_FUNCTION bool isDonor( int b, int cb, int i, int j, int k,
                                         Scalar fraction ) const
    {
        if ( fraction >= threshold )
            return false;
        if ( fractions.data() )
        {
            const int q = mixingCell( i, j, k );
            for ( int d = 0; d < static_cast<int>( NSD ); ++d )
                if ( fractions( cb, q, d ) != 0 )
                    return true;
            return false;
        }

        // The initial viscous CFL and wall flux precede the first exchange.
        int offsets[NSD][3], count = 0;
        Scalar weights[NSD];
        findMixingTargets<NSD>( b, cb, i, j, k, ng, cells, alpha, normals,
                                aperture, physical, threshold, offsets, weights,
                                count );
        return count > 0;
    }
};

//---------------------------------------------------------------------------//
//! Signed contributions of one non-isolated donor on the local block
//! or its first halo, used when assembling the two sparse stencils.
template <int Dim>
struct MixingDonor
{
    int block, i, j, k;
    int count, offsets[Dim][3];
    Scalar alpha, weights[Dim], recipient_alpha[Dim];
};

//! Build both orientations of the sparse mixing stencil once per geometry
//! and threshold. The first exchange shares donor fractions across ranks,
//! including the signed direction of the concave-corner fallback.
template <class FieldType, class MeshType, class CutMeshType>
static void prepareMixingNeighborhoods(
    FieldType& rhs_out, const MeshType& mesh, const CutMeshType& cut_mesh,
    const Scalar mix_threshold, const typename FieldType::ExecutionSpace& exec )
{
    if ( cut_mesh.mixingFractions( mix_threshold ) )
        return;
    constexpr int dim = FieldType::num_space_dim;
    constexpr int ncons = FieldType::num_components;
    using ExecutionSpace = typename FieldType::ExecutionSpace;
    using FieldMemory = typename FieldType::FieldMemory;
    MixingStencil<dim, FieldMemory> stencil( mesh, cut_mesh, mix_threshold );
    const int ng = stencil.ng;
    const auto bc = stencil.cells;
    int cells = 1;
    for ( int d = 0; d < dim; ++d )
        cells *= bc[d];
    const auto ids = cut_mesh.cutBlockIds();
    const auto alpha = stencil.alpha;
    const auto physical = stencil.physical;
    const auto r = rhs_out.view();
    const auto range = Kokkos::RangePolicy<ExecutionSpace>(
        exec, 0, cut_mesh.numCutBlocks() * cells );

    // The donor owns its stencil. Exchange signed axial weights so
    // recipients across a partition never need a second halo layer to
    // rediscover it. A diagonal fallback has one unit-weight target and a
    // separate flag.
    Kokkos::parallel_for(
        "mixing_fractions", range, KOKKOS_LAMBDA( int index ) {
            const int cb = index / cells, b = ids( cb ), q = index % cells;
            const int i = ng + q % bc[0], j = ng + q / bc[0] % bc[1],
                      k = dim == 3 ? ng + q / ( bc[0] * bc[1] ) : 0;
            const Scalar a = fluidVolume( alpha, cb, i, j, k );
            int targets[dim][3]{}, count = 0;
            Scalar xi[dim]{};
            if ( a > 0 && a < mix_threshold )
                findMixingTargets<dim>( b, cb, i, j, k, ng, bc, alpha,
                                        stencil.normals, stencil.aperture,
                                        physical, mix_threshold, targets, xi,
                                        count );
            for ( int c = 0; c < ncons; ++c )
                mesh::component( r, b, i, j, k, c ) = 0;
            for ( int t = 0; t < count; ++t )
            {
                int axes = 0;
                for ( int d = 0; d < dim; ++d )
                {
                    mesh::component( r, b, i, j, k, d ) +=
                        xi[t] * targets[t][d];
                    axes += targets[t][d] != 0;
                }
                if ( axes > 1 )
                    mesh::component( r, b, i, j, k, dim ) = 1;
            }
        } );
    // All ranks participate, even those without cut blocks.
    rhs_out.fillGhosts( 1, exec );

    int padded = 1;
    for ( int d = 0; d < dim; ++d )
        padded *= bc[d] + 2;
    using Fractions = typename CutMeshType::MixingFractions;
    const Fractions fractions( Kokkos::view_alloc( Kokkos::WithoutInitializing,
                                                   "ibm_mixing_fractions" ),
                               cut_mesh.numCutBlocks(), padded );
    int num_active = 0;
    Kokkos::parallel_reduce(
        "ibm_store_mixing_fractions",
        Kokkos::RangePolicy<ExecutionSpace>( exec, 0,
                                             cut_mesh.numCutBlocks() * padded ),
        KOKKOS_LAMBDA( int index, int& active ) {
            const int cb = index / padded, b = ids( cb ), q = index % padded;
            const int i = ng - 1 + q % ( bc[0] + 2 ),
                      j = ng - 1 + q / ( bc[0] + 2 ) % ( bc[1] + 2 ),
                      k = dim == 3
                              ? ng - 1 + q / ( ( bc[0] + 2 ) * ( bc[1] + 2 ) )
                              : 0;
            // Exterior ghosts have no donor and no initialized RHS.
            // Exclude them once here, before gathering any pools.
            const int pos[3] = { i, j, k };
            const Scalar a = fluidVolume( alpha, cb, i, j, k );
            bool donor = a > 0 && a < mix_threshold;
            for ( int d = 0; d < dim; ++d )
                if ( ( pos[d] < ng && physical( b, 2 * d ) ) ||
                     ( pos[d] >= ng + bc[d] && physical( b, 2 * d + 1 ) ) )
                    donor = false;
            bool has_target = false;
            for ( int d = 0; d <= dim; ++d )
            {
                fractions( cb, q, d ) =
                    donor ? mesh::component( r, b, i, j, k, d ) : 0;
                has_target |= fractions( cb, q, d ) != 0;
            }
            active += has_target;
        },
        num_active );
    stencil.fractions = fractions;

    // Keep the host transfer proportional to the interface. The order of
    // donors is x-fast, matching the original Moore-neighborhood accumulation.
    using Cell = typename CutMeshType::MixingCell;
    using Row = typename CutMeshType::MixingRow;
    using Neighbor = typename CutMeshType::MixingNeighbor;
    using Donor = MixingDonor<dim>;
    Kokkos::View<Donor*, FieldMemory> donors(
        Kokkos::view_alloc( Kokkos::WithoutInitializing, "ibm_donors" ),
        num_active );
    Kokkos::parallel_scan(
        "ibm_active_donors",
        Kokkos::RangePolicy<ExecutionSpace>( exec, 0,
                                             cut_mesh.numCutBlocks() * padded ),
        KOKKOS_LAMBDA( int index, int& offset, bool final_pass ) {
            const int cb = index / padded, q = index % padded;
            bool active = false;
            for ( int d = 0; d < dim; ++d )
                active |= fractions( cb, q, d ) != 0;
            if ( !active )
                return;
            if ( final_pass )
            {
                const int i = ng - 1 + q % ( bc[0] + 2 ),
                          j = ng - 1 + q / ( bc[0] + 2 ) % ( bc[1] + 2 ),
                          k = dim == 3
                                  ? ng - 1 +
                                        q / ( ( bc[0] + 2 ) * ( bc[1] + 2 ) )
                                  : 0;
                auto& donor = donors( offset );
                donor.block = ids( cb );
                donor.i = i;
                donor.j = j;
                donor.k = k;
                donor.alpha = fluidVolume( alpha, cb, i, j, k );
                donor.count = stencil.targets( cb, i, j, k, donor.offsets,
                                               donor.weights );
                for ( int t = 0; t < donor.count; ++t )
                {
                    const auto& shift = donor.offsets[t];
                    const int x = i + shift[0], y = j + shift[1],
                              z = k + shift[2];
                    // A halo donor can point away from this block.
                    if ( x >= ng && x < ng + bc[0] && y >= ng &&
                         y < ng + bc[1] &&
                         ( dim == 2 || ( z >= ng && z < ng + bc[2] ) ) )
                        donor.recipient_alpha[t] =
                            fluidVolume( alpha, cb, x, y, z );
                }
            }
            ++offset;
        } );
    auto host = Kokkos::create_mirror_view( donors );
    Kokkos::deep_copy( exec, host, donors );
    exec.fence();

    // Resolve both halo reads directly to the same-level owner on one rank.
    // If a stencil crosses levels, let the standard AMR exchange supply it.
    const auto& grid = *mesh.globalGrid();
    typename CutMeshType::MixingNeighborhoods neighborhoods;
    neighborhoods.needs_exchange = grid.commSize() > 1;
    const auto owned = [&]( Cell cell )
    {
        return cell.i >= ng && cell.i < ng + bc[0] && cell.j >= ng &&
               cell.j < ng + bc[1] &&
               ( dim == 2 || ( cell.k >= ng && cell.k < ng + bc[2] ) );
    };
    const auto source = [&]( Cell cell )
    {
        if ( owned( cell ) || neighborhoods.needs_exchange )
            return cell;
        int coord[3] = { cell.i, cell.j, cell.k };
        std::array<int, dim> delta{};
        for ( int d = 0; d < dim; ++d )
        {
            delta[d] = ( coord[d] >= ng + bc[d] ) - ( coord[d] < ng );
            coord[d] -= delta[d] * bc[d];
        }
        const auto nb = grid.queryNeighbor( grid.localLeaf( cell.b ), delta );
        if ( nb.kind != Cabana::Grid::AdaptiveNeighborKind::SameLevel )
        {
            neighborhoods.needs_exchange = true;
            return cell;
        }
        return Cell{ grid.globalToLocal( nb.gid ), coord[0], coord[1],
                     coord[2] };
    };

    // Group all incoming fractions by recipient. Isolated slivers have no
    // row, so the volume-normalized divergence remains untouched.
    struct Pool
    {
        Scalar volume;
        std::vector<Neighbor> donors;
    };
    std::map<std::array<int, 4>, Pool> pools;
    std::vector<Row> rows;
    std::vector<Neighbor> neighbors;
    for ( int n = 0; n < num_active; ++n )
    {
        const auto& d = host( n );
        const Cell donor{ d.block, d.i, d.j, d.k };
        const int first = static_cast<int>( neighbors.size() );
        for ( int t = 0; t < d.count; ++t )
        {
            const auto& shift = d.offsets[t];
            const Cell target{ d.block, d.i + shift[0], d.j + shift[1],
                               d.k + shift[2] };
            const Scalar weight = d.weights[t];
            if ( owned( donor ) )
                neighbors.push_back( { source( target ), weight } );
            if ( owned( target ) )
            {
                auto& pool = pools[{ target.b, target.i, target.j, target.k }];
                if ( pool.donors.empty() )
                    pool.volume = d.recipient_alpha[t];
                pool.volume = std::fma( weight, d.alpha, pool.volume );
                pool.donors.push_back( { source( donor ), weight } );
            }
        }
        if ( owned( donor ) )
            rows.push_back(
                { donor, first, static_cast<int>( neighbors.size() ), 0 } );
    }
    neighborhoods.num_donors = static_cast<int>( rows.size() );
    for ( const auto& [target, pool] : pools )
    {
        const int first = static_cast<int>( neighbors.size() );
        neighbors.insert( neighbors.end(), pool.donors.begin(),
                          pool.donors.end() );
        rows.push_back( { { target[0], target[1], target[2], target[3] },
                          first,
                          static_cast<int>( neighbors.size() ),
                          pool.volume } );
    }

    neighborhoods.rows = decltype( neighborhoods.rows )(
        Kokkos::view_alloc( Kokkos::WithoutInitializing, "ibm_mixing_rows" ),
        rows.size() );
    neighborhoods.neighbors = decltype( neighborhoods.neighbors )(
        Kokkos::view_alloc( Kokkos::WithoutInitializing,
                            "ibm_mixing_neighbors" ),
        neighbors.size() );
    Kokkos::deep_copy(
        neighborhoods.rows,
        Kokkos::View<const Row*, Kokkos::HostSpace, Kokkos::MemoryUnmanaged>(
            rows.data(), rows.size() ) );
    Kokkos::deep_copy( neighborhoods.neighbors,
                       Kokkos::View<const Neighbor*, Kokkos::HostSpace,
                                    Kokkos::MemoryUnmanaged>(
                           neighbors.data(), neighbors.size() ) );
    cut_mesh.setMixingNeighborhoods( mix_threshold, fractions, neighborhoods );
}

//---------------------------------------------------------------------------//
//! Apply conservative volume-weighted redistribution. A donor i assigns
//! fractions xi_ij of its extensive state and volume to regular neighbors j.
//! Each j receives ONE pool P_j = (W_j + sum xi_ij W_i) /
//! (alpha_j + sum xi_ij alpha_i). Returning sum xi_ij P_j to i preserves
//! sum alpha U exactly, even with overlapping neighborhoods. Positive pools
//! imply positive donor states by convexity. The RK acceptance test rejects
//! the entire step if a pool or isolated cell is inadmissible.
//! The divergence already supplies the unmixed RHS outside these rows.
template <class FieldType, class CutMeshType>
static void
applyConservativeMixing( FieldType& rhs_out, const FieldType& state,
                         FieldType& tentative_w, const CutMeshType& cut_mesh,
                         TimeStep dt,
                         const typename FieldType::ExecutionSpace& exec )
{
    constexpr int ncons = FieldType::num_components;
    using Range = Kokkos::RangePolicy<
        typename FieldType::ExecutionSpace,
        Kokkos::Experimental::WorkItemProperty::HintLightWeight_t>;
    const auto& stencil = cut_mesh.mixingNeighborhoods();
    const auto rows = stencil.rows;
    const auto neighbors = stencil.neighbors;
    const auto u = state.view(), w = tentative_w.view(), r = rhs_out.view();
    if ( stencil.needs_exchange )
        tentative_w.fillGhosts( 1, exec );

    if ( rows.extent_int( 0 ) > stencil.num_donors )
        Kokkos::parallel_for(
            "mixing_pools",
            Range( exec, stencil.num_donors, rows.extent_int( 0 ) ),
            KOKKOS_LAMBDA( int index ) {
                const auto row = rows( index );
                const auto cell = row.cell;
                Scalar total[ncons];
                for ( int c = 0; c < ncons; ++c )
                    total[c] =
                        mesh::component( w, cell.b, cell.i, cell.j, cell.k, c );
                for ( int m = row.first; m < row.last; ++m )
                {
                    const auto donor = neighbors( m ).cell;
                    const Scalar weight = neighbors( m ).weight;
                    for ( int c = 0; c < ncons; ++c )
                        total[c] +=
                            weight * mesh::component( w, donor.b, donor.i,
                                                      donor.j, donor.k, c );
                }
                for ( int c = 0; c < ncons; ++c )
                {
                    const Scalar average = total[c] / row.volume;
                    mesh::component( w, cell.b, cell.i, cell.j, cell.k, c ) =
                        average;
                    mesh::component( r, cell.b, cell.i, cell.j, cell.k, c ) =
                        ( average - mesh::component( u, cell.b, cell.i, cell.j,
                                                     cell.k, c ) ) /
                        dt;
                }
            } );

    if ( stencil.needs_exchange )
        tentative_w.fillGhosts( 1, exec );

    if ( stencil.num_donors > 0 )
        Kokkos::parallel_for(
            "mixing_return", Range( exec, 0, stencil.num_donors ),
            KOKKOS_LAMBDA( int index ) {
                const auto row = rows( index );
                const auto cell = row.cell;
                Scalar mixed[ncons]{};
                for ( int m = row.first; m < row.last; ++m )
                {
                    const auto pool = neighbors( m ).cell;
                    const Scalar weight = neighbors( m ).weight;
                    for ( int c = 0; c < ncons; ++c )
                        mixed[c] +=
                            weight * mesh::component( w, pool.b, pool.i, pool.j,
                                                      pool.k, c );
                }
                for ( int c = 0; c < ncons; ++c )
                    mesh::component( r, cell.b, cell.i, cell.j, cell.k, c ) =
                        ( mixed[c] - mesh::component( u, cell.b, cell.i, cell.j,
                                                      cell.k, c ) ) /
                        dt;
            } );
}

} // namespace ibm
} // namespace heliosk

#endif // end HELIOSK_IBM_CONSERVATIVE_MIXING_HPP

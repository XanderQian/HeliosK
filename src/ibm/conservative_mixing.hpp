//---------------------------------------------------------------------------//
/*!
  \file conservative_mixing.hpp
  \brief Atomic-free gather conservative mixing for small cut cells.

  Distribute each small volume over its normal-aligned neighbors before
  returning the resulting conservative neighborhood averages.
*/
#ifndef HELIOSK_IBM_CONSERVATIVE_MIXING_HPP
#define HELIOSK_IBM_CONSERVATIVE_MIXING_HPP

#include <Kokkos_Core.hpp>

#include "ibm/cut_cell_mesh.hpp"
#include "math/precision.hpp"
#include "mesh/field.hpp"
#include "model/euler_model.hpp"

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
//! Apply conservative volume-weighted redistribution. A donor i assigns
//! fractions xi_ij of its extensive state and volume to regular neighbors j.
//! Each j receives ONE pool P_j = (W_j + sum xi_ij W_i) /
//! (alpha_j + sum xi_ij alpha_i). Returning sum xi_ij P_j to i preserves
//! sum alpha U exactly, even with overlapping neighborhoods. Positive pools
//! imply positive donor states by convexity. The RK acceptance test rejects
//! the entire step if a pool or isolated cell is inadmissible.
template <class ModelType, class FieldType, class MeshType, class CutMeshType>
    requires model::EulerFluxModel<ModelType>
// NVCC stores the extended-lambda copy functions per translation unit.
// Keep their callers local when both a test and the solver instantiate them.
static void
applyConservativeMixing( FieldType& rhs_out, const FieldType& state,
                         FieldType& tentative_w, const MeshType& mesh,
                         const CutMeshType& cut_mesh,
                         const typename ModelType::Params&, const Scalar dt,
                         const Scalar mix_threshold )
{
    if ( dt <= 0 )
        return;
    constexpr int dim = FieldType::num_space_dim;
    constexpr int ncons = ModelType::ncons();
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
    const auto u = state.view(), w = tentative_w.view(), r = rhs_out.view();
    const auto range = Kokkos::RangePolicy<ExecutionSpace>(
        0, cut_mesh.numCutBlocks() * cells );

    // Reuse the cut-block RHS for the initial collective exchange. The
    // geometry stores only the one-layer neighborhood on cut blocks.
    if ( !cut_mesh.mixingFractions( mix_threshold ) )
    {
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
                                            physical, mix_threshold, targets,
                                            xi, count );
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
        rhs_out.fillGhosts( 1 );

        int padded = 1;
        for ( int d = 0; d < dim; ++d )
            padded *= bc[d] + 2;
        using Fractions = typename CutMeshType::MixingFractions;
        const Fractions fractions(
            Kokkos::view_alloc( Kokkos::WithoutInitializing,
                                "ibm_mixing_fractions" ),
            cut_mesh.numCutBlocks(), padded );
        Kokkos::parallel_for(
            "ibm_store_mixing_fractions",
            Kokkos::RangePolicy<ExecutionSpace>( 0, cut_mesh.numCutBlocks() *
                                                        padded ),
            KOKKOS_LAMBDA( int index ) {
                const int cb = index / padded, b = ids( cb ),
                          q = index % padded;
                const int i = ng - 1 + q % ( bc[0] + 2 ),
                          j = ng - 1 + q / ( bc[0] + 2 ) % ( bc[1] + 2 ),
                          k = dim == 3
                                  ? ng - 1 +
                                        q / ( ( bc[0] + 2 ) * ( bc[1] + 2 ) )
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
                for ( int d = 0; d <= dim; ++d )
                    fractions( cb, q, d ) =
                        donor ? mesh::component( r, b, i, j, k, d ) : 0;
            } );
        cut_mesh.setMixingFractions( mix_threshold, fractions );
        stencil.fractions = fractions;
    }
    const auto fractions = stencil.fractions;

    // Only regular cells write W. Their stencil reads W only from donors.
    Kokkos::parallel_for(
        "mixing_pools", range, KOKKOS_LAMBDA( int index ) {
            const int cb = index / cells, b = ids( cb ), q = index % cells;
            const int i = ng + q % bc[0], j = ng + q / bc[0] % bc[1],
                      k = dim == 3 ? ng + q / ( bc[0] * bc[1] ) : 0;
            Scalar volume = fluidVolume( alpha, cb, i, j, k );
            if ( volume <= 0 || volume < mix_threshold )
                return;
            Scalar total[ncons];
            for ( int c = 0; c < ncons; ++c )
                total[c] = mesh::component( w, b, i, j, k, c );
            for ( int dz = dim == 3 ? -1 : 0; dz <= ( dim == 3 ? 1 : 0 ); ++dz )
                for ( int dy = -1; dy <= 1; ++dy )
                    for ( int dx = -1; dx <= 1; ++dx )
                    {
                        const int shift[3] = { dx, dy, dz };
                        const int x = i + dx, y = j + dy, z = k + dz;
                        const Scalar a = fluidVolume( alpha, cb, x, y, z );
                        if ( a <= 0 || a >= mix_threshold )
                            continue;
                        const int donor = stencil.mixingCell( x, y, z );
                        const bool diagonal = fractions( cb, donor, dim ) != 0;
                        int axes = 0;
                        Scalar fraction = 0;
                        for ( int d = 0; d < dim; ++d )
                        {
                            const Scalar weight = fractions( cb, donor, d );
                            if ( diagonal && weight != -shift[d] )
                            {
                                fraction = 0;
                                break;
                            }
                            if ( shift[d] != 0 )
                            {
                                ++axes;
                                fraction = -shift[d] * weight;
                            }
                        }
                        if ( fraction <= 0 || ( !diagonal && axes != 1 ) )
                            continue;
                        volume += fraction * a;
                        for ( int c = 0; c < ncons; ++c )
                            total[c] +=
                                fraction * mesh::component( w, b, x, y, z, c );
                    }
            for ( int c = 0; c < ncons; ++c )
                mesh::component( w, b, i, j, k, c ) = total[c] / volume;
        } );
    tentative_w.fillGhosts( 1 );

    Kokkos::parallel_for(
        "mixing_return", range, KOKKOS_LAMBDA( int index ) {
            const int cb = index / cells, b = ids( cb ), q = index % cells;
            const int i = ng + q % bc[0], j = ng + q / bc[0] % bc[1],
                      k = dim == 3 ? ng + q / ( bc[0] * bc[1] ) : 0;
            const Scalar a = fluidVolume( alpha, cb, i, j, k );
            if ( a <= 0 )
                return;
            int targets[dim][3]{}, count = 0;
            Scalar xi[dim]{};
            if ( a < mix_threshold )
                count = stencil.targets( cb, i, j, k, targets, xi );
            for ( int c = 0; c < ncons; ++c )
            {
                Scalar mixed = 0;
                if ( count == 0 )
                {
                    mixed = mesh::component( w, b, i, j, k, c );
                    if ( a < mix_threshold )
                        mixed /= a;
                }
                for ( int t = 0; t < count; ++t )
                    mixed += xi[t] * mesh::component( w, b, i + targets[t][0],
                                                      j + targets[t][1],
                                                      k + targets[t][2], c );
                mesh::component( r, b, i, j, k, c ) =
                    ( mixed - mesh::component( u, b, i, j, k, c ) ) / dt;
            }
        } );
}

} // namespace ibm
} // namespace heliosk

#endif // end HELIOSK_IBM_CONSERVATIVE_MIXING_HPP

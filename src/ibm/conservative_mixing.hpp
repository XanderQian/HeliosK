#ifndef HELIOSK_IBM_CONSERVATIVE_MIXING_HPP
#define HELIOSK_IBM_CONSERVATIVE_MIXING_HPP

#include <Kokkos_Core.hpp>

#include "ibm/cut_cell_mesh.hpp"
#include "model/euler_model.hpp"
#include "types.hpp"

namespace heliosk
{
namespace ibm
{

//---------------------------------------------------------------------------//
/*!
  \file conservative_mixing.hpp
  \brief Atomic-free gather conservative mixing for small cut cells.

  Implements Hu et al. (2006) / Meyer et al. (2010) conservative mixing over
  CutBlocks without unstructured merge graphs or atomic additions:
    - Outgoing terms for cells with 0 < alpha < mix_threshold cancel alpha
      analytically, avoiding division by tiny volume fractions.
    - Recipient cells gather incoming exchanges symmetrically by calling the
      identical pure target-selection function on small Moore neighbors,
      enforcing exact discrete conservation across blocks and MPI ranks.
*/
namespace impl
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
        #if HELIOSK_DIM == 3
            return alpha_v( cb, ii, jj, kk );
        #else
            return alpha_v( cb, ii, jj );
        #endif
    };

    Scalar a_self = getAlpha( i, j, k );
    num_targets = 0;

    Scalar raw_w[dim_int]{};
    Scalar sum_w = Scalar( 0.0 );
    for ( int d = 0; d < dim_int; ++d )
    {
        Scalar nd = Scalar( 0.0 );
        #if HELIOSK_DIM == 3
            nd = wnorm_v( cb, i, j, k, d );
        #else
            nd = wnorm_v( cb, i, j, d );
        #endif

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
        #if HELIOSK_DIM == 3
            beta = ap_v( cb, fi, fj, fk, d );
        #else
            beta = ap_v( cb, fi, fj, d );
        #endif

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
    // volume fraction strictly exceeding alpha_self to keep target graph DAG.
    num_targets = 0;
    Scalar best_alpha = a_self;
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
                if ( aj > best_alpha )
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

} // namespace impl

//---------------------------------------------------------------------------//
//! Apply conservative mixing to produce RHS (U_mixed - U_stage) / dt on
//! owned cells of CutBlocks without atomic operations.
template <class ModelType, class FieldType, class MeshType, class CutMeshType>
    requires model::UsesEulerFlux<ModelType>::value
void applyConservativeMixing( FieldType& rhs_out, const FieldType& state,
                              const FieldType& tentative_w,
                              const MeshType& mesh, const CutMeshType& cut_mesh,
                              const typename ModelType::Params& params,
                              const Scalar dt, const Scalar mix_threshold )
{
    constexpr std::size_t NSD = FieldType::num_space_dim;
    constexpr int dim_int = static_cast<int>( NSD );
    constexpr int ncons = ModelType::ncons();
    constexpr int nprim = ModelType::nprim();
    using PIdx = typename ModelType::PIdx;
    using exec_space = typename FieldType::execution_space;
    using mem_space = typename FieldType::memory_space;

    const int ncb = cut_mesh.numCutBlocks();
    if ( ncb == 0 || dt <= Scalar( 0.0 ) )
        return;

    const int ng = cut_mesh.haloWidth();
    const auto& block_cells = cut_mesh.blockCells();
    Kokkos::Array<int, dim_int> bc{};
    for ( int d = 0; d < dim_int; ++d )
        bc[d] = block_cells[d];

    const auto cut_ids = cut_mesh.cutBlockIds();
    const auto alpha_v = cut_mesh.volumeFraction();
    const auto wnorm_v = cut_mesh.wallNormal();
    const auto ap_v = cut_mesh.faceAperture();
    const auto phys_bc = mesh.template physicalBoundaryMasks<mem_space>();

    const auto u_view = state.view();
    const auto w_view = tentative_w.view();
    const auto r_view = rhs_out.view();
    const Scalar inv_dt = Scalar( 1.0 ) / dt;

    auto runCell =
        KOKKOS_LAMBDA( const int cb, const int i, const int j, const int k )
    {
        const int b = cut_ids( cb );

        auto getAlpha = [&]( const int ii, const int jj, const int kk )
        {
            #if HELIOSK_DIM == 3
                return alpha_v( cb, ii, jj, kk );
            #else
                return alpha_v( cb, ii, jj );
            #endif
        };

        auto readU =
            [&]( const int ii, const int jj, const int kk, Scalar* out )
        {
            for ( int m = 0; m < ncons; ++m )
            {
                #if HELIOSK_DIM == 3
                    out[m] = u_view( b, ii, jj, kk, m );
                #else
                    out[m] = u_view( b, ii, jj, m );
                #endif
            }
        };

        auto readW =
            [&]( const int ii, const int jj, const int kk, Scalar* out )
        {
            for ( int m = 0; m < ncons; ++m )
            {
                #if HELIOSK_DIM == 3
                    out[m] = w_view( b, ii, jj, kk, m );
                #else
                    out[m] = w_view( b, ii, jj, m );
                #endif
            }
        };

        auto writeRhs = [&]( const Scalar* rhs_cell )
        {
            for ( int m = 0; m < ncons; ++m )
            {
                #if HELIOSK_DIM == 3
                    r_view( b, i, j, k, m ) = rhs_cell[m];
                #else
                    r_view( b, i, j, m ) = rhs_cell[m];
                #endif
            }
        };

        const Scalar alpha_i = getAlpha( i, j, k );
        if ( alpha_i <= Scalar( 0.0 ) )
        {
            Scalar zero_r[ncons]{};
            writeRhs( zero_r );
            return;
        }

        Scalar U_i[ncons], W_i[ncons];
        readU( i, j, k, U_i );
        readW( i, j, k, W_i );

        Scalar U_mixed[ncons]{};
        if ( alpha_i < mix_threshold )
        {
            int targets_off[dim_int][3]{};
            Scalar xi[dim_int]{};
            int ntargets = 0;
            impl::findMixingTargets<NSD>( b, cb, i, j, k, ng, bc, alpha_v,
                                          wnorm_v, ap_v, phys_bc, mix_threshold,
                                          targets_off, xi, ntargets );

            if ( ntargets > 0 )
            {
                for ( int t = 0; t < ntargets; ++t )
                {
                    const int jx = i + targets_off[t][0];
                    const int jy = j + targets_off[t][1];
                    const int jz = k + targets_off[t][2];
                    const Scalar alpha_j = getAlpha( jx, jy, jz );
                    Scalar W_j[ncons];
                    readW( jx, jy, jz, W_j );
                    const Scalar denom = alpha_j + alpha_i * xi[t];
                    const Scalar scale = xi[t] / denom;
                    for ( int m = 0; m < ncons; ++m )
                        U_mixed[m] += scale * ( xi[t] * W_i[m] + W_j[m] );
                }
            }
            else if ( alpha_i > Scalar( 1.0e-12 ) )
            {
                const Scalar inv_a = Scalar( 1.0 ) / alpha_i;
                for ( int m = 0; m < ncons; ++m )
                    U_mixed[m] = W_i[m] * inv_a;
            }
            else
            {
                for ( int m = 0; m < ncons; ++m )
                    U_mixed[m] = U_i[m];
            }
        }
        else
        {
            const Scalar inv_a = Scalar( 1.0 ) / alpha_i;
            for ( int m = 0; m < ncons; ++m )
                U_mixed[m] = W_i[m] * inv_a;
        }

        // Gather incoming exchanges from any small Moore neighbor k targeting
        // i.
        Scalar incoming_w[ncons]{};
        bool has_incoming = false;
        const int kz_min = ( NSD == 3 ) ? -1 : 0;
        const int kz_max = ( NSD == 3 ) ? 1 : 0;
        for ( int dz = kz_min; dz <= kz_max; ++dz )
        {
            #if HELIOSK_DIM == 3
                if ( ( dz < 0 && i >= 0 && k <= ng && phys_bc( b, 4 ) != 0 ) ||
                     ( dz > 0 && k >= ng + bc[2] - 1 && phys_bc( b, 5 ) != 0 ) )
                {
                    continue;
                }
            #endif
            for ( int dy = -1; dy <= 1; ++dy )
            {
                if ( ( dy < 0 && j <= ng && phys_bc( b, 2 ) != 0 ) ||
                     ( dy > 0 && j >= ng + bc[1] - 1 && phys_bc( b, 3 ) != 0 ) )
                {
                    continue;
                }
                for ( int dx = -1; dx <= 1; ++dx )
                {
                    if ( dx == 0 && dy == 0 && dz == 0 )
                        continue;
                    if ( ( dx < 0 && i <= ng && phys_bc( b, 0 ) != 0 ) ||
                         ( dx > 0 && i >= ng + bc[0] - 1 &&
                           phys_bc( b, 1 ) != 0 ) )
                    {
                        continue;
                    }

                    const int ki = i + dx;
                    const int kj = j + dy;
                    const int kk = k + dz;
                    const Scalar alpha_k = getAlpha( ki, kj, kk );
                    if ( alpha_k <= Scalar( 0.0 ) || alpha_k >= mix_threshold )
                        continue;

                    int k_targets[dim_int][3]{};
                    Scalar k_xi[dim_int]{};
                    int k_ntargets = 0;
                    impl::findMixingTargets<NSD>(
                        b, cb, ki, kj, kk, ng, bc, alpha_v, wnorm_v, ap_v,
                        phys_bc, mix_threshold, k_targets, k_xi, k_ntargets );

                    for ( int t = 0; t < k_ntargets; ++t )
                    {
                        if ( ki + k_targets[t][0] == i &&
                             kj + k_targets[t][1] == j &&
                             kk + k_targets[t][2] == k )
                        {
                            Scalar W_k[ncons];
                            readW( ki, kj, kk, W_k );
                            const Scalar factor =
                                k_xi[t] / ( alpha_i + alpha_k * k_xi[t] );
                            for ( int m = 0; m < ncons; ++m )
                            {
                                incoming_w[m] += factor * ( alpha_i * W_k[m] -
                                                            alpha_k * W_i[m] );
                            }
                            has_incoming = true;
                        }
                    }
                }
            }
        }

        if ( has_incoming )
        {
            const Scalar inv_a = Scalar( 1.0 ) / alpha_i;
            for ( int m = 0; m < ncons; ++m )
                U_mixed[m] += incoming_w[m] * inv_a;
        }

        // Positivity safety guard on final mixed state.
        Scalar P_chk[nprim]{};
        ModelType::consToPrim( U_mixed, P_chk, params );
        if ( !Kokkos::isfinite( P_chk[PIdx::rho] ) ||
             !Kokkos::isfinite( P_chk[PIdx::p] ) ||
             P_chk[PIdx::rho] <= Scalar( 1.0e-13 ) ||
             P_chk[PIdx::p] <= Scalar( 1.0e-13 ) )
        {
            for ( int m = 0; m < ncons; ++m )
                U_mixed[m] = U_i[m];
        }

        Scalar rhs_cell[ncons];
        for ( int m = 0; m < ncons; ++m )
            rhs_cell[m] = ( U_mixed[m] - U_i[m] ) * inv_dt;
        writeRhs( rhs_cell );
    };

    #if HELIOSK_DIM == 3
        Kokkos::parallel_for(
            "ibm_conservative_mixing_3d",
            Kokkos::MDRangePolicy<exec_space, Kokkos::Rank<4>>(
                { 0, ng, ng, ng },
                { ncb, ng + bc[0], ng + bc[1], ng + bc[2] } ),
            KOKKOS_LAMBDA( const int cb, const int i, const int j,
                           const int k ) { runCell( cb, i, j, k ); } );
    #else
        Kokkos::parallel_for(
            "ibm_conservative_mixing_2d",
            Kokkos::MDRangePolicy<exec_space, Kokkos::Rank<3>>(
                { 0, ng, ng }, { ncb, ng + bc[0], ng + bc[1] } ),
            KOKKOS_LAMBDA( const int cb, const int i, const int j ) {
                runCell( cb, i, j, 0 );
            } );
    #endif
}

} // namespace ibm
} // namespace heliosk

#endif // end HELIOSK_IBM_CONSERVATIVE_MIXING_HPP

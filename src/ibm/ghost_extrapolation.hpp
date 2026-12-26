//---------------------------------------------------------------------------//
/*!
  \file ghost_extrapolation.hpp
  \brief GPU-friendly layer-by-layer solid ghost extrapolation for high-order
  cut-cell reconstruction.

  Separates extrapolation into two explicit passes so high-order stencils near
  embedded walls avoid double-reflection corruption and moving-boundary refresh
  cells can later reuse the unflipped fluid extrapolation directly:

    1. Layer-by-layer upwind normal extrapolation (l = 1 .. num_solid_ghost)
       of unflipped fluid primitives from active cells (layer < l) into solid
       ghost cells, syncing inter-block halos after each layer.
    2. Single-pass velocity reflection (normal for slip, all components for
       no-slip) across all ghost layers, preserving rho and E, followed by
       one final halo synchronization.
*/
#ifndef HELIOSK_IBM_GHOST_EXTRAPOLATION_HPP
#define HELIOSK_IBM_GHOST_EXTRAPOLATION_HPP

#include <Kokkos_Core.hpp>

#include "ibm/cut_cell_mesh.hpp"
#include "ibm/ibm_config.hpp"
#include "math/precision.hpp"
#include "mesh/field.hpp"
#include "model/euler_model.hpp"

namespace heliosk
{
namespace ibm
{
//---------------------------------------------------------------------------//
//! Give solid cells a finite reference state before ghost extrapolation.
template <model::EulerFluxModel ModelType, class FieldType, class CutMeshType>
void fillSolidReferenceState( FieldType& field, const CutMeshType& cut_mesh,
                              const typename ModelType::Params& params )
{
    if ( !cut_mesh.isActive() )
        return;

    constexpr auto space_dim = FieldType::num_space_dim;
    constexpr int ncons = ModelType::ncons();
    constexpr int nprim = ModelType::nprim();
    Scalar reference_primitive[nprim]{};
    reference_primitive[ModelType::PrimitiveIndex::rho] = Scalar( 1.0 );
    reference_primitive[ModelType::PrimitiveIndex::p] = Scalar( 1.0 );
    Kokkos::Array<Scalar, ncons> reference{};
    ModelType::primToCons( reference_primitive, reference.data(), params );

    // Only pure-solid and intersected blocks need interior solid states.
    const auto solid_ids = cut_mesh.pureSolidBlockIds();
    const auto cut_ids = cut_mesh.cutBlockIds();
    const auto alpha = cut_mesh.volumeFraction();
    const int solid_count = cut_mesh.numPureSolidBlocks();
    const int count = solid_count + cut_mesh.numCutBlocks();
    if ( count == 0 )
        return;
    const auto state = field.view();
    const int ng = cut_mesh.haloWidth();
    Kokkos::Array<int, space_dim + 1> low{}, high{};
    high[0] = count;
    for ( std::size_t d = 0; d < space_dim; ++d )
    {
        low[d + 1] = ng;
        high[d + 1] = ng + cut_mesh.blockCells()[d];
    }
    using SolidCells = Kokkos::MDRangePolicy<typename FieldType::ExecutionSpace,
                                             Kokkos::Rank<space_dim + 1>,
                                             Kokkos::IndexType<int>>;
    Kokkos::parallel_for(
        "solid_reference_state", SolidCells( low, high ),
        KOKKOS_LAMBDA( int index, int i, int j, int k = 0 ) {
            const int cut = index - solid_count;
            if ( cut >= 0 && !( fluidVolume( alpha, cut, i, j, k ) <= 0 ) )
                return;
            const int b = cut < 0 ? solid_ids( index ) : cut_ids( cut );
            for ( int c = 0; c < ncons; ++c )
                mesh::component( state, b, i, j, k, c ) = reference[c];
        } );
}

//---------------------------------------------------------------------------//
//! Copy the next layer's stencil or the reflected wall into neighboring halos.
template <class FieldType, class CutMeshType, class SyncFn>
void exchangeSolidGhosts( FieldType& state, const CutMeshType& cut_mesh,
                          int layer, SyncFn&& sync_halo,
                          const typename FieldType::ExecutionSpace& exec )
{
    constexpr auto NSD = FieldType::num_space_dim;
    constexpr int ncons = FieldType::num_components;
    using LayerRange = Kokkos::RangePolicy<
        typename FieldType::ExecutionSpace,
        Kokkos::Experimental::WorkItemProperty::HintLightWeight_t>;
    const auto u_view = state.view();
    const auto* next = cut_mesh.solidGhostDonors( layer );
    if ( !next )
        sync_halo( state );
    else if ( next->extent( 0 ) )
    {
        const auto donors = *next;
        Kokkos::parallel_for(
            "ibm_extrapolation_halo", LayerRange( exec, 0, donors.extent( 0 ) ),
            KOKKOS_LAMBDA( int n ) {
                const int kz = NSD == 3 ? donors( n, 0, 3 ) : 0;
                const int sz = NSD == 3 ? donors( n, 1, 3 ) : 0;
                for ( int c = 0; c < ncons; ++c )
                    mesh::component( u_view, donors( n, 0, 0 ),
                                     donors( n, 0, 1 ), donors( n, 0, 2 ), kz,
                                     c ) =
                        mesh::component( u_view, donors( n, 1, 0 ),
                                         donors( n, 1, 1 ), donors( n, 1, 2 ),
                                         sz, c );
            } );
    }
}

//---------------------------------------------------------------------------//
//! Extrapolate unflipped fluid primitives into owned solid ghost layers 1..Ng.
template <class ModelType, class FieldType, class CutMeshType, class SyncFn>
    requires model::EulerFluxModel<ModelType>
void extrapolateFluidPrimitives(
    FieldType& state, const CutMeshType& cut_mesh,
    const typename ModelType::Params& params, const ExtrapolationOrder order,
    SyncFn&& sync_halo, const typename FieldType::ExecutionSpace& exec = {} )
{
    constexpr std::size_t NSD = FieldType::num_space_dim;
    constexpr int dim_int = static_cast<int>( NSD );
    constexpr int ncons = ModelType::ncons();
    constexpr int nprim = ModelType::nprim();
    using PrimitiveIndex = typename ModelType::PrimitiveIndex;
    using ExecutionSpace = typename FieldType::ExecutionSpace;
    using LayerRange = Kokkos::RangePolicy<
        ExecutionSpace,
        Kokkos::Experimental::WorkItemProperty::HintLightWeight_t>;

    const int nlayers = cut_mesh.numSolidGhost();
    if ( !cut_mesh.isActive() || nlayers <= 0 )
        return;

    const auto& offsets = cut_mesh.solidGhostLayerOffsets();
    const auto coords_v = cut_mesh.solidGhostCellCoords();
    const auto cut_ids = cut_mesh.cutBlockIds();
    const auto layer_v = cut_mesh.ghostLayer();
    const auto wnorm_v = cut_mesh.wallNormal();
    const auto u_view = state.view();
    const int ng = cut_mesh.haloWidth();
    const auto& bc = cut_mesh.blockCells();
    const int nx_tot = bc[0] + 2 * ng;
    const int ny_tot = bc[1] + 2 * ng;
    const int nz_tot = ( NSD == 3 ) ? ( bc[2] + 2 * ng ) : 1;
    const bool use_linear = ( order == ExtrapolationOrder::Linear && ng >= 2 );

    for ( int l = 1; l <= nlayers; ++l )
    {
        const int begin =
            ( l - 1 < static_cast<int>( offsets.size() ) ) ? offsets[l - 1] : 0;
        const int end =
            ( l < static_cast<int>( offsets.size() ) ) ? offsets[l] : begin;

        if ( end > begin )
        {
            Kokkos::parallel_for(
                "ibm_extrapolate_fluid_layer", LayerRange( exec, begin, end ),
                KOKKOS_LAMBDA( const int idx ) {
                    // NVCC requires capture before the first if constexpr.
                    (void)wnorm_v;
                    (void)layer_v;
                    (void)u_view;
                    const int cb = coords_v( idx, 0 );
                    const int b = cut_ids( cb );
                    const int i = coords_v( idx, 1 );
                    const int j = coords_v( idx, 2 );
                    const int k = ( NSD == 3 ) ? coords_v( idx, 3 ) : 0;

                    Scalar n[dim_int]{};
                    for ( int d = 0; d < dim_int; ++d )
                    {
                        if constexpr ( NSD == 3 )
                            n[d] = wnorm_v( cb, i, j, k, d );
                        else
                            n[d] = wnorm_v( cb, i, j, d );
                    }

                    Scalar P_const[nprim]{};
                    Scalar w_sum = Scalar( 0.0 );

                    // Primary: upwind axial donors weighted by |n[d]|.
                    for ( int d = 0; d < dim_int; ++d )
                    {
                        const Scalar abs_nd = Kokkos::fabs( n[d] );
                        if ( abs_nd <= Scalar( 1.0e-12 ) )
                            continue;
                        const int s = ( n[d] >= Scalar( 0.0 ) ) ? 1 : -1;
                        const int ni = i + ( d == 0 ? s : 0 );
                        const int nj = j + ( d == 1 ? s : 0 );
                        const int nk = k + ( d == 2 ? s : 0 );
                        int nl = -1;
                        if constexpr ( NSD == 3 )
                            nl = layer_v( cb, ni, nj, nk );
                        else
                            nl = layer_v( cb, ni, nj );

                        if ( nl >= 0 && nl < l )
                        {
                            Scalar C[ncons], P[nprim];
                            for ( int m = 0; m < ncons; ++m )
                            {
                                if constexpr ( NSD == 3 )
                                    C[m] = u_view( b, ni, nj, nk, m );
                                else
                                    C[m] = u_view( b, ni, nj, m );
                            }
                            ModelType::consToPrim( C, P, params );
                            for ( int m = 0; m < nprim; ++m )
                                P_const[m] += abs_nd * P[m];
                            w_sum += abs_nd;
                        }
                    }

                    // Fallback for sharp concave corners: Moore neighborhood.
                    if ( w_sum <= Scalar( 1.0e-12 ) )
                    {
                        const int kmin = ( NSD == 3 ) ? -1 : 0;
                        const int kmax = ( NSD == 3 ) ? 1 : 0;
                        for ( int dz = kmin; dz <= kmax; ++dz )
                            for ( int dy = -1; dy <= 1; ++dy )
                                for ( int dx = -1; dx <= 1; ++dx )
                                {
                                    if ( dx == 0 && dy == 0 && dz == 0 )
                                        continue;
                                    const int ni = i + dx;
                                    const int nj = j + dy;
                                    const int nk = k + dz;
                                    int nl = -1;
                                    if constexpr ( NSD == 3 )
                                        nl = layer_v( cb, ni, nj, nk );
                                    else
                                        nl = layer_v( cb, ni, nj );

                                    if ( nl < 0 || nl >= l )
                                        continue;

                                    const Scalar dlen =
                                        Kokkos::sqrt( static_cast<Scalar>(
                                            dx * dx + dy * dy + dz * dz ) );
                                    const Scalar align =
                                        ( static_cast<Scalar>( dx ) * n[0] +
                                          static_cast<Scalar>( dy ) * n[1] +
                                          ( NSD == 3
                                                ? static_cast<Scalar>( dz ) *
                                                      n[2]
                                                : Scalar( 0.0 ) ) ) /
                                        dlen;
                                    const Scalar w =
                                        Kokkos::fmax( align, Scalar( 0.0 ) ) +
                                        Scalar( 1.0e-6 );
                                    Scalar C[ncons], P[nprim];
                                    for ( int m = 0; m < ncons; ++m )
                                    {
                                        if constexpr ( NSD == 3 )
                                            C[m] = u_view( b, ni, nj, nk, m );
                                        else
                                            C[m] = u_view( b, ni, nj, m );
                                    }
                                    ModelType::consToPrim( C, P, params );
                                    for ( int m = 0; m < nprim; ++m )
                                        P_const[m] += w * P[m];
                                    w_sum += w;
                                }
                    }

                    if ( w_sum > Scalar( 0.0 ) )
                    {
                        const Scalar inv_w = Scalar( 1.0 ) / w_sum;
                        for ( int m = 0; m < nprim; ++m )
                            P_const[m] *= inv_w;
                    }
                    else
                    {
                        Scalar C[ncons];
                        for ( int m = 0; m < ncons; ++m )
                        {
                            if constexpr ( NSD == 3 )
                                C[m] = u_view( b, i, j, k, m );
                            else
                                C[m] = u_view( b, i, j, m );
                        }
                        ModelType::consToPrim( C, P_const, params );
                    }

                    Scalar P_final[nprim];
                    for ( int m = 0; m < nprim; ++m )
                        P_final[m] = P_const[m];

                    // Optional second-order limited linear extrapolation.
                    if ( use_linear )
                    {
                        Scalar P_lin[nprim]{};
                        Scalar lin_w = Scalar( 0.0 );
                        for ( int d = 0; d < dim_int; ++d )
                        {
                            const Scalar abs_nd = Kokkos::fabs( n[d] );
                            if ( abs_nd <= Scalar( 1.0e-12 ) )
                                continue;
                            const int s = ( n[d] >= Scalar( 0.0 ) ) ? 1 : -1;
                            const int i1 = i + ( d == 0 ? s : 0 );
                            const int j1 = j + ( d == 1 ? s : 0 );
                            const int k1 = k + ( d == 2 ? s : 0 );
                            const int i2 = i + ( d == 0 ? 2 * s : 0 );
                            const int j2 = j + ( d == 1 ? 2 * s : 0 );
                            const int k2 = k + ( d == 2 ? 2 * s : 0 );

                            if ( i2 < 0 || i2 >= nx_tot || j2 < 0 ||
                                 j2 >= ny_tot || k2 < 0 || k2 >= nz_tot )
                                continue;

                            int nl1 = -1, nl2 = -1;
                            if constexpr ( NSD == 3 )
                            {
                                nl1 = layer_v( cb, i1, j1, k1 );
                                nl2 = layer_v( cb, i2, j2, k2 );
                            }
                            else
                            {
                                nl1 = layer_v( cb, i1, j1 );
                                nl2 = layer_v( cb, i2, j2 );
                            }
                            if ( nl1 < 0 || nl1 >= l || nl2 < 0 || nl2 > nl1 )
                                continue;

                            Scalar C1[ncons], C2[ncons], P1[nprim], P2[nprim];
                            for ( int m = 0; m < ncons; ++m )
                            {
                                if constexpr ( NSD == 3 )
                                {
                                    C1[m] = u_view( b, i1, j1, k1, m );
                                    C2[m] = u_view( b, i2, j2, k2, m );
                                }
                                else
                                {
                                    C1[m] = u_view( b, i1, j1, m );
                                    C2[m] = u_view( b, i2, j2, m );
                                }
                            }
                            ModelType::consToPrim( C1, P1, params );
                            ModelType::consToPrim( C2, P2, params );

                            // Drop linear slope across strong pressure jumps.
                            const Scalar dp = Kokkos::fabs(
                                P1[PrimitiveIndex::p] - P2[PrimitiveIndex::p] );
                            if ( dp >
                                 Scalar( 0.25 ) * ( P1[PrimitiveIndex::p] +
                                                    P2[PrimitiveIndex::p] ) )
                                continue;

                            for ( int m = 0; m < nprim; ++m )
                            {
                                P_lin[m] +=
                                    abs_nd * ( Scalar( 2.0 ) * P1[m] - P2[m] );
                            }
                            lin_w += abs_nd;
                        }

                        if ( lin_w > Scalar( 1.0e-12 ) )
                        {
                            const Scalar inv_lw = Scalar( 1.0 ) / lin_w;
                            for ( int m = 0; m < nprim; ++m )
                                P_lin[m] *= inv_lw;
                            if ( P_lin[PrimitiveIndex::rho] >
                                     Scalar( 1.0e-12 ) &&
                                 P_lin[PrimitiveIndex::p] > Scalar( 1.0e-12 ) )
                            {
                                for ( int m = 0; m < nprim; ++m )
                                    P_final[m] = P_lin[m];
                            }
                        }
                    }

                    Scalar C_out[ncons];
                    ModelType::primToCons( P_final, C_out, params );
                    for ( int m = 0; m < ncons; ++m )
                    {
                        if constexpr ( NSD == 3 )
                            u_view( b, i, j, k, m ) = C_out[m];
                        else
                            u_view( b, i, j, m ) = C_out[m];
                    }
                } );
        }

        if ( l == nlayers )
            break;
        exchangeSolidGhosts( state, cut_mesh, l + 1, sync_halo, exec );
    }
}

//---------------------------------------------------------------------------//
//! Reflect momentum once across all solid ghost layers 1..Ng and sync.
template <class ModelType, class FieldType, class CutMeshType, class SyncFn>
    requires model::EulerFluxModel<ModelType>
void extrapolateSolidGhosts(
    FieldType& state, const CutMeshType& cut_mesh,
    const typename ModelType::Params& params, const ExtrapolationOrder order,
    SyncFn&& sync_halo, const typename FieldType::ExecutionSpace& exec = {} )
{
    constexpr std::size_t NSD = FieldType::num_space_dim;
    constexpr int dim_int = static_cast<int>( NSD );
    using ConservedIndex = typename ModelType::ConservedIndex;
    using ExecutionSpace = typename FieldType::ExecutionSpace;

    const int nlayers = cut_mesh.numSolidGhost();
    if ( !cut_mesh.isActive() || nlayers <= 0 )
        return;

    extrapolateFluidPrimitives<ModelType>( state, cut_mesh, params, order,
                                           sync_halo, exec );

    const int total = cut_mesh.totalSolidGhostCells();
    if ( total > 0 )
    {
        const auto coords_v = cut_mesh.solidGhostCellCoords();
        const auto cut_ids = cut_mesh.cutBlockIds();
        const auto wnorm_v = cut_mesh.wallNormal();
        const auto u_view = state.view();

        // A stationary adiabatic wall mirrors all velocity components when
        // shear is active. Both reflections preserve density and total energy.
        bool no_slip = false;
        if constexpr ( model::ViscousModel<ModelType> )
            no_slip = params.enabled && ModelType::shearViscosity( params ) > 0;
        Kokkos::parallel_for(
            "ibm_reflect_solid_ghosts",
            Kokkos::RangePolicy<
                ExecutionSpace,
                Kokkos::Experimental::WorkItemProperty::HintLightWeight_t>(
                exec, 0, total ),
            KOKKOS_LAMBDA( const int idx ) {
                // NVCC requires capture before the first if constexpr.
                (void)wnorm_v;
                (void)u_view;
                (void)no_slip;
                const int cb = coords_v( idx, 0 );
                const int b = cut_ids( cb );
                const int i = coords_v( idx, 1 );
                const int j = coords_v( idx, 2 );
                const int k = ( NSD == 3 ) ? coords_v( idx, 3 ) : 0;

                Scalar n[dim_int]{};
                Scalar n2 = Scalar( 0.0 );
                for ( int d = 0; d < dim_int; ++d )
                {
                    if constexpr ( NSD == 3 )
                        n[d] = wnorm_v( cb, i, j, k, d );
                    else
                        n[d] = wnorm_v( cb, i, j, d );
                    n2 += n[d] * n[d];
                }
                const Scalar inv_n =
                    ( n2 > Scalar( 1.0e-24 ) )
                        ? ( Scalar( 1.0 ) / Kokkos::sqrt( n2 ) )
                        : Scalar( 0.0 );
                for ( int d = 0; d < dim_int; ++d )
                    n[d] *= inv_n;

                Scalar mom[dim_int]{};
                Scalar mom_n = Scalar( 0.0 );
                for ( int d = 0; d < dim_int; ++d )
                {
                    if constexpr ( NSD == 3 )
                        mom[d] = u_view( b, i, j, k, ConservedIndex::rhou + d );
                    else
                        mom[d] = u_view( b, i, j, ConservedIndex::rhou + d );
                    mom_n += mom[d] * n[d];
                }

                for ( int d = 0; d < dim_int; ++d )
                {
                    const Scalar refl =
                        no_slip ? -mom[d]
                                : mom[d] - Scalar( 2.0 ) * mom_n * n[d];
                    if constexpr ( NSD == 3 )
                        u_view( b, i, j, k, ConservedIndex::rhou + d ) = refl;
                    else
                        u_view( b, i, j, ConservedIndex::rhou + d ) = refl;
                }
            } );
    }

    exchangeSolidGhosts( state, cut_mesh, nlayers + 1, sync_halo, exec );
}

} // namespace ibm
} // namespace heliosk

#endif // end HELIOSK_IBM_GHOST_EXTRAPOLATION_HPP

//---------------------------------------------------------------------------//
/*!
  \file cut_cell_flux_balance.hpp
  \brief Unified cut-cell finite-volume spatial discretization for Euler and NS.

  Evaluates high-order non-degrading face fluxes once across all blocks using
  the extrapolated solid ghost cells, computes standard flux divergence on
  PureFluid blocks, zeros PureSolid blocks, accumulates aperture-weighted
  fluxes plus wall pressure and viscous traction on CutBlocks, and
  stabilizes small cut cells via atomic-free gather Conservative Mixing.
*/
#ifndef HELIOSK_IBM_CUT_CELL_FLUX_BALANCE_HPP
#define HELIOSK_IBM_CUT_CELL_FLUX_BALANCE_HPP

#include <Kokkos_Core.hpp>

#include "finite_volume/euler_flux.hpp"
#include "finite_volume/face_flux.hpp"
#include "hydro/riemann/riemann_solver.hpp"
#include "ibm/conservative_mixing.hpp"
#include "ibm/cut_cell_mesh.hpp"
#include "ibm/wall_riemann.hpp"
#include "math/precision.hpp"
#include "model/euler_model.hpp"
#include "time_integrator/time_step.hpp"

namespace heliosk
{
namespace ibm
{
template <class ModelType, class SoundSpeedType, std::size_t NSD, class Space,
          class InvDx>
KOKKOS_INLINE_FUNCTION void stationaryWallFlux(
    const Scalar* primitive, const typename ModelType::Params& params,
    const InvDx& inv_dx, const MixingStencil<NSD, Space>& stencil, int b,
    int cb, int i, int j, int k, Scalar alpha, Scalar* flux )
{
    Scalar normal[NSD];
    for ( std::size_t d = 0; d < NSD; ++d )
        normal[d] = mesh::component( stencil.normals, cb, i, j, k, d );
    ExactWallRiemann<ModelType, SoundSpeedType>::template wallFlux<NSD>(
        primitive, normal, params, flux );
    if constexpr ( model::ViscousModel<ModelType> )
    {
        if ( params.enabled )
        {
            Kokkos::Array<Scalar, NSD> metric;
            for ( std::size_t d = 0; d < NSD; ++d )
                metric[d] = inv_dx( b, d );
            const bool mixed = stencil.isDonor( b, cb, i, j, k, alpha );
            addWallTraction<ModelType>(
                primitive, normal,
                inverseWallDistance( normal, metric, alpha, mixed ), params,
                flux );
        }
    }
}

//---------------------------------------------------------------------------//
//! Assemble the aperture-weighted fluxes and redistribute small-cell updates.
template <class ModelType, class ReconstructorType, class RiemannType,
          class SoundSpeedType, class CellFieldType, class MeshType,
          class CutMeshType>
    requires( model::EulerFluxModel<ModelType> &&
              riemann::RiemannSolver<RiemannType, ModelType> )
void computeCutCellFluxBalance(
    CellFieldType& rhs, const CellFieldType& state,
    finite_volume::FaceFlux<CellFieldType>& face_flux,
    CellFieldType& tentative_w, const MeshType& mesh,
    const CutMeshType& cut_mesh, const typename ModelType::Params& params,
    TimeStep dt, const Scalar mix_threshold,
    const typename CellFieldType::ExecutionSpace& exec = {} )
{
    constexpr std::size_t NSD = CellFieldType::num_space_dim;
    constexpr int dim_int = static_cast<int>( NSD );
    constexpr int ncons = ModelType::ncons();
    constexpr int nprim = ModelType::nprim();
    using ExecutionSpace = typename CellFieldType::ExecutionSpace;
    using FieldMemory = typename CellFieldType::FieldMemory;
    using Light = Kokkos::Experimental::WorkItemProperty::HintLightWeight_t;

    // 1. Evaluate non-degrading high-order Riemann face fluxes across all
    // blocks.
    prepareMixingNeighborhoods( rhs, mesh, cut_mesh, mix_threshold, exec );
    finite_volume::computeFaceFluxes<ModelType, ReconstructorType, RiemannType>(
        face_flux, state, mesh, params, dt, exec );
    face_flux.synchronize( exec );

    const int ng = cut_mesh.haloWidth();
    const auto& block_cells = cut_mesh.blockCells();
    Kokkos::Array<int, dim_int> bc{};
    for ( int d = 0; d < dim_int; ++d )
        bc[d] = block_cells[d];

    const auto inv_dx = mesh.template blockInvCellSizes<FieldMemory>();
    const auto dx_view = mesh.template blockCellSizes<FieldMemory>();
    const auto u_view = state.view();
    const auto w_view = tentative_w.view();
    const auto r_view = rhs.view();
    const bool exchange = cut_mesh.mixingNeighborhoods().needs_exchange;

    // 2. PureFluid blocks: standard high-order divergence fast path.
    const int npf = cut_mesh.numPureFluidBlocks();
    if ( npf > 0 )
    {
        const auto pf_ids = cut_mesh.pureFluidBlockIds();
        if constexpr ( NSD == 3 )
        {
            const auto fx = face_flux.template flux<0>().view();
            const auto fy = face_flux.template flux<1>().view();
            const auto fz = face_flux.template flux<2>().view();
            Kokkos::parallel_for(
                "ibm_pure_fluid_div_3d",
                Kokkos::MDRangePolicy<ExecutionSpace, Kokkos::Rank<4>, Light>(
                    exec, { 0, ng, ng, ng },
                    { npf, ng + bc[0], ng + bc[1], ng + bc[2] } ),
                KOKKOS_LAMBDA( const int pb, const int i, const int j,
                               const int k ) {
                    const int b = pf_ids( pb );
                    for ( int c = 0; c < ncons; ++c )
                    {
                        const Scalar div = -(
                            ( fx( b, i + 1, j, k, c ) - fx( b, i, j, k, c ) ) *
                                inv_dx( b, 0 ) +
                            ( fy( b, i, j + 1, k, c ) - fy( b, i, j, k, c ) ) *
                                inv_dx( b, 1 ) +
                            ( fz( b, i, j, k + 1, c ) - fz( b, i, j, k, c ) ) *
                                inv_dx( b, 2 ) );
                        r_view( b, i, j, k, c ) = div;
                        if ( exchange )
                            w_view( b, i, j, k, c ) =
                                u_view( b, i, j, k, c ) + dt * div;
                    }
                } );
        }
        else
        {
            const auto fx = face_flux.template flux<0>().view();
            const auto fy = face_flux.template flux<1>().view();
            Kokkos::parallel_for(
                "ibm_pure_fluid_div_2d",
                Kokkos::MDRangePolicy<ExecutionSpace, Kokkos::Rank<3>, Light>(
                    exec, { 0, ng, ng }, { npf, ng + bc[0], ng + bc[1] } ),
                KOKKOS_LAMBDA( const int pb, const int i, const int j ) {
                    const int b = pf_ids( pb );
                    for ( int c = 0; c < ncons; ++c )
                    {
                        const Scalar div =
                            -( ( fx( b, i + 1, j, c ) - fx( b, i, j, c ) ) *
                                   inv_dx( b, 0 ) +
                               ( fy( b, i, j + 1, c ) - fy( b, i, j, c ) ) *
                                   inv_dx( b, 1 ) );
                        r_view( b, i, j, c ) = div;
                        if ( exchange )
                            w_view( b, i, j, c ) =
                                u_view( b, i, j, c ) + dt * div;
                    }
                } );
        }
    }

    // 3. PureSolid blocks: zero RHS and zero tentative conserved mass.
    const int nps = cut_mesh.numPureSolidBlocks();
    if ( nps > 0 )
    {
        const auto ps_ids = cut_mesh.pureSolidBlockIds();
        if constexpr ( NSD == 3 )
        {
            Kokkos::parallel_for(
                "ibm_pure_solid_zero_3d",
                Kokkos::MDRangePolicy<ExecutionSpace, Kokkos::Rank<4>, Light>(
                    exec, { 0, ng, ng, ng },
                    { nps, ng + bc[0], ng + bc[1], ng + bc[2] } ),
                KOKKOS_LAMBDA( const int sb, const int i, const int j,
                               const int k ) {
                    const int b = ps_ids( sb );
                    for ( int c = 0; c < ncons; ++c )
                    {
                        r_view( b, i, j, k, c ) = Scalar( 0.0 );
                        if ( exchange )
                            w_view( b, i, j, k, c ) = Scalar( 0.0 );
                    }
                } );
        }
        else
        {
            Kokkos::parallel_for(
                "ibm_pure_solid_zero_2d",
                Kokkos::MDRangePolicy<ExecutionSpace, Kokkos::Rank<3>, Light>(
                    exec, { 0, ng, ng }, { nps, ng + bc[0], ng + bc[1] } ),
                KOKKOS_LAMBDA( const int sb, const int i, const int j ) {
                    const int b = ps_ids( sb );
                    for ( int c = 0; c < ncons; ++c )
                    {
                        r_view( b, i, j, c ) = Scalar( 0.0 );
                        if ( exchange )
                            w_view( b, i, j, c ) = Scalar( 0.0 );
                    }
                } );
        }
    }

    // 4. CutBlocks: compute aperture-weighted divergence + exact wall Riemann
    // flux into tentative_w = alpha * U + dt * R_vol.
    const int ncb = cut_mesh.numCutBlocks();
    if ( ncb > 0 )
    {
        const auto cut_ids = cut_mesh.cutBlockIds();
        const auto alpha_v = cut_mesh.volumeFraction();
        const auto warea_v = cut_mesh.wallArea();
        const MixingStencil<NSD, FieldMemory> stencil( mesh, cut_mesh,
                                                       mix_threshold );
        const auto ap_v = cut_mesh.faceAperture();

        if constexpr ( NSD == 3 )
        {
            const auto fx = face_flux.template flux<0>().view();
            const auto fy = face_flux.template flux<1>().view();
            const auto fz = face_flux.template flux<2>().view();

            Kokkos::parallel_for(
                "ibm_cut_block_vol_rhs_3d",
                Kokkos::MDRangePolicy<ExecutionSpace, Kokkos::Rank<4>, Light>(
                    exec, { 0, ng, ng, ng },
                    { ncb, ng + bc[0], ng + bc[1], ng + bc[2] } ),
                KOKKOS_LAMBDA( const int cb, const int i, const int j,
                               const int k ) {
                    const int b = cut_ids( cb );
                    const Scalar alpha = alpha_v( cb, i, j, k );
                    if ( alpha <= Scalar( 0.0 ) )
                    {
                        for ( int c = 0; c < ncons; ++c )
                        {
                            r_view( b, i, j, k, c ) = Scalar( 0.0 );
                            if ( exchange )
                                w_view( b, i, j, k, c ) = Scalar( 0.0 );
                        }
                        return;
                    }

                    const Scalar sw = warea_v( cb, i, j, k );
                    Scalar F_wall[ncons]{};
                    if ( sw > Scalar( 0.0 ) )
                    {
                        Scalar C[ncons], P[nprim];
                        for ( int c = 0; c < ncons; ++c )
                            C[c] = u_view( b, i, j, k, c );
                        ModelType::consToPrim( C, P, params );
                        stationaryWallFlux<ModelType, SoundSpeedType>(
                            P, params, inv_dx, stencil, b, cb, i, j, k, alpha,
                            F_wall );
                    }

                    const Scalar inv_vol =
                        Scalar( 1.0 ) /
                        ( dx_view( b, 0 ) * dx_view( b, 1 ) * dx_view( b, 2 ) );
                    const Scalar wall_fac = sw * inv_vol;
                    const Scalar bx_lo = ap_v( cb, i, j, k, 0 );
                    const Scalar bx_hi = ap_v( cb, i + 1, j, k, 0 );
                    const Scalar by_lo = ap_v( cb, i, j, k, 1 );
                    const Scalar by_hi = ap_v( cb, i, j + 1, k, 1 );
                    const Scalar bz_lo = ap_v( cb, i, j, k, 2 );
                    const Scalar bz_hi = ap_v( cb, i, j, k + 1, 2 );

                    for ( int c = 0; c < ncons; ++c )
                    {
                        const Scalar div =
                            -( ( bx_hi * fx( b, i + 1, j, k, c ) -
                                 bx_lo * fx( b, i, j, k, c ) ) *
                                   inv_dx( b, 0 ) +
                               ( by_hi * fy( b, i, j + 1, k, c ) -
                                 by_lo * fy( b, i, j, k, c ) ) *
                                   inv_dx( b, 1 ) +
                               ( bz_hi * fz( b, i, j, k + 1, c ) -
                                 bz_lo * fz( b, i, j, k, c ) ) *
                                   inv_dx( b, 2 ) );
                        const Scalar r_vol = div + wall_fac * F_wall[c];
                        const Scalar w =
                            alpha * u_view( b, i, j, k, c ) + dt * r_vol;
                        w_view( b, i, j, k, c ) = w;
                        r_view( b, i, j, k, c ) =
                            ( w / alpha - u_view( b, i, j, k, c ) ) / dt;
                    }
                } );
        }
        else
        {
            const auto fx = face_flux.template flux<0>().view();
            const auto fy = face_flux.template flux<1>().view();

            Kokkos::parallel_for(
                "ibm_cut_block_vol_rhs_2d",
                Kokkos::MDRangePolicy<ExecutionSpace, Kokkos::Rank<3>, Light>(
                    exec, { 0, ng, ng }, { ncb, ng + bc[0], ng + bc[1] } ),
                KOKKOS_LAMBDA( const int cb, const int i, const int j ) {
                    const int b = cut_ids( cb );
                    const Scalar alpha = alpha_v( cb, i, j );
                    if ( alpha <= Scalar( 0.0 ) )
                    {
                        for ( int c = 0; c < ncons; ++c )
                        {
                            r_view( b, i, j, c ) = Scalar( 0.0 );
                            if ( exchange )
                                w_view( b, i, j, c ) = Scalar( 0.0 );
                        }
                        return;
                    }

                    const Scalar sw = warea_v( cb, i, j );
                    Scalar F_wall[ncons]{};
                    if ( sw > Scalar( 0.0 ) )
                    {
                        Scalar C[ncons], P[nprim];
                        for ( int c = 0; c < ncons; ++c )
                            C[c] = u_view( b, i, j, c );
                        ModelType::consToPrim( C, P, params );
                        stationaryWallFlux<ModelType, SoundSpeedType>(
                            P, params, inv_dx, stencil, b, cb, i, j, 0, alpha,
                            F_wall );
                    }

                    const Scalar inv_vol =
                        Scalar( 1.0 ) / ( dx_view( b, 0 ) * dx_view( b, 1 ) );
                    const Scalar wall_fac = sw * inv_vol;
                    const Scalar bx_lo = ap_v( cb, i, j, 0 );
                    const Scalar bx_hi = ap_v( cb, i + 1, j, 0 );
                    const Scalar by_lo = ap_v( cb, i, j, 1 );
                    const Scalar by_hi = ap_v( cb, i, j + 1, 1 );

                    for ( int c = 0; c < ncons; ++c )
                    {
                        const Scalar div = -( ( bx_hi * fx( b, i + 1, j, c ) -
                                                bx_lo * fx( b, i, j, c ) ) *
                                                  inv_dx( b, 0 ) +
                                              ( by_hi * fy( b, i, j + 1, c ) -
                                                by_lo * fy( b, i, j, c ) ) *
                                                  inv_dx( b, 1 ) );
                        const Scalar r_vol = div + wall_fac * F_wall[c];
                        const Scalar w =
                            alpha * u_view( b, i, j, c ) + dt * r_vol;
                        w_view( b, i, j, c ) = w;
                        r_view( b, i, j, c ) =
                            ( w / alpha - u_view( b, i, j, c ) ) / dt;
                    }
                } );
        }
    }

    // 5. Overwrite the unmixed RHS only on active donor and recipient rows.
    applyConservativeMixing( rhs, state, tentative_w, cut_mesh, dt, exec );
}

} // namespace ibm
} // namespace heliosk

#endif // end HELIOSK_IBM_CUT_CELL_FLUX_BALANCE_HPP

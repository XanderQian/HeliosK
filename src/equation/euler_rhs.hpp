#ifndef HELIOSK_EQUATION_EULER_RHS_HPP
#define HELIOSK_EQUATION_EULER_RHS_HPP

#include <stdexcept>

#include <Cabana_Grid.hpp>
#include <Kokkos_Core.hpp>

#include "types.hpp"
#include "equation/flux_workspace.hpp"
#include "field/field.hpp"
#include "hydro/riemann/riemann.hpp"
#include "model/euler_model.hpp"

namespace heliosk
{
namespace equation
{

//---------------------------------------------------------------------------//
/*!
  \file euler_rhs.hpp
  \brief Finite-volume spatial discretization for the Euler equations.

  Two-stage evaluation of dU/dt = -div F(U) on a uniform structured block:

    1. Face flux pass (one kernel per spatial direction): gather the cell
       conservative stencil around each face, convert each stencil point to
       primitive variables, reconstruct left/right face primitives component
       by component, solve the Riemann problem, and store F_d on the
       face-centered field.
    2. Divergence pass: accumulate -( F_d(i + e_d) - F_d(i) ) / dx_d over
       all directions onto the owned cells of the RHS field.

  Face fluxes are evaluated over [owned_min, owned_max + 1) along the face
  normal so that both bounding faces of every owned cell are ready locally
  without an extra halo exchange on the face fields.
*/

//---------------------------------------------------------------------------//
//! Evaluate numerical fluxes on all faces bounding owned cells along Dir.
template <int Dir, class ModelType, class ReconstructorType, class RiemannType,
          class CellFieldType, class FaceFieldType>
    requires( model::IsEulerModel<ModelType>::value &&
              riemann::RiemannSolver<RiemannType, ModelType> )
void computeEulerFluxDir( FaceFieldType& flux_field, const CellFieldType& state,
                          const typename ModelType::Params& params )
{
    constexpr std::size_t NSD = CellFieldType::num_space_dim;
    constexpr int ncons = ModelType::ncons();
    constexpr int nprim = ModelType::nprim();
    constexpr int S = ReconstructorType::stencilSize();

    if ( state.layout()->localGrid()->haloCellWidth() <
         ReconstructorType::requiredNumGhost() )
    {
        throw std::runtime_error(
            "computeEulerFluxDir: mesh halo width is smaller than "
            "Reconstructor::requiredNumGhost()" );
    }

    const auto offL_host = ReconstructorType::offsetsL();
    const auto offR_host = ReconstructorType::offsetsR();
    Kokkos::Array<int, S> offL, offR;
    for ( int s = 0; s < S; ++s )
    {
        offL[s] = offL_host[s];
        offR[s] = offR_host[s];
    }

    auto owned_cells = state.layout()->localGrid()->indexSpace(
        Cabana::Grid::Own(), Cabana::Grid::Cell(), Cabana::Grid::Local() );

    Kokkos::Array<long, NSD> fmin, fmax;
    for ( std::size_t d = 0; d < NSD; ++d )
    {
        fmin[d] = owned_cells.min( d );
        fmax[d] = owned_cells.max( d ) + ( d == (std::size_t)Dir ? 1 : 0 );
    }

    auto u_view = state.view();
    auto f_view = flux_field.view();

    using exec_space = typename CellFieldType::execution_space;
    using policy_t = Kokkos::MDRangePolicy<exec_space, Kokkos::Rank<NSD>,
                                           Kokkos::IndexType<long>>;

    if constexpr ( NSD == 3 )
    {
        Kokkos::parallel_for(
            "euler_flux_dir", policy_t( fmin, fmax ),
            KOKKOS_LAMBDA( const long i, const long j, const long k ) {
                Scalar ctmp[ncons];
                Scalar ptmp[nprim];
                Scalar pL_sten[S][nprim];
                Scalar pR_sten[S][nprim];
                Scalar sL[S], sR[S];
                Scalar PL[nprim], PR[nprim];
                Scalar flux[ncons];

                for ( int s = 0; s < S; ++s )
                {
                    const long ic = i + ( Dir == 0 ? offL[s] : 0 );
                    const long jc = j + ( Dir == 1 ? offL[s] : 0 );
                    const long kc = k + ( Dir == 2 ? offL[s] : 0 );
                    for ( int m = 0; m < ncons; ++m )
                        ctmp[m] = u_view( ic, jc, kc, m );
                    ModelType::consToPrim( ctmp, ptmp, params );
                    for ( int m = 0; m < nprim; ++m )
                        pL_sten[s][m] = ptmp[m];
                }

                for ( int s = 0; s < S; ++s )
                {
                    const long ic = i + ( Dir == 0 ? offR[s] : 0 );
                    const long jc = j + ( Dir == 1 ? offR[s] : 0 );
                    const long kc = k + ( Dir == 2 ? offR[s] : 0 );
                    for ( int m = 0; m < ncons; ++m )
                        ctmp[m] = u_view( ic, jc, kc, m );
                    ModelType::consToPrim( ctmp, ptmp, params );
                    for ( int m = 0; m < nprim; ++m )
                        pR_sten[s][m] = ptmp[m];
                }

                for ( int m = 0; m < nprim; ++m )
                {
                    for ( int s = 0; s < S; ++s )
                    {
                        sL[s] = pL_sten[s][m];
                        sR[s] = pR_sten[s][m];
                    }
                    ReconstructorType::reconstructFace( sL, sR, PL[m], PR[m] );
                }

                RiemannType::solve( params, PL, PR, Dir, flux );
                for ( int m = 0; m < ncons; ++m )
                    f_view( i, j, k, m ) = flux[m];
            } );
    }
    else
    {
        Kokkos::parallel_for(
            "euler_flux_dir", policy_t( fmin, fmax ),
            KOKKOS_LAMBDA( const long i, const long j ) {
                Scalar ctmp[ncons];
                Scalar ptmp[nprim];
                Scalar pL_sten[S][nprim];
                Scalar pR_sten[S][nprim];
                Scalar sL[S], sR[S];
                Scalar PL[nprim], PR[nprim];
                Scalar flux[ncons];

                for ( int s = 0; s < S; ++s )
                {
                    const long ic = i + ( Dir == 0 ? offL[s] : 0 );
                    const long jc = j + ( Dir == 1 ? offL[s] : 0 );
                    for ( int m = 0; m < ncons; ++m )
                        ctmp[m] = u_view( ic, jc, m );
                    ModelType::consToPrim( ctmp, ptmp, params );
                    for ( int m = 0; m < nprim; ++m )
                        pL_sten[s][m] = ptmp[m];
                }

                for ( int s = 0; s < S; ++s )
                {
                    const long ic = i + ( Dir == 0 ? offR[s] : 0 );
                    const long jc = j + ( Dir == 1 ? offR[s] : 0 );
                    for ( int m = 0; m < ncons; ++m )
                        ctmp[m] = u_view( ic, jc, m );
                    ModelType::consToPrim( ctmp, ptmp, params );
                    for ( int m = 0; m < nprim; ++m )
                        pR_sten[s][m] = ptmp[m];
                }

                for ( int m = 0; m < nprim; ++m )
                {
                    for ( int s = 0; s < S; ++s )
                    {
                        sL[s] = pL_sten[s][m];
                        sR[s] = pR_sten[s][m];
                    }
                    ReconstructorType::reconstructFace( sL, sR, PL[m], PR[m] );
                }

                RiemannType::solve( params, PL, PR, Dir, flux );
                for ( int m = 0; m < ncons; ++m )
                    f_view( i, j, m ) = flux[m];
            } );
    }
}

//---------------------------------------------------------------------------//
//! Evaluate dU/dt = -div F(U) on owned cells for the Euler equations.
template <class ModelType, class ReconstructorType, class RiemannType,
          class CellFieldType, class MeshType>
    requires( model::IsEulerModel<ModelType>::value &&
              riemann::RiemannSolver<RiemannType, ModelType> )
void computeEulerRHS( CellFieldType& rhs, const CellFieldType& state,
                      FaceFluxWorkspace<CellFieldType>& workspace,
                      const MeshType& mesh,
                      const typename ModelType::Params& params )
{
    constexpr std::size_t NSD = CellFieldType::num_space_dim;

    computeEulerFluxDir<0, ModelType, ReconstructorType, RiemannType>(
        workspace.template flux<0>(), state, params );
    computeEulerFluxDir<1, ModelType, ReconstructorType, RiemannType>(
        workspace.template flux<1>(), state, params );
    if constexpr ( NSD == 3 )
    {
        computeEulerFluxDir<2, ModelType, ReconstructorType, RiemannType>(
            workspace.template flux<2>(), state, params );
    }

    const auto inv_dx = mesh.invCellSizes();
    auto owned = rhs.indexSpace( Cabana::Grid::Own(), Cabana::Grid::Local() );
    auto r_view = rhs.view();
    using exec_space = typename CellFieldType::execution_space;

    if constexpr ( NSD == 3 )
    {
        auto fx = workspace.template flux<0>().view();
        auto fy = workspace.template flux<1>().view();
        auto fz = workspace.template flux<2>().view();

        Kokkos::parallel_for(
            "euler_flux_divergence",
            Cabana::Grid::createExecutionPolicy( owned, exec_space() ),
            KOKKOS_LAMBDA( const int i, const int j, const int k,
                           const int c ) {
                r_view( i, j, k, c ) = -(
                    ( fx( i + 1, j, k, c ) - fx( i, j, k, c ) ) * inv_dx[0] +
                    ( fy( i, j + 1, k, c ) - fy( i, j, k, c ) ) * inv_dx[1] +
                    ( fz( i, j, k + 1, c ) - fz( i, j, k, c ) ) * inv_dx[2] );
            } );
    }
    else
    {
        auto fx = workspace.template flux<0>().view();
        auto fy = workspace.template flux<1>().view();

        Kokkos::parallel_for(
            "euler_flux_divergence",
            Cabana::Grid::createExecutionPolicy( owned, exec_space() ),
            KOKKOS_LAMBDA( const int i, const int j, const int c ) {
                r_view( i, j, c ) =
                    -( ( fx( i + 1, j, c ) - fx( i, j, c ) ) * inv_dx[0] +
                       ( fy( i, j + 1, c ) - fy( i, j, c ) ) * inv_dx[1] );
            } );
    }
}

} // namespace equation
} // namespace heliosk

#endif // end HELIOSK_EQUATION_EULER_RHS_HPP

#ifndef HELIOSK_EQUATION_EULER_RHS_HPP
#define HELIOSK_EQUATION_EULER_RHS_HPP

#include <stdexcept>

#include <Cabana_Grid.hpp>
#include <Kokkos_Core.hpp>

#include "equation/face_flux.hpp"
#include "equation/viscous_flux.hpp"
#include "field/field.hpp"
#include "hydro/riemann/riemann.hpp"
#include "model/euler_model.hpp"
#include "types.hpp"

namespace heliosk
{
namespace equation
{

//---------------------------------------------------------------------------//
/*!
  \file euler_rhs.hpp
  \brief Block-packed finite-volume spatial discretization for the Euler
  equations.

  Two-stage evaluation of dU/dt = -div F(U) over local adaptive mesh blocks:

    1. Face flux pass (one kernel per spatial direction): gather the cell
       conservative stencil around each face, convert each stencil point to
       primitive variables, reconstruct left/right face primitives component
       by component, solve the Riemann problem, and store F_d on the
       face-centered field; then synchronize coarse-fine interface fluxes.
    2. Divergence pass: accumulate -( F_d(b, i + e_d) - F_d(b, i) ) / dx_{b,d}
       over all directions onto the owned cells of the RHS field.
*/

//---------------------------------------------------------------------------//
//! Evaluate numerical fluxes on all faces bounding owned cells along Dir.
template <int Dir, class ModelType, class ReconstructorType, class RiemannType,
          class CellFieldType, class FaceFieldType>
    requires( model::UsesEulerFlux<ModelType>::value &&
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

    auto owned_faces = flux_field.layout()->localGrid()->indexSpace(
        Cabana::Grid::Own(), Cabana::Grid::Face<Dir>(), Cabana::Grid::Local() );
    if ( owned_faces.size() == 0 )
        return;

    const auto offL_host = ReconstructorType::offsetsL();
    const auto offR_host = ReconstructorType::offsetsR();
    Kokkos::Array<int, S> offL, offR;
    for ( int s = 0; s < S; ++s )
    {
        offL[s] = offL_host[s];
        offR[s] = offR_host[s];
    }

    Kokkos::Array<long, NSD + 1> fmin, fmax;
    for ( std::size_t d = 0; d < NSD + 1; ++d )
    {
        fmin[d] = owned_faces.min( d );
        fmax[d] = owned_faces.max( d );
    }

    auto u_view = state.view();
    auto f_view = flux_field.view();

    using exec_space = typename CellFieldType::execution_space;
    using policy_t = Kokkos::MDRangePolicy<exec_space, Kokkos::Rank<NSD + 1>,
                                           Kokkos::IndexType<long>>;

    if constexpr ( NSD == 3 )
    {
        Kokkos::parallel_for(
            "euler_flux_dir", policy_t( fmin, fmax ),
            KOKKOS_LAMBDA( const long b, const long i, const long j,
                           const long k ) {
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
                        ctmp[m] = u_view( b, ic, jc, kc, m );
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
                        ctmp[m] = u_view( b, ic, jc, kc, m );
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
                    f_view( b, i, j, k, m ) = flux[m];
            } );
    }
    else
    {
        Kokkos::parallel_for(
            "euler_flux_dir", policy_t( fmin, fmax ),
            KOKKOS_LAMBDA( const long b, const long i, const long j ) {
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
                        ctmp[m] = u_view( b, ic, jc, m );
                    ModelType::consToPrim( ctmp, ptmp, params );
                    for ( int m = 0; m < nprim; ++m )
                        pL_sten[s][m] = ptmp[m];
                }

                for ( int s = 0; s < S; ++s )
                {
                    const long ic = i + ( Dir == 0 ? offR[s] : 0 );
                    const long jc = j + ( Dir == 1 ? offR[s] : 0 );
                    for ( int m = 0; m < ncons; ++m )
                        ctmp[m] = u_view( b, ic, jc, m );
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
                    f_view( b, i, j, m ) = flux[m];
            } );
    }
}

//---------------------------------------------------------------------------//
//! Evaluate dU/dt = -div F(U) on owned cells for the Euler equations.
template <class ModelType, class ReconstructorType, class RiemannType,
          class CellFieldType, class MeshType>
    requires( model::UsesEulerFlux<ModelType>::value &&
              riemann::RiemannSolver<RiemannType, ModelType> )
void computeEulerRHS( CellFieldType& rhs, const CellFieldType& state,
                      FaceFlux<CellFieldType>& face_flux, const MeshType& mesh,
                      const typename ModelType::Params& params )
{
    constexpr std::size_t NSD = CellFieldType::num_space_dim;

    computeEulerFluxDir<0, ModelType, ReconstructorType, RiemannType>(
        face_flux.template flux<0>(), state, params );
    computeEulerFluxDir<1, ModelType, ReconstructorType, RiemannType>(
        face_flux.template flux<1>(), state, params );
    if constexpr ( NSD == 3 )
    {
        computeEulerFluxDir<2, ModelType, ReconstructorType, RiemannType>(
            face_flux.template flux<2>(), state, params );
    }

    // Diffusive fluxes share the hyperbolic face storage and must therefore
    // be accumulated before coarse-fine flux synchronization. That makes the
    // conservation fix at refinement interfaces apply to the total flux.
    if constexpr ( model::IsViscousModel<ModelType>::value )
    {
        accumulateViscousFluxDir<0, ModelType>( face_flux.template flux<0>(),
                                                state, mesh, params );
        accumulateViscousFluxDir<1, ModelType>( face_flux.template flux<1>(),
                                                state, mesh, params );
        if constexpr ( NSD == 3 )
        {
            accumulateViscousFluxDir<2, ModelType>(
                face_flux.template flux<2>(), state, mesh, params );
        }
    }

    // Collective across MPI ranks even when a rank owns zero local blocks.
    face_flux.synchronize();

    auto owned = rhs.indexSpace( Cabana::Grid::Own(), Cabana::Grid::Local() );
    if ( owned.size() == 0 )
        return;

    using exec_space = typename CellFieldType::execution_space;
    using mem_space = typename CellFieldType::memory_space;
    const auto inv_dx = mesh.template blockInvCellSizes<mem_space>();
    auto r_view = rhs.view();

    if constexpr ( NSD == 3 )
    {
        auto fx = face_flux.template flux<0>().view();
        auto fy = face_flux.template flux<1>().view();
        auto fz = face_flux.template flux<2>().view();

        Kokkos::parallel_for(
            "euler_flux_divergence",
            Cabana::Grid::createExecutionPolicy( owned, exec_space() ),
            KOKKOS_LAMBDA( const int b, const int i, const int j, const int k,
                           const int c ) {
                r_view( b, i, j, k, c ) =
                    -( ( fx( b, i + 1, j, k, c ) - fx( b, i, j, k, c ) ) *
                           inv_dx( b, 0 ) +
                       ( fy( b, i, j + 1, k, c ) - fy( b, i, j, k, c ) ) *
                           inv_dx( b, 1 ) +
                       ( fz( b, i, j, k + 1, c ) - fz( b, i, j, k, c ) ) *
                           inv_dx( b, 2 ) );
            } );
    }
    else
    {
        auto fx = face_flux.template flux<0>().view();
        auto fy = face_flux.template flux<1>().view();

        Kokkos::parallel_for(
            "euler_flux_divergence",
            Cabana::Grid::createExecutionPolicy( owned, exec_space() ),
            KOKKOS_LAMBDA( const int b, const int i, const int j,
                           const int c ) {
                r_view( b, i, j, c ) =
                    -( ( fx( b, i + 1, j, c ) - fx( b, i, j, c ) ) *
                           inv_dx( b, 0 ) +
                       ( fy( b, i, j + 1, c ) - fy( b, i, j, c ) ) *
                           inv_dx( b, 1 ) );
            } );
    }
}

} // namespace equation
} // namespace heliosk

#endif // end HELIOSK_EQUATION_EULER_RHS_HPP

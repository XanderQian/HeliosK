#ifndef HELIOSK_EQUATION_EULER_FLUX_HPP
#define HELIOSK_EQUATION_EULER_FLUX_HPP

#include <stdexcept>

#include <Cabana_Grid.hpp>
#include <Kokkos_Core.hpp>

#include "equation/face_flux.hpp"
#include "field/field.hpp"
#include "hydro/positivity.hpp"
#include "hydro/riemann/riemann.hpp"
#include "model/euler_model.hpp"
#include "types.hpp"

namespace heliosk
{
namespace equation
{

//---------------------------------------------------------------------------//
/*!
  \file euler_flux.hpp
  \brief Block-packed hyperbolic Euler face-flux evaluation.

  Gathers the cell conservative stencil around each face, converts each
  stencil point to primitive variables, reconstructs left/right face
  primitives component by component, solves the Riemann problem, and stores
  the resulting hyperbolic flux on the face-centered field.
*/

//---------------------------------------------------------------------------//
//! Evaluate numerical fluxes on all faces bounding owned cells along Dir.
template <int Dir, class ModelType, class ReconstructorType, class RiemannType,
          class CellFieldType, class FaceFieldType>
    requires( model::UsesEulerFlux<ModelType>::value &&
              riemann::RiemannSolver<RiemannType, ModelType> )
void computeEulerFluxDir(
    FaceFieldType& flux_field, const CellFieldType& state,
    const typename ModelType::Params& params,
    Kokkos::View<unsigned long long*, typename CellFieldType::memory_space>
        counts = {} )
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

    constexpr auto center = []( auto offsets, int offset )
    {
        for ( int s = 0; s < ReconstructorType::stencilSize(); ++s )
            if ( offsets[s] == offset )
                return s;
        return -1;
    };
    constexpr int left = center( ReconstructorType::offsetsL(), -1 );
    constexpr int right = center( ReconstructorType::offsetsR(), 0 );
    static_assert( left >= 0 && right >= 0 );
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

                const Scalar theta_l =
                    hydro::limitFaceState<ModelType>( pL_sten[left], PL );
                const Scalar theta_r =
                    hydro::limitFaceState<ModelType>( pR_sten[right], PR );
                if ( ( theta_l < 1 || theta_r < 1 ) && counts.data() )
                    Kokkos::atomic_add( &counts( 0 ), 1ULL );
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

                const Scalar theta_l =
                    hydro::limitFaceState<ModelType>( pL_sten[left], PL );
                const Scalar theta_r =
                    hydro::limitFaceState<ModelType>( pR_sten[right], PR );
                if ( ( theta_l < 1 || theta_r < 1 ) && counts.data() )
                    Kokkos::atomic_add( &counts( 0 ), 1ULL );
                RiemannType::solve( params, PL, PR, Dir, flux );
                for ( int m = 0; m < ncons; ++m )
                    f_view( b, i, j, m ) = flux[m];
            } );
    }
}

//---------------------------------------------------------------------------//
//! Evaluate hyperbolic Euler numerical fluxes on all owned faces.
template <class ModelType, class ReconstructorType, class RiemannType,
          class CellFieldType>
    requires( model::UsesEulerFlux<ModelType>::value &&
              riemann::RiemannSolver<RiemannType, ModelType> )
void computeEulerFlux( FaceFlux<CellFieldType>& face_flux,
                       const CellFieldType& state,
                       const typename ModelType::Params& params )
{
    constexpr std::size_t NSD = CellFieldType::num_space_dim;

    computeEulerFluxDir<0, ModelType, ReconstructorType, RiemannType>(
        face_flux.template flux<0>(), state, params, face_flux.limitCounts() );
    computeEulerFluxDir<1, ModelType, ReconstructorType, RiemannType>(
        face_flux.template flux<1>(), state, params, face_flux.limitCounts() );
    if constexpr ( NSD == 3 )
    {
        computeEulerFluxDir<2, ModelType, ReconstructorType, RiemannType>(
            face_flux.template flux<2>(), state, params,
            face_flux.limitCounts() );
    }
}

//---------------------------------------------------------------------------//
//! Limit the total flux, including viscous terms, before fine-to-coarse
//! restriction. A face shared by two same-level blocks has identical inputs.
template <int Dir, class M, class Field, class Faces, class Mesh>
void limitFluxDir( const Field& state, Faces& faces, const Mesh& mesh,
                   const typename M::Params& params, Scalar dt )
{
    constexpr auto nsd = Field::num_space_dim;
    constexpr int n = M::ncons();
    const auto u = state.view();
    const auto f = faces.template flux<Dir>().view();
    const auto counts = faces.limitCounts();
    const auto inv_dx =
        mesh.template blockInvCellSizes<typename Field::memory_space>();
    const auto shape = mesh.blockCells();
    const int ng = mesh.haloWidth();
    const int nx = shape[0] + ( Dir == 0 ), ny = shape[1] + ( Dir == 1 );
    int count = nx * ny;
    if constexpr ( nsd == 3 )
        count *= shape[2] + ( Dir == 2 );
    using exec = typename Field::execution_space;
    Kokkos::parallel_for(
        "limit_compressible_flux",
        Kokkos::RangePolicy<exec>( 0, mesh.numLocalBlocks() * count ),
        KOKKOS_LAMBDA( int index ) {
            // NVCC requires capture before the first if constexpr.
            (void)u;
            (void)f;
            (void)params;
            const int b = index / count, offset = index % count;
            const int i = ng + offset % nx, j = ng + offset / nx % ny,
                      k = ng + offset / ( nx * ny );
            Scalar beta = 0;
            for ( std::size_t d = 0; d < nsd; ++d )
                beta += 2 * dt * inv_dx( b, d );
            Scalar l[n], r[n], flux[n], velocity = 0;
            for ( int c = 0; c < n; ++c )
            {
                if constexpr ( nsd == 3 )
                {
                    l[c] = u( b, i - ( Dir == 0 ), j - ( Dir == 1 ),
                              k - ( Dir == 2 ), c );
                    r[c] = u( b, i, j, k, c );
                    flux[c] = f( b, i, j, k, c );
                }
                else
                {
                    l[c] = u( b, i - ( Dir == 0 ), j - ( Dir == 1 ), c );
                    r[c] = u( b, i, j, c );
                    flux[c] = f( b, i, j, c );
                }
            }
            if constexpr ( requires { M::has_level_set; } )
            {
                if constexpr ( nsd == 3 )
                    velocity = f( b, i, j, k, n );
                else
                    velocity = f( b, i, j, n );
            }
            Scalar theta;
            if constexpr ( requires { M::has_sharp_interface; } )
            {
                const int g = M::CIdx::gas;
                const Scalar liquid =
                    l[M::CIdx::phi] < 0 && r[M::CIdx::phi] < 0
                        ? 1
                        : hydro::limitFlux<typename M::Phase>(
                              l, r, flux, velocity, Dir, beta, params.liquid );
                const Scalar gas = l[M::CIdx::phi] >= 0 && r[M::CIdx::phi] >= 0
                                       ? 1
                                       : hydro::limitFlux<typename M::Phase>(
                                             l + g, r + g, flux + g, velocity,
                                             Dir, beta, params.gas );
                theta = Kokkos::min( liquid, gas );
            }
            else
            {
                theta = hydro::limitFlux<M>( l, r, flux, velocity, Dir, beta,
                                             params );
            }
            if ( theta == 1 )
                return;
            Kokkos::atomic_add( &counts( 1 ), 1ULL );
            if ( theta < 0 )
                Kokkos::atomic_add( &counts( 2 ), 1ULL );
            for ( int c = 0; c < n; ++c )
            {
                if constexpr ( nsd == 3 )
                    f( b, i, j, k, c ) = flux[c];
                else
                    f( b, i, j, c ) = flux[c];
            }
            if constexpr ( requires { M::has_level_set; } )
            {
                if constexpr ( nsd == 3 )
                    f( b, i, j, k, n ) = velocity;
                else
                    f( b, i, j, n ) = velocity;
            }
        } );
}

template <class M, class Field, class Faces, class Mesh>
void limitFaceFluxes( const Field& state, Faces& faces, const Mesh& mesh,
                      const typename M::Params& params, Scalar dt )
{
    if ( dt <= 0 )
        return;
    limitFluxDir<0, M>( state, faces, mesh, params, dt );
    limitFluxDir<1, M>( state, faces, mesh, params, dt );
    if constexpr ( Field::num_space_dim == 3 )
        limitFluxDir<2, M>( state, faces, mesh, params, dt );
}

} // namespace equation
} // namespace heliosk

#endif // end HELIOSK_EQUATION_EULER_FLUX_HPP

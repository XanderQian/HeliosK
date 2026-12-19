#ifndef HELIOSK_EQUATION_EULER_FLUX_HPP
#define HELIOSK_EQUATION_EULER_FLUX_HPP

#include <stdexcept>
#include <utility>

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
//! Interior faces use only owned cells along the reconstruction axis.
enum class FaceRegion
{
    All,
    Interior,
    Boundary
};

//! Reuse primitive states shared by the left and right reconstruction.
//! The offsets still define the order of each side, including asymmetric
//! schemes. WENO7 needs eight distinct cells for its two seven-point stencils.
template <int Dir, class Model, class Reconstruction, class Riemann,
          class State, class Flux, class Counts>
struct EulerFace
{
    State u;
    Flux f;
    typename Model::Params params;
    Counts counts;

    // Resolve the offsets at compile time so device code never indexes
    // std::array and the shared stencil can stay in registers.
    template <std::size_t... S>
    static constexpr auto stencil( std::index_sequence<S...> )
    {
        constexpr int g = Reconstruction::requiredNumGhost();
        return Kokkos::Array<int, 2 * sizeof...( S )>{
            ( g + Reconstruction::offsetsL()[S] )...,
            ( g + Reconstruction::offsetsR()[S] )... };
    }

    static constexpr auto stencil_offsets =
        stencil( std::make_index_sequence<Reconstruction::stencilSize()>{} );

    KOKKOS_INLINE_FUNCTION void operator()( int b, int i, int j,
                                            int k = 0 ) const
    {
        constexpr int ncons = Model::ncons();
        constexpr int nprim = Model::nprim();
        constexpr int radius = Reconstruction::requiredNumGhost();
        constexpr int size = Reconstruction::stencilSize();
        constexpr auto offsets = stencil_offsets;
        Scalar primitive[2 * radius][nprim];
        for ( int s = 0; s < 2 * radius; ++s )
        {
            Scalar q[ncons];
            for ( int c = 0; c < ncons; ++c )
                q[c] =
                    field::component( u, b, i + ( Dir == 0 ? s - radius : 0 ),
                                      j + ( Dir == 1 ? s - radius : 0 ),
                                      k + ( Dir == 2 ? s - radius : 0 ), c );
            Model::consToPrim( q, primitive[s], params );
        }
        Scalar pl[nprim], pr[nprim], flux[ncons];
        for ( int c = 0; c < nprim; ++c )
        {
            Scalar sl[size], sr[size];
            for ( int s = 0; s < size; ++s )
            {
                sl[s] = primitive[offsets[s]][c];
                sr[s] = primitive[offsets[size + s]][c];
            }
            Reconstruction::reconstructFace( sl, sr, pl[c], pr[c] );
        }
        const Scalar theta_l =
            hydro::limitFaceState<Model>( primitive[radius - 1], pl );
        const Scalar theta_r =
            hydro::limitFaceState<Model>( primitive[radius], pr );
        if ( ( theta_l < 1 || theta_r < 1 ) && counts.data() )
            Kokkos::atomic_add( &counts( 0 ), 1ULL );
        Riemann::solve( params, pl, pr, Dir, flux );
        for ( int c = 0; c < ncons; ++c )
            field::component( f, b, i, j, k, c ) = flux[c];
    }
};

//! Evaluate numerical fluxes on all faces bounding owned cells along Dir.
template <int Dir, class ModelType, class ReconstructorType, class RiemannType,
          class CellFieldType, class FaceFieldType>
    requires( model::UsesEulerFlux<ModelType>::value &&
              riemann::RiemannSolver<RiemannType, ModelType> )
void computeEulerFluxDir(
    FaceFieldType& flux_field, const CellFieldType& state,
    const typename ModelType::Params& params,
    Kokkos::View<unsigned long long*, typename CellFieldType::memory_space>
        counts = {},
    FaceRegion region = FaceRegion::All )
{
    constexpr std::size_t NSD = CellFieldType::num_space_dim;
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

    Kokkos::Array<long, NSD + 1> fmin, fmax;
    for ( std::size_t d = 0; d < NSD + 1; ++d )
    {
        fmin[d] = owned_faces.min( d );
        fmax[d] = owned_faces.max( d );
    }

    using exec_space = typename CellFieldType::execution_space;
    using policy_t = Kokkos::MDRangePolicy<exec_space, Kokkos::Rank<NSD + 1>,
                                           Kokkos::IndexType<long>>;
    const EulerFace<Dir, ModelType, ReconstructorType, RiemannType,
                    typename CellFieldType::view_type,
                    typename FaceFieldType::view_type, decltype( counts )>
        evaluate{ state.view(), flux_field.view(), params, counts };

    // A face at index i reads [i-radius, i+radius). No transverse
    // ghost cells participate. Narrow blocks may have no interior faces.
    constexpr int axis = Dir + 1;
    constexpr int radius = ReconstructorType::requiredNumGhost();
    const auto lo = fmin[axis], hi = fmax[axis];
    const auto launch = [&]( long begin, long end )
    {
        if ( end <= begin )
            return;
        fmin[axis] = begin;
        fmax[axis] = end;
        Kokkos::parallel_for( "euler_flux_dir", policy_t( fmin, fmax ),
                              evaluate );
    };
    if ( region == FaceRegion::Interior )
        launch( lo + radius, hi - radius );
    else if ( region == FaceRegion::Boundary && hi - lo > 2 * radius )
    {
        launch( lo, lo + radius );
        launch( hi - radius, hi );
    }
    else
        launch( lo, hi );
}

//---------------------------------------------------------------------------//
//! Evaluate hyperbolic Euler numerical fluxes on all owned faces.
template <class ModelType, class ReconstructorType, class RiemannType,
          class CellFieldType>
    requires( model::UsesEulerFlux<ModelType>::value &&
              riemann::RiemannSolver<RiemannType, ModelType> )
void computeEulerFlux( FaceFlux<CellFieldType>& face_flux,
                       const CellFieldType& state,
                       const typename ModelType::Params& params,
                       FaceRegion region = FaceRegion::All )
{
    constexpr std::size_t NSD = CellFieldType::num_space_dim;

    computeEulerFluxDir<0, ModelType, ReconstructorType, RiemannType>(
        face_flux.template flux<0>(), state, params, face_flux.limitCounts(),
        region );
    computeEulerFluxDir<1, ModelType, ReconstructorType, RiemannType>(
        face_flux.template flux<1>(), state, params, face_flux.limitCounts(),
        region );
    if constexpr ( NSD == 3 )
    {
        computeEulerFluxDir<2, ModelType, ReconstructorType, RiemannType>(
            face_flux.template flux<2>(), state, params,
            face_flux.limitCounts(), region );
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

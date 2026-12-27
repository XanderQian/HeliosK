//---------------------------------------------------------------------------//
/*!
  \file euler_flux.hpp
  \brief Block-packed Euler and Navier-Stokes face fluxes.

  Gathers the cell conservative stencil around each face, converts each
  stencil point to primitive variables, reconstructs left/right face
  primitives or waves, or differences symmetric two-point fluxes.
  For complete halos, add the viscous terms and limit the total flux before
  writing it to the face-centered field.
*/
#ifndef HELIOSK_FINITE_VOLUME_EULER_FLUX_HPP
#define HELIOSK_FINITE_VOLUME_EULER_FLUX_HPP

#include <stdexcept>
#include <type_traits>

#include <Cabana_Grid.hpp>
#include <Kokkos_Core.hpp>

#include "finite_volume/face_flux.hpp"
#include "finite_volume/viscous_flux.hpp"
#include "hydro/positivity.hpp"
#include "hydro/reconstruction/characteristic.hpp"
#include "hydro/reconstruction/face_stencil.hpp"
#include "hydro/riemann/entropy_flux.hpp"
#include "hydro/riemann/riemann_solver.hpp"
#include "math/precision.hpp"
#include "mesh/field.hpp"
#include "model/euler_model.hpp"
#include "time_integrator/time_step.hpp"

namespace heliosk
{
namespace finite_volume
{
//---------------------------------------------------------------------------//
//! Interior faces require no halo values in any direction.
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
          class State, class Flux, class Counts, class Spacing>
struct EulerFace
{
    State u;
    Flux f;
    typename Model::Params params;
    Counts counts;
    Spacing inv_dx;
    TimeStep dt;
    Kokkos::View<const int**, Kokkos::LayoutRight, typename State::memory_space>
        physical{};
    int ng = 0;

    static constexpr int boundary_width = []
    {
        if constexpr ( std::same_as<Reconstruction, hydro::HybridCentralWeno> )
            return Reconstruction::requiredNumGhost();
        else if constexpr ( requires { Riemann::boundary_width; } )
            return Riemann::boundary_width;
        else
            return 0;
    }();

    static constexpr bool transverse_sensor =
        requires { Riemann::pressureJump( Scalar{}, Scalar{}, params ); };

    KOKKOS_INLINE_FUNCTION void inviscidFlux(
        const Scalar ( &primitive )[2 * Reconstruction::requiredNumGhost()]
                                   [Model::nprim()],
        int b, int i, int j, int k, Scalar* flux ) const
    {
        constexpr int nprim = Model::nprim();
        constexpr int radius = Reconstruction::requiredNumGhost();
        // Pad only genuine domain edges. Internal block faces, periodic
        // wraps and MPI neighbors retain their ordinary central stencil.
        Scalar boundary_weight = 0;
        if constexpr ( boundary_width > 0 )
        {
            const int index = ( Dir == 0 ? i : ( Dir == 1 ? j : k ) ) - ng;
            const int cells = u.extent_int( Dir + 1 ) - 2 * ng;
            const int width = cells < boundary_width ? cells : boundary_width;
            int distance = width;
            if ( physical.data() )
            {
                if ( index < width && physical( b, 2 * Dir ) )
                    distance = index;
                if ( cells - index < distance && physical( b, 2 * Dir + 1 ) )
                    distance = cells - index;
            }
            boundary_weight = Scalar( width - distance ) / width;
        }
        Scalar jump = 0;
        if constexpr ( transverse_sensor )
        {
            constexpr int p = Model::PrimitiveIndex::p;
            constexpr int dim = State::rank - 2;
            jump = Riemann::pressureJump( primitive[radius - 1][p],
                                          primitive[radius][p], params );
            for ( int side = 0; side < 2; ++side )
                for ( int d = 0; d < dim; ++d )
                {
                    if ( d == Dir )
                        continue;
                    for ( int offset = -1; offset <= 1; offset += 2 )
                    {
                        long cell[3] = { i, j, k };
                        cell[Dir] += side - 1;
                        cell[d] += offset;
                        Scalar neighbor[nprim];
                        primitiveAt<Model, dim>( u, b, cell, neighbor, params );
                        jump = Kokkos::max( jump,
                                            Riemann::pressureJump(
                                                primitive[radius - 1 + side][p],
                                                neighbor[p], params ) );
                    }
                }
        }
        Scalar pl[nprim], pr[nprim];
        if constexpr ( std::same_as<Reconstruction, hydro::HybridCentralWeno> )
        {
            int order = Reconstruction::template order<Model>( primitive,
                                                               params, jump );
            // Central pairs crossing a truncated physical stencil support
            // a spurious incoming grid wave. Use upwind characteristics on
            // the three faces that need physical ghost values.
            if ( boundary_weight > 0 && order > 3 )
                order = 3;
            if ( order == 6 )
            {
                riemann::centralFlux<Model>( params, primitive, Dir, flux );
                return;
            }
            if ( order == 1 )
            {
                Scalar speed;
                Riemann::solve( params, primitive[2], primitive[3], Dir, flux,
                                speed, jump );
                return;
            }
            if ( order == 3 )
                hydro::reconstructCharacteristics<hydro::Weno3Z, Dir, Model>(
                    primitive + 1, params, pl, pr );
            else
                hydro::reconstructCharacteristics<hydro::Weno5Z, Dir, Model>(
                    primitive, params, pl, pr );
        }
        else if constexpr ( std::same_as<Reconstruction,
                                         hydro::CharacteristicWeno5Z> )
            Reconstruction::template reconstruct<Dir, Model>( primitive, params,
                                                              pl, pr );
        else
            hydro::reconstructPrimitives<Reconstruction>( primitive, pl, pr );
        const Scalar theta_l =
            hydro::limitFaceState<Model>( primitive[radius - 1], pl, params );
        const Scalar theta_r =
            hydro::limitFaceState<Model>( primitive[radius], pr, params );
        if ( ( theta_l < 1 || theta_r < 1 ) && counts.data() )
            Kokkos::atomic_add( &counts( 0 ), 1ULL );
        if constexpr ( transverse_sensor )
        {
            Scalar speed;
            Riemann::solve( params, pl, pr, Dir, flux, speed, jump );
        }
        else if constexpr ( boundary_width > 0 )
        {
            // Ramp the two-point entropy dissipation down smoothly. An
            // abrupt transition can reflect sound at the inner edge.
            Scalar speed;
            Riemann::solve( params, pl, pr, Dir, flux, speed,
                            boundary_weight * boundary_weight );
        }
        else
            Riemann::solve( params, pl, pr, Dir, flux );
    }

    //! Return the flux limiter fraction so a material interface can count
    //! a limited face only once even when both phases require limiting.
    KOKKOS_INLINE_FUNCTION Scalar evaluate( int b, int i, int j,
                                            int k = 0 ) const
    {
        constexpr int ncons = Model::ncons();
        constexpr int nprim = Model::nprim();
        constexpr int radius = Reconstruction::requiredNumGhost();
        constexpr bool total_flux = !std::is_null_pointer_v<Spacing>;
        Scalar left[ncons], right[ncons];
        Scalar primitive[2 * radius][nprim];
        for ( int s = 0; s < 2 * radius; ++s )
        {
            Scalar q[ncons];
            for ( int c = 0; c < ncons; ++c )
                q[c] = mesh::component( u, b, i + ( Dir == 0 ? s - radius : 0 ),
                                        j + ( Dir == 1 ? s - radius : 0 ),
                                        k + ( Dir == 2 ? s - radius : 0 ), c );
            if constexpr ( total_flux )
            {
                if ( s == radius - 1 )
                    for ( int c = 0; c < ncons; ++c )
                        left[c] = q[c];
                if ( s == radius )
                    for ( int c = 0; c < ncons; ++c )
                        right[c] = q[c];
            }
            Model::consToPrim( q, primitive[s], params );
        }
        Scalar flux[ncons];
        inviscidFlux( primitive, b, i, j, k, flux );
        Scalar theta = 1;
        if constexpr ( total_flux )
        {
            constexpr std::size_t dim = State::rank - 2;
            if constexpr ( model::ViscousModel<Model> )
            {
                if ( params.enabled )
                {
                    const long face[3] = { i, j, k };
                    computeViscousFluxAtFace<Dir, Model, dim>(
                        u, flux, inv_dx, b, face, params, primitive[radius - 1],
                        primitive[radius] );
                }
            }

            const Scalar step = dt;
            if ( step > 0 )
            {
                Scalar beta = 0, velocity = 0;
                for ( std::size_t d = 0; d < dim; ++d )
                    beta += 2 * step * inv_dx( b, d );
                theta = hydro::limitFlux<Model>(
                    left, right, flux, velocity, Dir, beta, params,
                    primitive[radius - 1], primitive[radius] );
            }
        }
        for ( int c = 0; c < ncons; ++c )
            mesh::component( f, b, i, j, k, c ) = flux[c];
        return theta;
    }

    KOKKOS_INLINE_FUNCTION void operator()( int b, int i, int j,
                                            int k = 0 ) const
    {
        const Scalar theta = evaluate( b, i, j, k );
        if ( theta != 1 && counts.data() )
        {
            Kokkos::atomic_add( &counts( 1 ), 1ULL );
            if ( theta < 0 )
                Kokkos::atomic_add( &counts( 2 ), 1ULL );
        }
    }
};

//! Evaluate numerical fluxes on all faces bounding owned cells along Dir.
template <int Dir, class ModelType, class ReconstructorType, class RiemannType,
          class CellFieldType, class FaceFieldType,
          class Spacing = std::nullptr_t>
    requires( model::EulerFluxModel<ModelType> &&
              riemann::RiemannSolver<RiemannType, ModelType> )
void computeEulerFluxDir(
    FaceFieldType& flux_field, const CellFieldType& state,
    const typename ModelType::Params& params,
    Kokkos::View<unsigned long long*, typename CellFieldType::FieldMemory>
        counts = {},
    FaceRegion region = FaceRegion::All,
    const typename CellFieldType::ExecutionSpace& exec = {},
    Spacing inv_dx = nullptr, TimeStep dt = 0,
    Kokkos::View<const int**, Kokkos::LayoutRight,
                 typename CellFieldType::FieldMemory>
        physical = {} )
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

    using ExecutionSpace = typename CellFieldType::ExecutionSpace;
    using CellRange = Kokkos::MDRangePolicy<
        ExecutionSpace, Kokkos::Rank<NSD + 1>, Kokkos::IndexType<long>,
        Kokkos::Experimental::WorkItemProperty::HintLightWeight_t>;
    const EulerFace<Dir, ModelType, ReconstructorType, RiemannType,
                    typename CellFieldType::FieldValues,
                    typename FaceFieldType::FieldValues, decltype( counts ),
                    Spacing>
        evaluate{ state.view(), flux_field.view(),
                  params,       counts,
                  inv_dx,       dt,
                  physical,     state.layout()->localGrid()->haloCellWidth() };

    // A face at index i reads [i-radius, i+radius) along the normal.
    // The shock sensor also needs the two adjacent transverse rows.
    constexpr int axis = Dir + 1;
    constexpr int radius = ReconstructorType::requiredNumGhost();
    const auto lo = fmin[axis], hi = fmax[axis];
    const auto launch = [&]( long begin, long end )
    {
        if ( end <= begin )
            return;
        fmin[axis] = begin;
        fmax[axis] = end;
#ifdef KOKKOS_ENABLE_CUDA
        if constexpr ( std::is_same_v<ExecutionSpace, Kokkos::Cuda> &&
                       !std::is_null_pointer_v<Spacing> )
        {
            // WENO and viscous gradients keep many registers live. Limit
            // each tile to four warps and keep the block dimension contiguous.
            using Faces = Kokkos::MDRangePolicy<
                ExecutionSpace, Kokkos::Rank<NSD + 1>, Kokkos::IndexType<int>,
                Kokkos::LaunchBounds<128, 3>,
                Kokkos::Experimental::WorkItemProperty::HintLightWeight_t>;
            Kokkos::Array<long, NSD + 1> tile{};
            tile[0] = 32;
            tile[1] = tile[2] = 2;
            if constexpr ( NSD == 3 )
                tile[3] = 1;
            Kokkos::parallel_for( "total_face_flux",
                                  Faces( exec, fmin, fmax, tile ), evaluate );
            return;
        }
#endif
        Kokkos::parallel_for( "euler_flux_dir", CellRange( exec, fmin, fmax ),
                              evaluate );
    };
    if ( region == FaceRegion::All )
    {
        launch( lo, hi );
        return;
    }
    // Strip each transverse slab before launching the normal slabs, so
    // no edge or corner face is evaluated twice during MPI overlap.
    if constexpr ( decltype( evaluate )::transverse_sensor )
        for ( int d = 1; d <= static_cast<int>( NSD ); ++d )
        {
            if ( d == axis )
                continue;
            const auto lower = fmin[d], upper = fmax[d];
            if ( upper - lower <= 2 )
            {
                if ( region == FaceRegion::Boundary )
                    launch( lo, hi );
                return;
            }
            if ( region == FaceRegion::Boundary )
            {
                fmax[d] = lower + 1;
                launch( lo, hi );
                fmin[d] = upper - 1;
                fmax[d] = upper;
                launch( lo, hi );
            }
            fmin[d] = lower + 1;
            fmax[d] = upper - 1;
        }
    if ( region == FaceRegion::Interior )
        launch( lo + radius, hi - radius );
    else if ( hi - lo > 2 * radius )
    {
        launch( lo, lo + radius );
        launch( hi - radius, hi );
    }
    else
        launch( lo, hi );
}

//---------------------------------------------------------------------------//
//! Without cell spacings only the hyperbolic flux is evaluated. This lets
//! MPI overlap the interior reconstruction with the transverse halo exchange.
template <class ModelType, class ReconstructorType, class RiemannType,
          class CellFieldType, class Spacing = std::nullptr_t>
    requires( model::EulerFluxModel<ModelType> &&
              riemann::RiemannSolver<RiemannType, ModelType> )
void computeEulerFlux( FaceFlux<CellFieldType>& face_flux,
                       const CellFieldType& state,
                       const typename ModelType::Params& params,
                       FaceRegion region = FaceRegion::All,
                       const typename CellFieldType::ExecutionSpace& exec = {},
                       Spacing inv_dx = nullptr, TimeStep dt = 0,
                       Kokkos::View<const int**, Kokkos::LayoutRight,
                                    typename CellFieldType::FieldMemory>
                           physical = {} )
{
    constexpr std::size_t NSD = CellFieldType::num_space_dim;

    computeEulerFluxDir<0, ModelType, ReconstructorType, RiemannType>(
        face_flux.template flux<0>(), state, params, face_flux.limitCounts(),
        region, exec, inv_dx, dt, physical );
    computeEulerFluxDir<1, ModelType, ReconstructorType, RiemannType>(
        face_flux.template flux<1>(), state, params, face_flux.limitCounts(),
        region, exec, inv_dx, dt, physical );
    if constexpr ( NSD == 3 )
    {
        computeEulerFluxDir<2, ModelType, ReconstructorType, RiemannType>(
            face_flux.template flux<2>(), state, params,
            face_flux.limitCounts(), region, exec, inv_dx, dt, physical );
    }
}

//! Compute the limited total flux, leaving coarse-fine synchronization
//! to the cell balance (regular or cut cell).
template <class ModelType, class ReconstructorType, class RiemannType,
          class CellFieldType, class MeshType>
void computeFaceFluxes(
    FaceFlux<CellFieldType>& face_flux, const CellFieldType& state,
    const MeshType& mesh, const typename ModelType::Params& params, TimeStep dt,
    const typename CellFieldType::ExecutionSpace& exec = {} )
{
    const auto inv_dx =
        mesh.template blockInvCellSizes<typename CellFieldType::FieldMemory>();
    computeEulerFlux<ModelType, ReconstructorType, RiemannType>(
        face_flux, state, params, FaceRegion::All, exec, inv_dx, dt,
        mesh.template physicalBoundaryMasks<
            typename CellFieldType::FieldMemory>() );
}

//---------------------------------------------------------------------------//
//! Limit the total flux, including viscous terms, before fine-to-coarse
//! restriction. A face shared by two same-level blocks has identical inputs.
template <int Dir, class M, class Field, class Faces, class Mesh>
void limitFluxDir( const Field& state, Faces& faces, const Mesh& mesh,
                   const typename M::Params& params, TimeStep dt,
                   const typename Field::ExecutionSpace& exec = {} )
{
    constexpr auto nsd = Field::num_space_dim;
    constexpr int n = M::ncons();
    const auto u = state.view();
    const auto f = faces.template flux<Dir>().view();
    const auto counts = faces.limitCounts();
    const auto inv_dx =
        mesh.template blockInvCellSizes<typename Field::FieldMemory>();
    const auto shape = mesh.blockCells();
    const int ng = mesh.haloWidth();
    const int nx = shape[0] + ( Dir == 0 ), ny = shape[1] + ( Dir == 1 );
    int count = nx * ny;
    if constexpr ( nsd == 3 )
        count *= shape[2] + ( Dir == 2 );
    using ExecutionSpace = typename Field::ExecutionSpace;
    Kokkos::parallel_for(
        "limit_compressible_flux",
        Kokkos::RangePolicy<
            ExecutionSpace,
            Kokkos::Experimental::WorkItemProperty::HintLightWeight_t>(
            exec, 0, mesh.numLocalBlocks() * count ),
        KOKKOS_LAMBDA( int index ) {
            // NVCC requires capture before the first if constexpr.
            (void)u;
            (void)f;
            (void)params;
            const int b = index / count, offset = index % count;
            const int i = ng + offset % nx, j = ng + offset / nx % ny,
                      k = ng + offset / ( nx * ny );
            Scalar beta = 0;
            const Scalar step = dt;
            if ( step <= 0 )
                return;
            for ( std::size_t d = 0; d < nsd; ++d )
                beta += 2 * step * inv_dx( b, d );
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
            if constexpr ( model::ConservativeLevelSet<M> )
            {
                if constexpr ( nsd == 3 )
                    velocity = f( b, i, j, k, n );
                else
                    velocity = f( b, i, j, n );
            }
            Scalar theta;
            if constexpr ( model::SharpInterface<M> )
            {
                const int g = M::ConservedIndex::gas;
                const Scalar liquid =
                    l[M::ConservedIndex::phi] < 0 &&
                            r[M::ConservedIndex::phi] < 0
                        ? 1
                        : hydro::limitFlux<typename M::Phase>(
                              l, r, flux, velocity, Dir, beta, params.liquid );
                const Scalar gas = l[M::ConservedIndex::phi] >= 0 &&
                                           r[M::ConservedIndex::phi] >= 0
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
            if constexpr ( model::ConservativeLevelSet<M> )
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
                      const typename M::Params& params, TimeStep dt,
                      const typename Field::ExecutionSpace& exec = {} )
{
    if ( !dt.needsFluxLimit() )
        return;
    limitFluxDir<0, M>( state, faces, mesh, params, dt, exec );
    limitFluxDir<1, M>( state, faces, mesh, params, dt, exec );
    if constexpr ( Field::num_space_dim == 3 )
        limitFluxDir<2, M>( state, faces, mesh, params, dt, exec );
}

} // namespace finite_volume
} // namespace heliosk

#endif // end HELIOSK_FINITE_VOLUME_EULER_FLUX_HPP

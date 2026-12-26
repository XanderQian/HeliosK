//---------------------------------------------------------------------------//
/*!
  \file flux_divergence.hpp
  \brief Model-dispatched finite-volume spatial right-hand side assembly.

  Computes the model-dependent face fluxes, synchronizes the total flux at
  coarse-fine interfaces, and expands the flux divergence directly onto the
  owned cells of the RHS field.
*/
#ifndef HELIOSK_FINITE_VOLUME_FLUX_DIVERGENCE_HPP
#define HELIOSK_FINITE_VOLUME_FLUX_DIVERGENCE_HPP

#include <Cabana_Grid.hpp>
#include <Kokkos_Core.hpp>

#include "finite_volume/euler_flux.hpp"
#include "finite_volume/viscous_flux.hpp"
#include "multiphase/conservative_level_set.hpp"
#ifdef HELIOSK_MODEL_SHARP_INTERFACE
#include "multiphase/ghost_fluid.hpp"
#endif
#include "time_integrator/time_step.hpp"

namespace heliosk
{
namespace finite_volume
{
//! A named kernel keeps CUDA dispatch independent of the translation unit
//! that first evaluates a given reconstruction policy.
template <class M, class CellView, class FaceView, class Spacing>
struct FluxDivergence
{
    static constexpr int dim = CellView::rank - 2;
    CellView rhs, state;
    Spacing inv_dx;
    typename M::Params params;
    Kokkos::Array<FaceView, dim> flux;
    Kokkos::View<const int*, typename CellView::memory_space> radial;

    KOKKOS_INLINE_FUNCTION Scalar divergence( int b, int i, int j, int k,
                                              int c ) const
    {
        Scalar sum = 0;
        for ( int d = 0; d < dim; ++d )
            sum += ( mesh::component( flux[d], b, i + ( d == 0 ),
                                      j + ( d == 1 ), k + ( d == 2 ), c ) -
                     mesh::component( flux[d], b, i, j, k, c ) ) *
                   inv_dx( b, d );
        if constexpr ( dim == 2 )
        {
            if ( radial.data() )
            {
                // Integral over an annulus, written as a Cartesian difference
                // plus the mean radial flux divided by r. Subtract pressure
                // before multiplying by 1/r to preserve a quiescent fluid.
                const Scalar inv_r = inv_dx( b, 1 ) / ( radial( b ) + j + 0.5 );
                Scalar mean =
                    0.5 * ( flux[1]( b, i, j + 1, c ) + flux[1]( b, i, j, c ) );
                if ( c == M::ConservedIndex::rhou + 1 )
                {
                    const long center[2] = { i, j };
                    Scalar p[M::nprim()];
                    primitiveAt<M, 2>( state, b, center, p, params );
                    mean -= p[M::PrimitiveIndex::p];
                    if constexpr ( model::ViscousModel<M> )
                    {
                        if ( params.enabled )
                        {
                            const Scalar hoop_strain =
                                p[M::PrimitiveIndex::u + 1] * inv_r;
                            Scalar dilatation = hoop_strain;
                            for ( int d = 0; d < 2; ++d )
                            {
                                const long lo[2] = { i - ( d == 0 ),
                                                     j - ( d == 1 ) };
                                const long hi[2] = { i + ( d == 0 ),
                                                     j + ( d == 1 ) };
                                dilatation +=
                                    0.5 * inv_dx( b, d ) *
                                    ( velocityAt<M, 2>( state, b, hi, d ) -
                                      velocityAt<M, 2>( state, b, lo, d ) );
                            }
                            mean +=
                                2 * M::shearViscosity( params ) * hoop_strain +
                                M::secondViscosity( params ) * dilatation;
                        }
                    }
                }
                sum += mean * inv_r;
            }
        }
        return sum;
    }

    KOKKOS_INLINE_FUNCTION void operator()( int b, int i, int j, int k,
                                            int c ) const
    {
        Scalar rate = -divergence( b, i, j, k, c );
        if constexpr ( model::ConservativeLevelSet<M> )
        {
            if ( c == M::ConservedIndex::alpha )
            {
                Scalar conserved[M::ncons()];
                for ( int m = 0; m < M::ncons(); ++m )
                    conserved[m] = mesh::component( state, b, i, j, k, m );
                rate += M::volumeDilatationCoefficient( conserved, params ) *
                        divergence( b, i, j, k, M::ncons() );
            }
        }
        mesh::component( rhs, b, i, j, k, c ) = rate;
    }

    KOKKOS_INLINE_FUNCTION void operator()( int b, int i, int j, int c ) const
    {
        ( *this )( b, i, j, 0, c );
    }
};

//---------------------------------------------------------------------------//
template <class ModelType, class ReconstructorType, class RiemannType,
          class CellFieldType, class MeshType, int NumExtra>
void computeFluxBalance(
    CellFieldType& rhs, const CellFieldType& state,
    FaceFlux<CellFieldType, NumExtra>& face_flux, const MeshType& mesh,
    const typename ModelType::Params& params, TimeStep dt = 0,
    FaceRegion remaining = FaceRegion::All,
    const typename CellFieldType::ExecutionSpace& exec = {} )
{
    static_assert( model::EulerFluxModel<ModelType>,
                   "computeFluxBalance: no RHS implementation for ModelType" );
    constexpr std::size_t NSD = CellFieldType::num_space_dim;

#ifdef HELIOSK_MODEL_SHARP_INTERFACE
    if constexpr ( model::SharpInterface<ModelType> )
    {
        multiphase::sharp::computeRhs( rhs, state, face_flux, mesh, params, dt,
                                       exec );
    }
    else
    {
#endif
        if constexpr ( model::ConservativeLevelSet<ModelType> )
        {
            static_assert( NumExtra == 3 );
            multiphase::computeLevelSetFlux<0, ReconstructorType>(
                state, face_flux.template flux<0>(), mesh, params,
                face_flux.limitCounts(), exec );
            multiphase::computeLevelSetFlux<1, ReconstructorType>(
                state, face_flux.template flux<1>(), mesh, params,
                face_flux.limitCounts(), exec );
            if constexpr ( NSD == 3 )
                multiphase::computeLevelSetFlux<2, ReconstructorType>(
                    state, face_flux.template flux<2>(), mesh, params,
                    face_flux.limitCounts(), exec );
        }
        else if ( remaining == FaceRegion::All &&
                  !( model::ViscousModel<ModelType> && mesh.axisymmetric() ) )
            computeFaceFluxes<ModelType, ReconstructorType, RiemannType>(
                face_flux, state, mesh, params, dt, exec );
        else
            computeEulerFlux<ModelType, ReconstructorType, RiemannType>(
                face_flux, state, params, remaining, exec, nullptr, 0,
                mesh.template physicalBoundaryMasks<
                    typename CellFieldType::FieldMemory>() );

        // The mixture limiter uses the stage dt to limit the contact velocity
        // and regularized flux together, before coarse-fine restriction.
        // Overlapped Euler faces also need a separate pass after halo exchange.
        if ( model::ConservativeLevelSet<ModelType> ||
             remaining != FaceRegion::All ||
             ( model::ViscousModel<ModelType> && mesh.axisymmetric() ) )
        {
            if constexpr ( model::ViscousModel<ModelType> )
                addViscousFlux<ModelType>( face_flux, state, mesh, params,
                                           exec );
            limitFaceFluxes<ModelType>( state, face_flux, mesh, params, dt,
                                        exec );
        }

        // Collective across MPI ranks even when a rank owns zero local blocks.
        face_flux.synchronize( exec );

        auto owned =
            rhs.indexSpace( Cabana::Grid::Own(), Cabana::Grid::Local() );
        if ( owned.size() == 0 )
            return;

        using ExecutionSpace = typename CellFieldType::ExecutionSpace;
        using FieldMemory = typename CellFieldType::FieldMemory;
        const auto inv_dx = mesh.template blockInvCellSizes<FieldMemory>();
        using Kernel =
            FluxDivergence<ModelType, typename CellFieldType::FieldValues,
                           decltype( face_flux.template flux<0>().view() ),
                           decltype( inv_dx )>;
        Kernel divergence{ rhs.view(), state.view(), inv_dx,
                           params,     {},           mesh.radialIndices() };
        divergence.flux[0] = face_flux.template flux<0>().view();
        divergence.flux[1] = face_flux.template flux<1>().view();
        if constexpr ( NSD == 3 )
            divergence.flux[2] = face_flux.template flux<2>().view();
        using CellRange = Kokkos::MDRangePolicy<
            ExecutionSpace, Kokkos::Rank<NSD + 2>,
            Kokkos::Experimental::WorkItemProperty::HintLightWeight_t>;
        Kokkos::parallel_for( "flux_divergence",
                              CellRange( exec, owned.min(), owned.max() ),
                              divergence );
        if constexpr ( model::ConservativeLevelSet<ModelType> )
            multiphase::addSurfaceTensionRhs( state, rhs, face_flux, mesh,
                                              params, exec );
#ifdef HELIOSK_MODEL_SHARP_INTERFACE
    }
#endif
}

} // namespace finite_volume
} // namespace heliosk

#endif // end HELIOSK_FINITE_VOLUME_FLUX_DIVERGENCE_HPP

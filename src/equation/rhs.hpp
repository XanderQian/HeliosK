#ifndef HELIOSK_EQUATION_RHS_HPP
#define HELIOSK_EQUATION_RHS_HPP

#include <Cabana_Grid.hpp>
#include <Kokkos_Core.hpp>

#include "equation/euler_flux.hpp"
#include "equation/viscous_flux.hpp"
#include "multiphase/level_set.hpp"
#ifdef HELIOSK_MODEL_SHARP_INTERFACE
#include "multiphase/sharp_interface.hpp"
#endif

namespace heliosk
{
namespace equation
{

//---------------------------------------------------------------------------//
/*!
  \file rhs.hpp
  \brief Model-dispatched finite-volume spatial right-hand side assembly.

  Computes the model-dependent face fluxes, synchronizes the total flux at
  coarse-fine interfaces, and expands the flux divergence directly onto the
  owned cells of the RHS field.
*/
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

    KOKKOS_INLINE_FUNCTION Scalar divergence( int b, int i, int j, int k,
                                              int c ) const
    {
        Scalar sum = 0;
        for ( int d = 0; d < dim; ++d )
            sum += ( field::component( flux[d], b, i + ( d == 0 ),
                                       j + ( d == 1 ), k + ( d == 2 ), c ) -
                     field::component( flux[d], b, i, j, k, c ) ) *
                   inv_dx( b, d );
        return sum;
    }

    KOKKOS_INLINE_FUNCTION void operator()( int b, int i, int j, int k,
                                            int c ) const
    {
        Scalar rate = -divergence( b, i, j, k, c );
        if constexpr ( requires { M::has_level_set; } )
        {
            if ( c == M::CIdx::alpha )
            {
                Scalar conserved[M::ncons()];
                for ( int m = 0; m < M::ncons(); ++m )
                    conserved[m] = field::component( state, b, i, j, k, m );
                rate += M::volumeDilatationCoefficient( conserved, params ) *
                        divergence( b, i, j, k, M::ncons() );
            }
        }
        field::component( rhs, b, i, j, k, c ) = rate;
    }

    KOKKOS_INLINE_FUNCTION void operator()( int b, int i, int j, int c ) const
    {
        ( *this )( b, i, j, 0, c );
    }
};

//---------------------------------------------------------------------------//
template <class ModelType, class ReconstructorType, class RiemannType,
          class CellFieldType, class MeshType, int NumExtra>
void computeRHS( CellFieldType& rhs, const CellFieldType& state,
                 FaceFlux<CellFieldType, NumExtra>& face_flux,
                 const MeshType& mesh, const typename ModelType::Params& params,
                 Scalar dt = 0, FaceRegion remaining = FaceRegion::All )
{
    static_assert( model::UsesEulerFlux<ModelType>::value,
                   "computeRHS: no RHS implementation for ModelType" );
    constexpr std::size_t NSD = CellFieldType::num_space_dim;

#ifdef HELIOSK_MODEL_SHARP_INTERFACE
    if constexpr ( requires { ModelType::has_sharp_interface; } )
    {
        multiphase::sharp::computeRhs( rhs, state, face_flux, mesh, params,
                                       dt );
    }
    else
    {
#endif
        if constexpr ( requires { ModelType::has_level_set; } )
        {
            static_assert( NumExtra == 3 );
            multiphase::computeLevelSetFlux<0, ReconstructorType>(
                state, face_flux.template flux<0>(), mesh, params,
                face_flux.limitCounts() );
            multiphase::computeLevelSetFlux<1, ReconstructorType>(
                state, face_flux.template flux<1>(), mesh, params,
                face_flux.limitCounts() );
            if constexpr ( NSD == 3 )
                multiphase::computeLevelSetFlux<2, ReconstructorType>(
                    state, face_flux.template flux<2>(), mesh, params,
                    face_flux.limitCounts() );
        }
        else
            computeEulerFlux<ModelType, ReconstructorType, RiemannType>(
                face_flux, state, params, remaining );

        // Diffusive fluxes share the hyperbolic face storage and must therefore
        // be computed before coarse-fine flux synchronization. That makes the
        // conservation fix at refinement interfaces apply to the total flux.
        if constexpr ( model::IsViscousModel<ModelType>::value )
            addViscousFlux<ModelType>( face_flux, state, mesh, params );

        limitFaceFluxes<ModelType>( state, face_flux, mesh, params, dt );
        // Collective across MPI ranks even when a rank owns zero local blocks.
        face_flux.synchronize();

        auto owned =
            rhs.indexSpace( Cabana::Grid::Own(), Cabana::Grid::Local() );
        if ( owned.size() == 0 )
            return;

        using exec_space = typename CellFieldType::execution_space;
        using mem_space = typename CellFieldType::memory_space;
        const auto inv_dx = mesh.template blockInvCellSizes<mem_space>();
        using Kernel =
            FluxDivergence<ModelType, typename CellFieldType::view_type,
                           decltype( face_flux.template flux<0>().view() ),
                           decltype( inv_dx )>;
        Kernel divergence{ rhs.view(), state.view(), inv_dx, params, {} };
        divergence.flux[0] = face_flux.template flux<0>().view();
        divergence.flux[1] = face_flux.template flux<1>().view();
        if constexpr ( NSD == 3 )
            divergence.flux[2] = face_flux.template flux<2>().view();
        Kokkos::parallel_for(
            "flux_divergence",
            Cabana::Grid::createExecutionPolicy( owned, exec_space() ),
            divergence );
        if constexpr ( requires { ModelType::has_level_set; } )
            multiphase::addSurfaceTensionRhs( state, rhs, face_flux, mesh,
                                              params );
#ifdef HELIOSK_MODEL_SHARP_INTERFACE
    }
#endif
}

} // namespace equation
} // namespace heliosk

#endif // end HELIOSK_EQUATION_RHS_HPP

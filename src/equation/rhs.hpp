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
            multiphase::computeLevelSetFlux<0>(
                state, face_flux.template flux<0>(), mesh, params );
            multiphase::computeLevelSetFlux<1>(
                state, face_flux.template flux<1>(), mesh, params );
            if constexpr ( NSD == 3 )
                multiphase::computeLevelSetFlux<2>(
                    state, face_flux.template flux<2>(), mesh, params );
        }
        else
            computeEulerFlux<ModelType, ReconstructorType, RiemannType>(
                face_flux, state, params, remaining );

        // Diffusive fluxes share the hyperbolic face storage and must therefore
        // be computed before coarse-fine flux synchronization. That makes the
        // conservation fix at refinement interfaces apply to the total flux.
        if constexpr ( model::IsViscousModel<ModelType>::value )
        {
            computeViscousFluxDir<0, ModelType>( face_flux.template flux<0>(),
                                                 state, mesh, params );
            computeViscousFluxDir<1, ModelType>( face_flux.template flux<1>(),
                                                 state, mesh, params );
            if constexpr ( NSD == 3 )
            {
                computeViscousFluxDir<2, ModelType>(
                    face_flux.template flux<2>(), state, mesh, params );
            }
        }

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
        auto r_view = rhs.view();
        const auto u_view = state.view();

        if constexpr ( NSD == 3 )
        {
            auto fx = face_flux.template flux<0>().view();
            auto fy = face_flux.template flux<1>().view();
            auto fz = face_flux.template flux<2>().view();

            Kokkos::parallel_for(
                "flux_divergence",
                Cabana::Grid::createExecutionPolicy( owned, exec_space() ),
                KOKKOS_LAMBDA( const int b, const int i, const int j,
                               const int k, const int c ) {
                    // NVCC requires capture before the first if constexpr.
                    (void)u_view;
                    (void)params;
                    r_view( b, i, j, k, c ) =
                        -( ( fx( b, i + 1, j, k, c ) - fx( b, i, j, k, c ) ) *
                               inv_dx( b, 0 ) +
                           ( fy( b, i, j + 1, k, c ) - fy( b, i, j, k, c ) ) *
                               inv_dx( b, 1 ) +
                           ( fz( b, i, j, k + 1, c ) - fz( b, i, j, k, c ) ) *
                               inv_dx( b, 2 ) );
                    if constexpr ( requires { ModelType::has_level_set; } )
                    {
                        if ( c == ModelType::CIdx::alpha )
                        {
                            Scalar conserved[ModelType::ncons()];
                            for ( int m = 0; m < ModelType::ncons(); ++m )
                                conserved[m] = u_view( b, i, j, k, m );
                            r_view( b, i, j, k, c ) +=
                                ModelType::volumeDilatationCoefficient(
                                    conserved, params ) *
                                ( ( fx( b, i + 1, j, k, ModelType::ncons() ) -
                                    fx( b, i, j, k, ModelType::ncons() ) ) *
                                      inv_dx( b, 0 ) +
                                  ( fy( b, i, j + 1, k, ModelType::ncons() ) -
                                    fy( b, i, j, k, ModelType::ncons() ) ) *
                                      inv_dx( b, 1 ) +
                                  ( fz( b, i, j, k + 1, ModelType::ncons() ) -
                                    fz( b, i, j, k, ModelType::ncons() ) ) *
                                      inv_dx( b, 2 ) );
                        }
                    }
                } );
        }
        else
        {
            auto fx = face_flux.template flux<0>().view();
            auto fy = face_flux.template flux<1>().view();

            Kokkos::parallel_for(
                "flux_divergence",
                Cabana::Grid::createExecutionPolicy( owned, exec_space() ),
                KOKKOS_LAMBDA( const int b, const int i, const int j,
                               const int c ) {
                    // NVCC requires capture before the first if constexpr.
                    (void)u_view;
                    (void)params;
                    r_view( b, i, j, c ) =
                        -( ( fx( b, i + 1, j, c ) - fx( b, i, j, c ) ) *
                               inv_dx( b, 0 ) +
                           ( fy( b, i, j + 1, c ) - fy( b, i, j, c ) ) *
                               inv_dx( b, 1 ) );
                    if constexpr ( requires { ModelType::has_level_set; } )
                    {
                        if ( c == ModelType::CIdx::alpha )
                        {
                            Scalar conserved[ModelType::ncons()];
                            for ( int m = 0; m < ModelType::ncons(); ++m )
                                conserved[m] = u_view( b, i, j, m );
                            r_view( b, i, j, c ) +=
                                ModelType::volumeDilatationCoefficient(
                                    conserved, params ) *
                                ( ( fx( b, i + 1, j, ModelType::ncons() ) -
                                    fx( b, i, j, ModelType::ncons() ) ) *
                                      inv_dx( b, 0 ) +
                                  ( fy( b, i, j + 1, ModelType::ncons() ) -
                                    fy( b, i, j, ModelType::ncons() ) ) *
                                      inv_dx( b, 1 ) );
                        }
                    }
                } );
        }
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

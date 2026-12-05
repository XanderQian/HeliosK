#ifndef HELIOSK_EQUATION_RHS_HPP
#define HELIOSK_EQUATION_RHS_HPP

#include <Cabana_Grid.hpp>
#include <Kokkos_Core.hpp>

#include "equation/euler_flux.hpp"
#include "equation/viscous_flux.hpp"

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
          class CellFieldType, class MeshType>
void computeRHS( CellFieldType& rhs, const CellFieldType& state,
                 FaceFlux<CellFieldType>& face_flux, const MeshType& mesh,
                 const typename ModelType::Params& params )
{
    static_assert( model::UsesEulerFlux<ModelType>::value,
                   "computeRHS: no RHS implementation for ModelType" );
    constexpr std::size_t NSD = CellFieldType::num_space_dim;

    computeEulerFlux<ModelType, ReconstructorType, RiemannType>(
        face_flux, state, params );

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
            computeViscousFluxDir<2, ModelType>( face_flux.template flux<2>(),
                                                 state, mesh, params );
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
            "flux_divergence",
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
            "flux_divergence",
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

#endif // end HELIOSK_EQUATION_RHS_HPP

//---------------------------------------------------------------------------//
/*!
  \file cell_state.hpp
  \brief Initial-condition case concept and block-packed field initializer.

  Every problem setup in src/initial_conditions/ is a self-contained functor
  with built-in state constants or explicitly parsed SI laser-target parameters
  that maps cell-center coordinates (x, xi) to a conservative state vector U:

    - x[d]  : physical coordinate in [low_d, high_d];
    - xi[d] : normalized coordinate (x[d] - low_d) / (high_d - low_d) in [0,1].
*/
#ifndef HELIOSK_INITIAL_CONDITIONS_CELL_STATE_HPP
#define HELIOSK_INITIAL_CONDITIONS_CELL_STATE_HPP

#include <concepts>

#include <Cabana_Grid.hpp>
#include <Kokkos_Core.hpp>

#include "math/precision.hpp"
#include "mesh/field.hpp"
#include "model/conservation_laws.hpp"

namespace heliosk
{
namespace initial_conditions
{
template <class C, class M>
concept InitialCase =
    model::PhysicalModel<M> &&
    requires( const C& ic, const Kokkos::Array<Scalar, Dim>& x,
              const Kokkos::Array<Scalar, Dim>& xi, Scalar* U,
              const typename M::Params& params ) {
        { ic( x, xi, U, params ) } noexcept -> std::same_as<void>;
    };

//---------------------------------------------------------------------------//
//! Populate owned cells of a conservative field from an InitialCase functor.
template <class CaseType, class MeshType, class FieldType>
    requires InitialCase<CaseType, typename CaseType::ModelType>
void initializeCase( const MeshType& mesh, FieldType& state,
                     const typename CaseType::ModelType::Params& params,
                     const CaseType& ic = {} )
{
    using M = typename CaseType::ModelType;
    using ExecutionSpace = typename FieldType::ExecutionSpace;
    using FieldMemory = typename FieldType::FieldMemory;
    constexpr std::size_t NSD = FieldType::num_space_dim;
    constexpr int ncons = M::ncons();

    auto own_local = mesh.localGrid()->indexSpace(
        Cabana::Grid::Own(), Cabana::Grid::Cell(), Cabana::Grid::Local() );
    if ( own_local.size() == 0 )
        return;

    const auto block_x0 = mesh.template blockLowCorners<FieldMemory>();
    const auto block_dx = mesh.template blockCellSizes<FieldMemory>();
    const int ng = mesh.haloWidth();

    Kokkos::Array<Scalar, NSD> prob_lo, inv_extent;
    for ( std::size_t d = 0; d < NSD; ++d )
    {
        prob_lo[d] = mesh.globalMesh()->lowCorner( d );
        inv_extent[d] = Scalar( 1.0 ) / mesh.globalMesh()->extent( d );
    }

    auto u_view = state.view();
    Kokkos::parallel_for(
        "initial_conditions",
        Cabana::Grid::createExecutionPolicy( own_local, ExecutionSpace{} ),
        KOKKOS_LAMBDA( long b, long i, long j, long k = 0 ) {
            const long cell[3] = { i, j, k };
            Kokkos::Array<Scalar, NSD> x, xi;
            for ( std::size_t d = 0; d < NSD; ++d )
            {
                x[d] = block_x0( b, d ) +
                       ( cell[d] - ng + 0.5 ) * block_dx( b, d );
                xi[d] = ( x[d] - prob_lo[d] ) * inv_extent[d];
            }
            Scalar conserved[ncons];
            ic( x, xi, conserved, params );
            for ( int m = 0; m < ncons; ++m )
                mesh::component( u_view, b, i, j, k, m ) = conserved[m];
        } );
    Kokkos::fence();
}

} // namespace initial_conditions
} // namespace heliosk

#endif // end HELIOSK_INITIAL_CONDITIONS_CELL_STATE_HPP

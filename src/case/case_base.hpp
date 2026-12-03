#ifndef HELIOSK_CASE_CASE_BASE_HPP
#define HELIOSK_CASE_CASE_BASE_HPP

#include <concepts>

#include <Cabana_Grid.hpp>
#include <Kokkos_Core.hpp>

#include "model/model.hpp"
#include "types.hpp"

namespace heliosk
{
namespace cases
{

//---------------------------------------------------------------------------//
/*!
  \file case_base.hpp
  \brief Initial-condition case concept and device field initializer.

  Every problem setup in src/case/ is a self-contained functor with hard-coded
  physical state constants (never parsed from external input files) that maps
  cell-center coordinates (x, xi) to a conservative state vector U:

    - x[d]  : physical coordinate in [low_d, high_d];
    - xi[d] : normalized coordinate (x[d] - low_d) / (high_d - low_d) in [0,1].
*/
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
    using exec_space = typename FieldType::execution_space;
    constexpr std::size_t NSD = FieldType::num_space_dim;
    constexpr int ncons = M::ncons();

    auto own_local = mesh.localGrid()->indexSpace(
        Cabana::Grid::Own(), Cabana::Grid::Cell(), Cabana::Grid::Local() );
    auto own_global = mesh.localGrid()->indexSpace(
        Cabana::Grid::Own(), Cabana::Grid::Cell(), Cabana::Grid::Global() );

    Kokkos::Array<long, NSD> global_offset;
    Kokkos::Array<Scalar, NSD> prob_lo, dx, inv_extent;
    for ( std::size_t d = 0; d < NSD; ++d )
    {
        global_offset[d] = own_global.min( d ) - own_local.min( d );
        prob_lo[d] = mesh.globalMesh()->lowCorner( d );
        dx[d] = mesh.cellSize( d );
        inv_extent[d] = Scalar( 1.0 ) / mesh.globalMesh()->extent( d );
    }

    auto u_view = state.view();
    Kokkos::Array<long, NSD> cmin, cmax;
    for ( std::size_t d = 0; d < NSD; ++d )
    {
        cmin[d] = own_local.min( d );
        cmax[d] = own_local.max( d );
    }
    using policy_t = Kokkos::MDRangePolicy<exec_space, Kokkos::Rank<NSD>,
                                           Kokkos::IndexType<long>>;

    if constexpr ( NSD == 3 )
    {
        Kokkos::parallel_for(
            "case_initialize", policy_t( cmin, cmax ),
            KOKKOS_LAMBDA( const long i, const long j, const long k ) {
                const long ijk[3] = { i, j, k };
                Kokkos::Array<Scalar, 3> x, xi;
                for ( int d = 0; d < 3; ++d )
                {
                    const Scalar rel =
                        ( static_cast<Scalar>( ijk[d] + global_offset[d] ) +
                          Scalar( 0.5 ) ) *
                        dx[d];
                    x[d] = prob_lo[d] + rel;
                    xi[d] = rel * inv_extent[d];
                }
                Scalar U[ncons];
                ic( x, xi, U, params );
                for ( int m = 0; m < ncons; ++m )
                    u_view( i, j, k, m ) = U[m];
            } );
    }
    else
    {
        Kokkos::parallel_for(
            "case_initialize", policy_t( cmin, cmax ),
            KOKKOS_LAMBDA( const long i, const long j ) {
                const long ij[2] = { i, j };
                Kokkos::Array<Scalar, 2> x, xi;
                for ( int d = 0; d < 2; ++d )
                {
                    const Scalar rel =
                        ( static_cast<Scalar>( ij[d] + global_offset[d] ) +
                          Scalar( 0.5 ) ) *
                        dx[d];
                    x[d] = prob_lo[d] + rel;
                    xi[d] = rel * inv_extent[d];
                }
                Scalar U[ncons];
                ic( x, xi, U, params );
                for ( int m = 0; m < ncons; ++m )
                    u_view( i, j, m ) = U[m];
            } );
    }
    Kokkos::fence();
}

} // namespace cases
} // namespace heliosk

#endif // end HELIOSK_CASE_CASE_BASE_HPP

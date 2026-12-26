//---------------------------------------------------------------------------//
/*!
  \file viscous_flux.hpp
  \brief Face-centered viscous stress and heat-conduction fluxes.

  Evaluates the compressible Navier-Stokes diffusive flux with a compact
  second-order finite-volume stencil on each locally owned face. In the face
  normal direction the velocity and temperature derivatives use the adjacent
  cell-center difference. Tangential velocity derivatives use centered
  differences at the two adjacent cell centers, averaged to the face.

  The accumulated conservative flux is the part subtracted from the inviscid
  flux in conservation form,
      F_mom,d -= tau_{d,j},
      F_E,d   -= ( tau_{d,j} u_j + kappa dT/dx_d ),
  so the unchanged divergence pass produces +div(tau) and +div(kappa grad T)
  on the right-hand side.
*/
#ifndef HELIOSK_FINITE_VOLUME_VISCOUS_FLUX_HPP
#define HELIOSK_FINITE_VOLUME_VISCOUS_FLUX_HPP

#include <cstddef>

#include <Cabana_Grid.hpp>
#include <Kokkos_Core.hpp>

#include "math/precision.hpp"
#include "mesh/field.hpp"
#include "model/conservation_laws.hpp"

namespace heliosk
{
namespace finite_volume
{
template <class ModelType, std::size_t NSD, class ViewType>
KOKKOS_INLINE_FUNCTION void
primitiveAt( const ViewType& u_view, const long b, const long idx[NSD],
             Scalar* primitive,
             const typename ModelType::Params& params ) noexcept
{
    constexpr int ncons = ModelType::ncons();
    Scalar conservative[ncons];
    for ( int m = 0; m < ncons; ++m )
    {
        if constexpr ( NSD == 3 )
            conservative[m] = u_view( b, idx[0], idx[1], idx[2], m );
        else
            conservative[m] = u_view( b, idx[0], idx[1], m );
    }
    ModelType::consToPrim( conservative, primitive, params );
}

template <class ModelType, std::size_t NSD, class ViewType>
KOKKOS_INLINE_FUNCTION Scalar velocityAt( const ViewType& u_view, const long b,
                                          const long idx[NSD],
                                          const int component ) noexcept
{
    if constexpr ( NSD == 3 )
    {
        return u_view( b, idx[0], idx[1], idx[2],
                       ModelType::ConservedIndex::rhou + component ) /
               u_view( b, idx[0], idx[1], idx[2],
                       ModelType::ConservedIndex::rho );
    }
    else
    {
        return u_view( b, idx[0], idx[1],
                       ModelType::ConservedIndex::rhou + component ) /
               u_view( b, idx[0], idx[1], ModelType::ConservedIndex::rho );
    }
}

//! Centered tangential velocity derivative averaged from the two cells
//! adjacent to a face.
template <class ModelType, std::size_t NSD, class ViewType>
KOKKOS_INLINE_FUNCTION Scalar tangentialVelocityDerivative(
    const ViewType& u_view, const long b, const long idx_left[NSD],
    const long idx_right[NSD], const int component, const int deriv_dir,
    const Scalar inv_dx ) noexcept
{
    long left_plus[NSD], left_minus[NSD], right_plus[NSD], right_minus[NSD];
    for ( std::size_t d = 0; d < NSD; ++d )
    {
        left_plus[d] = idx_left[d];
        left_minus[d] = idx_left[d];
        right_plus[d] = idx_right[d];
        right_minus[d] = idx_right[d];
    }
    ++left_plus[deriv_dir];
    --left_minus[deriv_dir];
    ++right_plus[deriv_dir];
    --right_minus[deriv_dir];

    const Scalar lp =
        velocityAt<ModelType, NSD>( u_view, b, left_plus, component );
    const Scalar lm =
        velocityAt<ModelType, NSD>( u_view, b, left_minus, component );
    const Scalar rp =
        velocityAt<ModelType, NSD>( u_view, b, right_plus, component );
    const Scalar rm =
        velocityAt<ModelType, NSD>( u_view, b, right_minus, component );
    return Scalar( 0.25 ) * ( lp - lm + rp - rm ) * inv_dx;
}

//! Subtract stress and heat conduction using the two cell-centered states
//! already available to the hyperbolic reconstruction.
template <int Dir, class ModelType, std::size_t NSD, class CellViewType,
          class InvDxViewType>
KOKKOS_INLINE_FUNCTION void computeViscousFluxAtFace(
    const CellViewType& u_view, Scalar* flux, const InvDxViewType& inv_dx,
    const long b, const long face_idx[NSD],
    const typename ModelType::Params& params, const Scalar* primitive_left,
    const Scalar* primitive_right ) noexcept
{
    static_assert( NSD == Dim, "viscous flux: inconsistent spatial dimension" );
    using PrimitiveIndex = typename ModelType::PrimitiveIndex;
    using ConservedIndex = typename ModelType::ConservedIndex;

    long idx_left[NSD];
    for ( std::size_t d = 0; d < NSD; ++d )
        idx_left[d] = face_idx[d];
    --idx_left[Dir];
    const auto* idx_right = face_idx;

    Scalar velocity_face[NSD]{};
    Scalar gradient[NSD][NSD]{};
    for ( std::size_t velocity_comp = 0; velocity_comp < NSD; ++velocity_comp )
    {
        const Scalar ul = primitive_left[PrimitiveIndex::u + velocity_comp];
        const Scalar ur = primitive_right[PrimitiveIndex::u + velocity_comp];
        velocity_face[velocity_comp] = Scalar( 0.5 ) * ( ul + ur );
        gradient[velocity_comp][Dir] = ( ur - ul ) * inv_dx( b, Dir );
    }

    for ( std::size_t deriv_dir = 0; deriv_dir < NSD; ++deriv_dir )
    {
        if ( static_cast<int>( deriv_dir ) == Dir )
            continue;
        for ( std::size_t velocity_comp = 0; velocity_comp < NSD;
              ++velocity_comp )
        {
            gradient[velocity_comp][deriv_dir] =
                tangentialVelocityDerivative<ModelType, NSD>(
                    u_view, b, idx_left, idx_right,
                    static_cast<int>( velocity_comp ),
                    static_cast<int>( deriv_dir ), inv_dx( b, deriv_dir ) );
        }
    }

    Scalar tau_dot_u = 0.0;
    for ( std::size_t velocity_comp = 0; velocity_comp < NSD; ++velocity_comp )
    {
        const Scalar stress = ModelType::viscousStress(
            gradient, Dir, static_cast<int>( velocity_comp ), params );
        tau_dot_u += stress * velocity_face[velocity_comp];
        flux[ConservedIndex::rhou + velocity_comp] -= stress;
    }

    const Scalar temperature_left =
        ModelType::temperature( primitive_left[PrimitiveIndex::rho],
                                primitive_left[PrimitiveIndex::p] );
    const Scalar temperature_right =
        ModelType::temperature( primitive_right[PrimitiveIndex::rho],
                                primitive_right[PrimitiveIndex::p] );
    const Scalar temperature_gradient =
        ( temperature_right - temperature_left ) * inv_dx( b, Dir );
    const Scalar energy_flux =
        tau_dot_u +
        ModelType::thermalConductivity( params ) * temperature_gradient;

    flux[ConservedIndex::E] -= energy_flux;
}

//---------------------------------------------------------------------------//
//! Accumulate viscous stresses and heat conduction on all owned faces with
//! normal direction Dir. The input flux field already contains the hyperbolic
//! flux; this function only adds the diffusive contribution.
template <int Dir, class ModelType, class CellFieldType, class FaceFieldType,
          class MeshType>
    requires( model::ViscousModel<ModelType> )
void computeViscousFluxDir(
    FaceFieldType& flux_field, const CellFieldType& state, const MeshType& mesh,
    const typename ModelType::Params& params,
    const typename CellFieldType::ExecutionSpace& exec = {} )
{
    if ( !params.enabled )
        return;

    constexpr std::size_t NSD = CellFieldType::num_space_dim;
    static_assert( NSD == Dim, "computeViscousFluxDir: dimension mismatch" );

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
    using FieldMemory = typename CellFieldType::FieldMemory;
    using CellRange = Kokkos::MDRangePolicy<
        ExecutionSpace, Kokkos::Rank<NSD + 1>, Kokkos::IndexType<long>,
        Kokkos::Experimental::WorkItemProperty::HintLightWeight_t>;

    const auto inv_dx = mesh.template blockInvCellSizes<FieldMemory>();
    const auto radial = mesh.radialIndices();
    auto u_view = state.view();
    auto f_view = flux_field.view();

    Kokkos::parallel_for(
        "viscous_flux_dir", CellRange( exec, fmin, fmax ),
        KOKKOS_LAMBDA( const long b, const long i, const long j,
                       const long k = 0 ) {
            const long right[3] = { i, j, k };
            const long left[3] = { i - ( Dir == 0 ), j - ( Dir == 1 ),
                                   k - ( Dir == 2 ) };
            Scalar pl[ModelType::nprim()], pr[ModelType::nprim()];
            primitiveAt<ModelType, NSD>( u_view, b, left, pl, params );
            primitiveAt<ModelType, NSD>( u_view, b, right, pr, params );
            Scalar flux[ModelType::ncons()];
            for ( int c = 0; c < ModelType::ncons(); ++c )
                flux[c] = mesh::component( f_view, b, i, j, k, c );
            computeViscousFluxAtFace<Dir, ModelType, NSD>(
                u_view, flux, inv_dx, b, right, params, pl, pr );
            if ( NSD == 2 && radial.data() )
            {
                // The third normal strain v/r also enters lambda div(u)
                // on both faces. At the axis its regular limit is dv/dr.
                constexpr int u = ModelType::PrimitiveIndex::u;
                const Scalar radius = radial( b ) + j + ( Dir == 1 ? 0 : 0.5 );
                const Scalar hoop =
                    inv_dx( b, 1 ) *
                    ( radius == 0 ? pr[u + 1] - pl[u + 1]
                                  : 0.5 * ( pr[u + 1] + pl[u + 1] ) / radius );
                const Scalar normal_stress =
                    ModelType::secondViscosity( params ) * hoop;
                flux[ModelType::ConservedIndex::rhou + Dir] -= normal_stress;
                flux[ModelType::ConservedIndex::E] -=
                    0.5 * ( pl[u + Dir] + pr[u + Dir] ) * normal_stress;
            }
            for ( int c = 0; c < ModelType::ncons(); ++c )
                mesh::component( f_view, b, i, j, k, c ) = flux[c];
        } );
}

//---------------------------------------------------------------------------//
//! Add shear, normal stress and heat conduction before limiting and refluxing.
template <class ModelType, class Faces, class CellFieldType, class MeshType>
    requires model::ViscousModel<ModelType>
void addViscousFlux( Faces& faces, const CellFieldType& state,
                     const MeshType& mesh,
                     const typename ModelType::Params& params,
                     const typename CellFieldType::ExecutionSpace& exec = {} )
{
    computeViscousFluxDir<0, ModelType>( faces.template flux<0>(), state, mesh,
                                         params, exec );
    computeViscousFluxDir<1, ModelType>( faces.template flux<1>(), state, mesh,
                                         params, exec );
    if constexpr ( CellFieldType::num_space_dim == 3 )
        computeViscousFluxDir<2, ModelType>( faces.template flux<2>(), state,
                                             mesh, params, exec );
}

} // namespace finite_volume
} // namespace heliosk

#endif // end HELIOSK_FINITE_VOLUME_VISCOUS_FLUX_HPP

//---------------------------------------------------------------------------//
/*!
  \file cfl.hpp
  \brief Unsplit hyperbolic CFL time-step evaluation across multi-level blocks.

  Point-wise signal rate:
      sigma_i = sum_d ( |u_d| + c ) / dx_{b,d}
  Global stable step:
      dt = cfl / max_{b,i} sigma   (reduced across Kokkos threads and MPI
  ranks).
  Two-phase rates also include conservative interface regularization and,
  when enabled, an independent capillary_cfl*sqrt(rho*h^3/(8*pi*sigma)) bound.
*/
#ifndef HELIOSK_TIME_INTEGRATOR_CFL_HPP
#define HELIOSK_TIME_INTEGRATOR_CFL_HPP

#include <algorithm>
#include <cmath>
#include <concepts>
#include <limits>
#include <stdexcept>
#include <type_traits>

#include <Cabana_Grid.hpp>
#include <Kokkos_Core.hpp>
#include <mpi.h>

#include "ibm/conservative_mixing.hpp"
#include "ibm/cut_cell_mesh.hpp"
#include "ibm/wall_riemann.hpp"
#include "math/precision.hpp"
#include "mesh/field.hpp"
#include "model/conservation_laws.hpp"
#include "physics/physical_constants.hpp"

namespace heliosk
{
namespace time_integrator
{
template <model::PhysicalModel M, class S>
struct HyperbolicCFL
{
    using ModelType = M;
    using SoundSpeedType = S;
    using Params = typename M::Params;

    template <std::size_t NSD>
    KOKKOS_INLINE_FUNCTION static Scalar
    inverseDt( const Scalar* P, const Kokkos::Array<Scalar, NSD>& inv_dx,
               const Params& params, Scalar cfl = 1.0 ) noexcept
    {
        Scalar c = S::evaluate( P, params );
        if constexpr ( requires { M::frozenSoundSpeedSquared( P, params ); } )
            c = Kokkos::fmax(
                c, Kokkos::sqrt( M::frozenSoundSpeedSquared( P, params ) ) );
        Scalar rate = 0.0;
        for ( std::size_t d = 0; d < NSD; ++d )
        {
            rate +=
                ( Kokkos::fabs( P[M::PrimitiveIndex::u + d] ) + c ) * inv_dx[d];
            if constexpr ( model::ConservativeLevelSet<M> )
                rate += params.compression_speed *
                        ( 2.0 * inv_dx[d] + 2.0 * params.interface_width *
                                                inv_dx[d] * inv_dx[d] );
        }
        if constexpr ( model::ConservativeLevelSet<M> ||
                       model::SharpInterface<M> )
        {
            if ( params.surface_tension > 0.0 )
            {
                Scalar max_inv_dx = inv_dx[0];
                for ( std::size_t d = 1; d < NSD; ++d )
                    max_inv_dx = Kokkos::fmax( max_inv_dx, inv_dx[d] );
                const Scalar h = 1.0 / max_inv_dx;
                // ALPACA's explicit capillary scaling uses 8*pi*sigma/rho.
                // Reducing over all mixture cells includes the light phase.
                const Scalar dt_capillary =
                    params.capillary_cfl *
                    Kokkos::sqrt(
                        M::getDensity( P ) * h * h * h /
                        ( 8.0 * physics::pi * params.surface_tension ) );
                rate = Kokkos::fmax( rate, cfl / dt_capillary );
            }
        }
        return rate;
    }

    template <class FieldType, class MeshType>
    static Scalar computeDt(
        const FieldType& state, const MeshType& mesh, const Params& params,
        const Scalar cfl,
        const ibm::CutCellMesh<Scalar, FieldType::num_space_dim,
                               typename FieldType::FieldMemory>* cut_mesh =
            nullptr )
    {
        constexpr std::size_t NSD = FieldType::num_space_dim;
        constexpr int ncons = M::ncons();
        constexpr int nprim = M::nprim();
        using ExecutionSpace = typename FieldType::ExecutionSpace;
        using FieldMemory = typename FieldType::FieldMemory;

        const auto inv_dx = mesh.template blockInvCellSizes<FieldMemory>();
        auto owned = mesh.localGrid()->indexSpace(
            Cabana::Grid::Own(), Cabana::Grid::Cell(), Cabana::Grid::Local() );
        auto u_view = state.view();

        const bool has_cut = ( cut_mesh != nullptr && cut_mesh->isActive() );
        Kokkos::View<int*, FieldMemory> blk_class;
        Kokkos::View<int*, FieldMemory> to_cut;
        typename ibm::CutCellMesh<Scalar, NSD, FieldMemory>::CellScalars
            alpha_v;
        if ( has_cut )
        {
            blk_class = cut_mesh->blockClasses();
            to_cut = cut_mesh->blockToCutIndex();
            alpha_v = cut_mesh->volumeFraction();
        }
        constexpr int pure_solid_val =
            static_cast<int>( ibm::BlockClass::PureSolid );

        Scalar local_max_rate = 0.0;
        if ( owned.size() > 0 )
        {
            Kokkos::Array<long, NSD + 1> cmin, cmax;
            for ( std::size_t d = 0; d < NSD + 1; ++d )
            {
                cmin[d] = owned.min( d );
                cmax[d] = owned.max( d );
            }
            using CellRange =
                Kokkos::MDRangePolicy<ExecutionSpace, Kokkos::Rank<NSD + 1>,
                                      Kokkos::IndexType<long>>;

            if constexpr ( NSD == 3 )
            {
                Kokkos::parallel_reduce(
                    "hyperbolic_cfl", CellRange( cmin, cmax ),
                    KOKKOS_LAMBDA( const long b, const long i, const long j,
                                   const long k, Scalar& max_rate ) {
                        if ( has_cut )
                        {
                            if ( blk_class( b ) == pure_solid_val )
                                return;
                            const int cb = to_cut( b );
                            if ( cb >= 0 &&
                                 alpha_v( cb, i, j, k ) <= Scalar( 0.0 ) )
                                return;
                        }
                        Scalar C[ncons], P[nprim];
                        for ( int m = 0; m < ncons; ++m )
                            C[m] = u_view( b, i, j, k, m );
                        M::consToPrim( C, P, params );
                        Kokkos::Array<Scalar, 3> block_inv_dx = {
                            inv_dx( b, 0 ), inv_dx( b, 1 ), inv_dx( b, 2 ) };
                        const Scalar r =
                            inverseDt<3>( P, block_inv_dx, params, cfl );
                        if ( !Kokkos::isfinite( r ) )
                            max_rate = std::numeric_limits<Scalar>::infinity();
                        else if ( r > max_rate )
                            max_rate = r;
                    },
                    Kokkos::Max<Scalar>( local_max_rate ) );
            }
            else
            {
                Kokkos::parallel_reduce(
                    "hyperbolic_cfl", CellRange( cmin, cmax ),
                    KOKKOS_LAMBDA( const long b, const long i, const long j,
                                   Scalar& max_rate ) {
                        if ( has_cut )
                        {
                            if ( blk_class( b ) == pure_solid_val )
                                return;
                            const int cb = to_cut( b );
                            if ( cb >= 0 &&
                                 alpha_v( cb, i, j ) <= Scalar( 0.0 ) )
                                return;
                        }
                        Scalar C[ncons], P[nprim];
                        for ( int m = 0; m < ncons; ++m )
                            C[m] = u_view( b, i, j, m );
                        M::consToPrim( C, P, params );
                        Kokkos::Array<Scalar, 2> block_inv_dx = {
                            inv_dx( b, 0 ), inv_dx( b, 1 ) };
                        const Scalar r =
                            inverseDt<2>( P, block_inv_dx, params, cfl );
                        if ( !Kokkos::isfinite( r ) )
                            max_rate = std::numeric_limits<Scalar>::infinity();
                        else if ( r > max_rate )
                            max_rate = r;
                    },
                    Kokkos::Max<Scalar>( local_max_rate ) );
            }
        }

        Scalar global_max_rate = local_max_rate;
        const MPI_Datatype mpi_scalar =
            std::is_same_v<Scalar, double> ? MPI_DOUBLE : MPI_FLOAT;
        MPI_Allreduce( &local_max_rate, &global_max_rate, 1, mpi_scalar,
                       MPI_MAX, mesh.globalGrid()->comm() );

        if ( !std::isfinite( global_max_rate ) )
            throw std::runtime_error( "Nonfinite CFL rate" );
        if ( global_max_rate <= Scalar( 0.0 ) )
        {
            throw std::runtime_error(
                "HyperbolicCFL::computeDt: zero active fluid signal speed" );
        }

        return cfl / global_max_rate;
    }
};

//---------------------------------------------------------------------------//
/*!
  \brief Unsplit parabolic diffusion time-step evaluation for viscous models.

  The point-wise inverse stable step is estimated from the larger of the
  momentum and thermal diffusivities,
      rate = 2 max( mu_eff/rho, kappa/(rho cv) ) sum_d 1/dx_d^2,
  where mu_eff = max( mu, 2 mu + lambda ) covers both transverse shear waves
  and longitudinal viscous diffusion. The explicit-factor two follows the
  second-order centered diffusion stencil in one spatial direction.
*/
template <model::PhysicalModel M>
    requires model::ViscousModel<M>
struct ParabolicCFL
{
    using ModelType = M;
    using Params = typename M::Params;

    template <std::size_t NSD>
    KOKKOS_INLINE_FUNCTION static Scalar
    inverseDt( const Scalar* P, const Kokkos::Array<Scalar, NSD>& inv_dx,
               const Params& params, Scalar wall_metric = 0,
               Scalar volume_fraction = 1 ) noexcept
    {
        const Scalar rho = P[M::PrimitiveIndex::rho];
        const Scalar mu = M::shearViscosity( params );
        const Scalar lambda = M::secondViscosity( params );
        const Scalar longitudinal_mu = Scalar( 2.0 ) * mu + lambda;
        const Scalar momentum_diffusivity =
            Kokkos::max( mu, longitudinal_mu ) / rho;
        const Scalar thermal_diffusivity =
            M::thermalConductivity( params ) /
            ( rho * M::isochoricHeatCapacity( params ) );
        const Scalar diffusivity =
            Kokkos::max( momentum_diffusivity, thermal_diffusivity );

        Scalar metric = 0.0;
        for ( std::size_t d = 0; d < NSD; ++d )
            metric += inv_dx[d] * inv_dx[d];
        return ( 2 * diffusivity * metric +
                 momentum_diffusivity * wall_metric ) /
               volume_fraction;
    }

    template <class FieldType, class MeshType>
    static Scalar computeDt(
        const FieldType& state, const MeshType& mesh, const Params& params,
        const Scalar cfl,
        const ibm::CutCellMesh<Scalar, FieldType::num_space_dim,
                               typename FieldType::FieldMemory>* cut_mesh =
            nullptr,
        Scalar mix_threshold = 0.5 )
    {
        if ( !params.enabled )
            return std::numeric_limits<Scalar>::max();

        constexpr std::size_t NSD = FieldType::num_space_dim;
        constexpr int ncons = M::ncons();
        constexpr int nprim = M::nprim();
        using ExecutionSpace = typename FieldType::ExecutionSpace;
        using FieldMemory = typename FieldType::FieldMemory;

        const auto inv_dx = mesh.template blockInvCellSizes<FieldMemory>();
        auto owned = mesh.localGrid()->indexSpace(
            Cabana::Grid::Own(), Cabana::Grid::Cell(), Cabana::Grid::Local() );
        auto u_view = state.view();

        const bool has_cut = ( cut_mesh != nullptr && cut_mesh->isActive() );
        Kokkos::View<int*, FieldMemory> blk_class;
        Kokkos::View<int*, FieldMemory> to_cut;
        ibm::MixingStencil<NSD, FieldMemory> stencil;
        typename ibm::CutCellMesh<Scalar, NSD, FieldMemory>::CellScalars
            wall_area;
        if ( has_cut )
        {
            blk_class = cut_mesh->blockClasses();
            to_cut = cut_mesh->blockToCutIndex();
            stencil = { mesh, *cut_mesh, mix_threshold };
            wall_area = cut_mesh->wallArea();
        }
        constexpr int pure_solid_val =
            static_cast<int>( ibm::BlockClass::PureSolid );

        Scalar local_max_rate = 0.0;
        if ( owned.size() > 0 )
        {
            Kokkos::Array<long, NSD + 1> cmin, cmax;
            for ( std::size_t d = 0; d < NSD + 1; ++d )
            {
                cmin[d] = owned.min( d );
                cmax[d] = owned.max( d );
            }
            using CellRange =
                Kokkos::MDRangePolicy<ExecutionSpace, Kokkos::Rank<NSD + 1>,
                                      Kokkos::IndexType<long>>;

            // Evaluate the same wall length as the momentum flux. For
            // mixed donors use the minimum recipient volume in the rate
            // estimate, so a vanishing sliver does not collapse the step.
            const auto rate = KOKKOS_LAMBDA( long b, long i, long j, long k )
            {
                if ( has_cut && blk_class( b ) == pure_solid_val )
                    return Scalar( 0 );
                const int cb = has_cut ? to_cut( b ) : -1;
                Scalar alpha = 1, area = 0;
                if ( cb >= 0 )
                {
                    alpha = ibm::fluidVolume( stencil.alpha, cb, i, j, k );
                    area = ibm::fluidVolume( wall_area, cb, i, j, k );
                    if ( alpha <= 0 )
                        return Scalar( 0 );
                }
                Scalar C[ncons], P[nprim];
                for ( int m = 0; m < ncons; ++m )
                    C[m] = mesh::component( u_view, b, i, j, k, m );
                M::consToPrim( C, P, params );
                Kokkos::Array<Scalar, NSD> metric;
                for ( std::size_t d = 0; d < NSD; ++d )
                    metric[d] = inv_dx( b, d );
                const bool mixed =
                    cb >= 0 && stencil.isDonor( b, cb, i, j, k, alpha );
                Scalar wall_metric = 0;
                if ( area > 0 )
                {
                    Scalar normal[NSD];
                    Scalar area_per_volume = area;
                    for ( std::size_t d = 0; d < NSD; ++d )
                    {
                        normal[d] =
                            mesh::component( stencil.normals, cb, i, j, k, d );
                        area_per_volume *= metric[d];
                    }
                    wall_metric = area_per_volume *
                                  ibm::inverseWallDistance( normal, metric,
                                                            alpha, mixed );
                }
                return inverseDt( P, metric, params, wall_metric,
                                  mixed ? mix_threshold : alpha );
            };
            if constexpr ( NSD == 3 )
                Kokkos::parallel_reduce(
                    "parabolic_cfl", CellRange( cmin, cmax ),
                    KOKKOS_LAMBDA( long b, long i, long j, long k,
                                   Scalar& maximum ) {
                        const Scalar r = rate( b, i, j, k );
                        maximum = Kokkos::isfinite( r )
                                      ? Kokkos::max( maximum, r )
                                      : Kokkos::infinity_v<Scalar>;
                    },
                    Kokkos::Max<Scalar>( local_max_rate ) );
            else
                Kokkos::parallel_reduce(
                    "parabolic_cfl", CellRange( cmin, cmax ),
                    KOKKOS_LAMBDA( long b, long i, long j, Scalar& maximum ) {
                        const Scalar r = rate( b, i, j, 0 );
                        maximum = Kokkos::isfinite( r )
                                      ? Kokkos::max( maximum, r )
                                      : Kokkos::infinity_v<Scalar>;
                    },
                    Kokkos::Max<Scalar>( local_max_rate ) );
        }

        Scalar global_max_rate = local_max_rate;
        const MPI_Datatype mpi_scalar =
            std::is_same_v<Scalar, double> ? MPI_DOUBLE : MPI_FLOAT;
        MPI_Allreduce( &local_max_rate, &global_max_rate, 1, mpi_scalar,
                       MPI_MAX, mesh.globalGrid()->comm() );

        if ( !std::isfinite( global_max_rate ) )
            throw std::runtime_error( "Nonfinite CFL rate" );
        if ( global_max_rate <= Scalar( 0.0 ) )
            return std::numeric_limits<Scalar>::max();

        return cfl / global_max_rate;
    }
};

} // namespace time_integrator
} // namespace heliosk

#endif // end HELIOSK_TIME_INTEGRATOR_CFL_HPP

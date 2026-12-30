//---------------------------------------------------------------------------//
/*!
  \file cfl.hpp
  \brief Acoustic and viscous CFL time-step evaluation across multi-level
  blocks.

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
        if constexpr ( model::MaterialCutCell<M> )
        {
            // Each physical fluid can have its own acoustic time scale.
            // A tiny volume is stabilized by redistribution, never by a
            // proportionally tiny time step.
            Scalar peak = 0;
            for ( int phase = 0; phase < 2; ++phase )
            {
                if ( M::fraction( P[M::PrimitiveIndex::alpha], phase ) <= 0 )
                    continue;
                const Scalar* w =
                    P + M::PrimitiveIndex::liquid + phase * M::phase_components;
                const Scalar sound = Kokkos::sqrt(
                    params.phase( phase ).soundSpeedSquared( w ) );
                Scalar rate = 0;
                for ( std::size_t d = 0; d < NSD; ++d )
                    rate += ( Kokkos::abs( w[1 + d] ) + sound ) * inv_dx[d];
                if ( !Kokkos::isfinite( rate ) )
                    return Kokkos::infinity_v<Scalar>;
                peak = Kokkos::max( peak, rate );
            }
            return peak;
        }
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
                       (model::SharpInterface<M> && !model::MaterialCutCell<M>))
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
};

//---------------------------------------------------------------------------//
//! Share primitive conversion and cut-cell geometry between wave propagation
//! and diffusion. A device reducer keeps the maximum on the solver stream.
template <model::PhysicalModel M, class SoundSpeed>
struct StabilityLimit
{
    using Params = typename M::Params;
    template <class Field>
    using CutCells = ibm::CutCellMesh<Scalar, Field::num_space_dim,
                                      typename Field::FieldMemory>;

    template <class Field, class Mesh, class Maximum>
    static void
    maxRate( const Field& state, const Mesh& mesh, const Params& params,
             Scalar cfl, const CutCells<Field>* cut_mesh, Scalar mix_threshold,
             const typename Field::ExecutionSpace& exec, const Maximum& maximum,
             const Scalar* device_cfl = nullptr )
    {
        constexpr std::size_t NSD = Field::num_space_dim;
        using Space = typename Field::FieldMemory;
        const auto inv_dx = mesh.template blockInvCellSizes<Space>();
        const auto radial = mesh.radialIndices();
        const auto u = state.view();
        const bool cut = cut_mesh && cut_mesh->isActive();
        Kokkos::View<int*, Space> classes, to_cut;
        ibm::MixingStencil<NSD, Space> stencil;
        typename CutCells<Field>::CellScalars wall_area;
        if ( cut )
        {
            classes = cut_mesh->blockClasses();
            to_cut = cut_mesh->blockToCutIndex();
            stencil = { mesh, *cut_mesh, mix_threshold };
            wall_area = cut_mesh->wallArea();
        }

        const auto rate =
            KOKKOS_LAMBDA( int b, int i, int j, int k, Scalar& peak )
        {
            if ( cut && classes( b ) ==
                            static_cast<int>( ibm::BlockClass::PureSolid ) )
                return;
            const int cb = cut ? to_cut( b ) : -1;
            const Scalar alpha =
                cb >= 0 ? ibm::fluidVolume( stencil.alpha, cb, i, j, k ) : 1;
            if ( alpha <= 0 )
                return;
            Scalar q[M::ncons()], p[M::nprim()];
            for ( int m = 0; m < M::ncons(); ++m )
                q[m] = mesh::component( u, b, i, j, k, m );
            M::consToPrim( q, p, params );
            Kokkos::Array<Scalar, NSD> metric;
            for ( std::size_t d = 0; d < NSD; ++d )
                metric[d] = inv_dx( b, d );
            // Bound the larger, outer radial face area per unit volume.
            if ( NSD == 2 && radial.data() )
                metric[1] *= 1 + 0.5 / ( radial( b ) + j + 0.5 );
            const Scalar wave = HyperbolicCFL<M, SoundSpeed>::inverseDt(
                p, metric, params, device_cfl ? *device_cfl : cfl );
            peak = Kokkos::isfinite( wave ) ? Kokkos::max( peak, wave )
                                            : Kokkos::infinity_v<Scalar>;
            const Scalar area =
                cb >= 0 ? ibm::fluidVolume( wall_area, cb, i, j, k ) : 0;
            if constexpr ( model::ViscousModel<M> )
            {
                if ( !params.enabled )
                    return;
                // Use the same wall distance and minimum recipient volume
                // as the momentum flux and conservative redistribution.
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
                const Scalar diffusion = ParabolicCFL<M>::inverseDt(
                    p, metric, params, wall_metric,
                    mixed ? stencil.threshold : alpha );
                peak = Kokkos::isfinite( diffusion )
                           ? Kokkos::max( peak, diffusion )
                           : Kokkos::infinity_v<Scalar>;
            }
        };
        const auto owned = mesh.localGrid()->indexSpace(
            Cabana::Grid::Own(), Cabana::Grid::Cell(), Cabana::Grid::Local() );
        Kokkos::Array<int, NSD + 1> lower, upper;
        for ( std::size_t d = 0; d <= NSD; ++d )
        {
            lower[d] = owned.min( d );
            upper[d] = owned.max( d );
        }
        using Cells = Kokkos::MDRangePolicy<
            typename Field::ExecutionSpace, Kokkos::Rank<NSD + 1>,
            Kokkos::IndexType<int>,
            Kokkos::Experimental::WorkItemProperty::HintLightWeight_t>;
        const Cells cells( exec, lower, upper );
        if constexpr ( NSD == 3 )
            Kokkos::parallel_reduce( "max_signal_rate", cells, rate, maximum );
        else
            Kokkos::parallel_reduce(
                "max_signal_rate", cells,
                KOKKOS_LAMBDA( int b, int i, int j, Scalar& peak ) {
                    rate( b, i, j, 0, peak );
                },
                maximum );
    }

    template <class Field, class Mesh>
    static Scalar computeDt( const Field& state, const Mesh& mesh,
                             const Params& params, Scalar cfl,
                             const CutCells<Field>* cut_mesh = nullptr,
                             Scalar mix_threshold = 0.5 )
    {
        Scalar local = 0;
        if ( mesh.numLocalBlocks() > 0 )
            maxRate( state, mesh, params, cfl, cut_mesh, mix_threshold, {},
                     Kokkos::Max<Scalar>( local ) );

        Scalar global = local;
        const MPI_Datatype mpi_scalar =
            std::is_same_v<Scalar, double> ? MPI_DOUBLE : MPI_FLOAT;
        MPI_Allreduce( &local, &global, 1, mpi_scalar, MPI_MAX,
                       mesh.globalGrid()->comm() );
        if ( !std::isfinite( global ) )
            throw std::runtime_error( "Nonfinite CFL rate" );
        if ( global <= 0 )
            throw std::runtime_error( "zero active fluid signal speed" );
        return cfl / global;
    }
};

} // namespace time_integrator
} // namespace heliosk

#endif // end HELIOSK_TIME_INTEGRATOR_CFL_HPP

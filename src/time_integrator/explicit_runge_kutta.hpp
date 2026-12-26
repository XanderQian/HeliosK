//---------------------------------------------------------------------------//
/*!
  \file explicit_runge_kutta.hpp
  \brief Forward Euler and third-order SSP Runge-Kutta for finite-volume fields.

  The spatial operator prepares the stage ghosts before evaluating the rate.
  It is collective even when the calling rank owns no cells.
*/
#ifndef HELIOSK_TIME_INTEGRATOR_EXPLICIT_RUNGE_KUTTA_HPP
#define HELIOSK_TIME_INTEGRATOR_EXPLICIT_RUNGE_KUTTA_HPP

#include <concepts>

#include <Cabana_Grid.hpp>
#include <Kokkos_Core.hpp>

#include "math/precision.hpp"

namespace heliosk
{
namespace time_integrator
{

//---------------------------------------------------------------------------//
//! One Shu-Osher convex combination. Stage 1 is also forward Euler.
//! The index pack spans the block, spatial coordinates and component.
template <int Stage, class View>
    requires( Stage >= 1 && Stage <= 3 )
struct ShuOsherStage
{
    View initial, stage, rate;
    Scalar dt;

    KOKKOS_INLINE_FUNCTION static Scalar combine( Scalar base, Scalar trial )
    {
        if constexpr ( Stage == 1 )
            return trial;
        else
        {
            constexpr Scalar weight = Stage == 2 ? 0.25 : 2.0 / 3.0;
            constexpr Scalar original = Stage == 2 ? 0.75 : 1.0 / 3.0;
            // Fix which product rounds first in both CUDA update kernels.
            KOKKOS_IF_ON_DEVICE(
                ( return Kokkos::fma( trial, weight, original * base ); ) )
            KOKKOS_IF_ON_HOST( ( return original * base + weight * trial; ) )
        }
    }

    template <class... Indices>
    KOKKOS_INLINE_FUNCTION void operator()( Indices... cell ) const
    {
        const auto& current = Stage == 1 ? initial : stage;
        const auto& next = Stage == 3 ? initial : stage;
        const Scalar trial = current( cell... ) + dt * rate( cell... );
        next( cell... ) = combine( initial( cell... ), trial );
    }
};

//---------------------------------------------------------------------------//
struct ExplicitEuler
{
    template <class Field, std::invocable<Field&, Field&, Scalar> SpatialRate>
    static void advance( SpatialRate&& spatial_rate, Field& state, Field&,
                         Field& rhs, Scalar time, Scalar dt )
    {
        spatial_rate( state, rhs, time );
        const auto owned =
            state.indexSpace( Cabana::Grid::Own(), Cabana::Grid::Local() );
        if ( owned.size() == 0 )
            return;
        Kokkos::parallel_for(
            "explicit_euler_update",
            Cabana::Grid::createExecutionPolicy(
                owned, typename Field::ExecutionSpace{} ),
            ShuOsherStage<1, typename Field::FieldValues>{
                state.view(), state.view(), rhs.view(), dt } );
    }
};

//---------------------------------------------------------------------------//
//! SSPRK(3,3) in Shu-Osher form with a single intermediate state.
struct SSPRK3
{
    template <class Field, std::invocable<Field&, Field&, Scalar> SpatialRate>
    static void advance( SpatialRate&& spatial_rate, Field& state, Field& stage,
                         Field& rhs, Scalar time, Scalar dt )
    {
        using View = typename Field::FieldValues;
        const auto owned =
            state.indexSpace( Cabana::Grid::Own(), Cabana::Grid::Local() );
        const auto initial = state.view();
        const auto intermediate = stage.view();
        const auto rate = rhs.view();

        spatial_rate( state, rhs, time );
        if ( owned.size() > 0 )
            Kokkos::parallel_for(
                "ssprk3_stage1",
                Cabana::Grid::createExecutionPolicy(
                    owned, typename Field::ExecutionSpace{} ),
                ShuOsherStage<1, View>{ initial, intermediate, rate, dt } );

        spatial_rate( stage, rhs, time + dt );
        if ( owned.size() > 0 )
            Kokkos::parallel_for(
                "ssprk3_stage2",
                Cabana::Grid::createExecutionPolicy(
                    owned, typename Field::ExecutionSpace{} ),
                ShuOsherStage<2, View>{ initial, intermediate, rate, dt } );

        spatial_rate( stage, rhs, time + 0.5 * dt );
        if ( owned.size() > 0 )
            Kokkos::parallel_for(
                "ssprk3_stage3",
                Cabana::Grid::createExecutionPolicy(
                    owned, typename Field::ExecutionSpace{} ),
                ShuOsherStage<3, View>{ initial, intermediate, rate, dt } );
    }
};

} // namespace time_integrator
} // namespace heliosk

#endif // end HELIOSK_TIME_INTEGRATOR_EXPLICIT_RUNGE_KUTTA_HPP

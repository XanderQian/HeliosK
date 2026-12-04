#ifndef HELIOSK_TIME_INTEGRATOR_SSPRK3_HPP
#define HELIOSK_TIME_INTEGRATOR_SSPRK3_HPP

#include <functional>
#include <type_traits>

#include <Cabana_Grid.hpp>
#include <Kokkos_Core.hpp>

#include "types.hpp"

namespace heliosk
{
namespace time_integrator
{

//---------------------------------------------------------------------------//
/*!
  \file ssprk3.hpp
  \brief Third-order strong-stability-preserving Runge-Kutta (Shu-Osher).

  Convex combination of forward Euler steps using a single stage buffer U1:

      U^{(1)} = U^n + dt L( U^n, t^n )
      U^{(2)} = (3/4) U^n + (1/4) ( U^{(1)} + dt L( U^{(1)}, t^n + dt ) )
      U^{n+1} = (1/3) U^n + (2/3) ( U^{(2)} + dt L( U^{(2)}, t^n + dt/2 ) )

  The RHS callback is responsible for preparing ghosts and physical
  boundaries on the stage state passed to it before evaluating L.
*/
struct SSPRK3
{
    template <class FieldType>
    // std::function erases the functor type: nvcc rejects function-local
    // closure types as template arguments of functions containing
    // device lambdas. type_identity keeps FieldType deduction on the
    // field arguments so lambdas convert implicitly at call sites.
    static void
    advance( const std::function<void( std::type_identity_t<FieldType>&,
                                       std::type_identity_t<FieldType>&,
                                       Scalar )>& compute_rhs,
             FieldType& state, FieldType& stage, FieldType& rhs,
             const Scalar time, const Scalar dt )
    {
        constexpr std::size_t NSD = FieldType::num_space_dim;
        using exec_space = typename FieldType::execution_space;
        auto owned =
            state.indexSpace( Cabana::Grid::Own(), Cabana::Grid::Local() );
        auto u0 = state.view();
        auto u1 = stage.view();
        auto r = rhs.view();
        static_assert( decltype( u0 )::rank == NSD + 2,
                       "SSPRK3: expected block-packed field view" );

        // Stage 1: u1 = u0 + dt * L( u0, t ).
        compute_rhs( state, rhs, time );
        if ( owned.size() > 0 )
        {
            if constexpr ( NSD == 3 )
            {
                Kokkos::parallel_for(
                    "ssprk3_stage1",
                    Cabana::Grid::createExecutionPolicy( owned, exec_space() ),
                    KOKKOS_LAMBDA( const int b, const int i, const int j,
                                   const int k, const int c ) {
                        u1( b, i, j, k, c ) =
                            u0( b, i, j, k, c ) + dt * r( b, i, j, k, c );
                    } );
            }
            else
            {
                Kokkos::parallel_for(
                    "ssprk3_stage1",
                    Cabana::Grid::createExecutionPolicy( owned, exec_space() ),
                    KOKKOS_LAMBDA( const int b, const int i, const int j,
                                   const int c ) {
                        u1( b, i, j, c ) =
                            u0( b, i, j, c ) + dt * r( b, i, j, c );
                    } );
            }
        }

        // Stage 2: u1 = (3/4) u0 + (1/4) u1 + (1/4) dt * L( u1, t + dt ).
        compute_rhs( stage, rhs, time + dt );
        if ( owned.size() > 0 )
        {
            if constexpr ( NSD == 3 )
            {
                Kokkos::parallel_for(
                    "ssprk3_stage2",
                    Cabana::Grid::createExecutionPolicy( owned, exec_space() ),
                    KOKKOS_LAMBDA( const int b, const int i, const int j,
                                   const int k, const int c ) {
                        u1( b, i, j, k, c ) =
                            Scalar( 0.75 ) * u0( b, i, j, k, c ) +
                            Scalar( 0.25 ) * ( u1( b, i, j, k, c ) +
                                               dt * r( b, i, j, k, c ) );
                    } );
            }
            else
            {
                Kokkos::parallel_for(
                    "ssprk3_stage2",
                    Cabana::Grid::createExecutionPolicy( owned, exec_space() ),
                    KOKKOS_LAMBDA( const int b, const int i, const int j,
                                   const int c ) {
                        u1( b, i, j, c ) =
                            Scalar( 0.75 ) * u0( b, i, j, c ) +
                            Scalar( 0.25 ) *
                                ( u1( b, i, j, c ) + dt * r( b, i, j, c ) );
                    } );
            }
        }

        // Stage 3: u0 = (1/3) u0 + (2/3) u1 + (2/3) dt * L( u1, t + dt/2 ).
        compute_rhs( stage, rhs, time + Scalar( 0.5 ) * dt );
        if ( owned.size() > 0 )
        {
            if constexpr ( NSD == 3 )
            {
                Kokkos::parallel_for(
                    "ssprk3_stage3",
                    Cabana::Grid::createExecutionPolicy( owned, exec_space() ),
                    KOKKOS_LAMBDA( const int b, const int i, const int j,
                                   const int k, const int c ) {
                        u0( b, i, j, k, c ) =
                            ( Scalar( 1.0 ) / Scalar( 3.0 ) ) *
                                u0( b, i, j, k, c ) +
                            ( Scalar( 2.0 ) / Scalar( 3.0 ) ) *
                                ( u1( b, i, j, k, c ) +
                                  dt * r( b, i, j, k, c ) );
                    } );
            }
            else
            {
                Kokkos::parallel_for(
                    "ssprk3_stage3",
                    Cabana::Grid::createExecutionPolicy( owned, exec_space() ),
                    KOKKOS_LAMBDA( const int b, const int i, const int j,
                                   const int c ) {
                        u0( b, i, j, c ) =
                            ( Scalar( 1.0 ) / Scalar( 3.0 ) ) *
                                u0( b, i, j, c ) +
                            ( Scalar( 2.0 ) / Scalar( 3.0 ) ) *
                                ( u1( b, i, j, c ) + dt * r( b, i, j, c ) );
                    } );
            }
        }
    }
};

} // namespace time_integrator
} // namespace heliosk

#endif // end HELIOSK_TIME_INTEGRATOR_SSPRK3_HPP

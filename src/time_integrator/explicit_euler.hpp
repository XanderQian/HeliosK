#ifndef HELIOSK_TIME_INTEGRATOR_EXPLICIT_EULER_HPP
#define HELIOSK_TIME_INTEGRATOR_EXPLICIT_EULER_HPP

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
  \file explicit_euler.hpp
  \brief First-order forward Euler time integrator.

  Advances U^{n+1} = U^n + dt * L( U^n, t^n ) on owned cells. Accepts the
  same stage scratch argument as high-order Runge-Kutta integrators (unused
  here) so integrators are drop-in template parameters of the solver.
*/
struct ExplicitEuler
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
             FieldType& state, FieldType& /*stage_scratch*/, FieldType& rhs,
             const Scalar time, const Scalar dt )
    {
        compute_rhs( state, rhs, time );

        constexpr std::size_t NSD = FieldType::num_space_dim;
        using exec_space = typename FieldType::execution_space;
        auto owned =
            state.indexSpace( Cabana::Grid::Own(), Cabana::Grid::Local() );
        if ( owned.size() == 0 )
            return;
        auto u = state.view();
        auto r = rhs.view();
        static_assert( decltype( u )::rank == NSD + 2,
                       "ExplicitEuler: expected block-packed field view" );

        if constexpr ( NSD == 3 )
        {
            Kokkos::parallel_for(
                "explicit_euler_update",
                Cabana::Grid::createExecutionPolicy( owned, exec_space() ),
                KOKKOS_LAMBDA( const int b, const int i, const int j,
                               const int k, const int c ) {
                    u( b, i, j, k, c ) += dt * r( b, i, j, k, c );
                } );
        }
        else
        {
            Kokkos::parallel_for(
                "explicit_euler_update",
                Cabana::Grid::createExecutionPolicy( owned, exec_space() ),
                KOKKOS_LAMBDA( const int b, const int i, const int j,
                               const int c ) {
                    u( b, i, j, c ) += dt * r( b, i, j, c );
                } );
        }
    }
};

} // namespace time_integrator
} // namespace heliosk

#endif // end HELIOSK_TIME_INTEGRATOR_EXPLICIT_EULER_HPP

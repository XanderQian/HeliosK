//---------------------------------------------------------------------------//
/*!
  \file mach3_flow.hpp
  \brief Uniform Mach 3.0 supersonic freestream along the +x direction.

  Default primitive state (for gamma = 1.4, sound speed c_inf = 1.0):
      (rho, u, v[, w], p) = (1.4, 3.0, 0.0[, 0.0], 1.0)
*/
#ifndef HELIOSK_INITIAL_CONDITIONS_MACH3_FLOW_HPP
#define HELIOSK_INITIAL_CONDITIONS_MACH3_FLOW_HPP

#include <Kokkos_Core.hpp>

#include "initial_conditions/cell_state.hpp"
#include "model/euler_model.hpp"

namespace heliosk
{
namespace initial_conditions
{
template <class M>
    requires model::EulerFluxModel<M>
struct Mach3Flow
{
    using ModelType = M;
    using Params = typename M::Params;

    Scalar rho_inf = Scalar( 1.4 );
    Scalar p_inf = Scalar( 1.0 );
    Scalar mach_inf = Scalar( 3.0 );

    KOKKOS_INLINE_FUNCTION void
    operator()( const Kokkos::Array<Scalar, Dim>& /*x*/,
                const Kokkos::Array<Scalar, Dim>& /*xi*/, Scalar* U,
                const Params& params ) const noexcept
    {
        using PrimitiveIndex = typename M::PrimitiveIndex;
        Scalar P[M::nprim()]{};
        const Scalar c_inf = Kokkos::sqrt( params.gamma * p_inf / rho_inf );
        P[PrimitiveIndex::rho] = rho_inf;
        P[PrimitiveIndex::u] = mach_inf * c_inf;
        P[PrimitiveIndex::p] = p_inf;
        M::primToCons( P, U, params );
    }
};

} // namespace initial_conditions
} // namespace heliosk

#endif // end HELIOSK_INITIAL_CONDITIONS_MACH3_FLOW_HPP

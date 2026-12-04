#ifndef HELIOSK_CASE_MACH3_FLOW_HPP
#define HELIOSK_CASE_MACH3_FLOW_HPP

#include <Kokkos_Core.hpp>

#include "case/case_base.hpp"
#include "model/euler_model.hpp"

namespace heliosk
{
namespace cases
{

//---------------------------------------------------------------------------//
/*!
  \file mach3_flow.hpp
  \brief Uniform Mach 3.0 supersonic freestream along the +x direction.

  Default primitive state (for gamma = 1.4, sound speed c_inf = 1.0):
      (rho, u, v[, w], p) = (1.4, 3.0, 0.0[, 0.0], 1.0)
*/
template <class M>
    requires( model::UsesEulerFlux<M>::value && model::PhysicalModel<M> )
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
        using PIdx = typename M::PIdx;
        Scalar P[M::nprim()]{};
        const Scalar c_inf = Kokkos::sqrt( params.gamma * p_inf / rho_inf );
        P[PIdx::rho] = rho_inf;
        P[PIdx::u] = mach_inf * c_inf;
        P[PIdx::p] = p_inf;
        M::primToCons( P, U, params );
    }
};

} // namespace cases
} // namespace heliosk

#endif // end HELIOSK_CASE_MACH3_FLOW_HPP

//---------------------------------------------------------------------------//
/*!
  \file sod_shock_tube.hpp
  \brief Classical 1D Sod shock tube along the x-axis.

  Discontinuity at normalized x-coordinate xi_0 = 0.5:
      xi_0 < 0.5 : (rho, u, p) = (1.0,   0.0, 1.0)
      xi_0 >= 0.5: (rho, u, p) = (0.125, 0.0, 0.1)
*/
#ifndef HELIOSK_INITIAL_CONDITIONS_SOD_SHOCK_TUBE_HPP
#define HELIOSK_INITIAL_CONDITIONS_SOD_SHOCK_TUBE_HPP

#include "initial_conditions/cell_state.hpp"
#include "model/euler_model.hpp"

namespace heliosk
{
namespace initial_conditions
{
template <class M>
    requires model::EulerFluxModel<M>
struct SodShockTube
{
    using ModelType = M;
    using Params = typename M::Params;

    Scalar split_xi = 0.5;
    Scalar rho_left = 1.0;
    Scalar p_left = 1.0;
    Scalar rho_right = 0.125;
    Scalar p_right = 0.1;

    KOKKOS_INLINE_FUNCTION void
    operator()( const Kokkos::Array<Scalar, Dim>& /*x*/,
                const Kokkos::Array<Scalar, Dim>& xi, Scalar* U,
                const Params& params ) const noexcept
    {
        using PrimitiveIndex = typename M::PrimitiveIndex;
        Scalar P[M::nprim()]{};
        if ( xi[0] < split_xi )
        {
            P[PrimitiveIndex::rho] = rho_left;
            P[PrimitiveIndex::p] = p_left;
        }
        else
        {
            P[PrimitiveIndex::rho] = rho_right;
            P[PrimitiveIndex::p] = p_right;
        }
        M::primToCons( P, U, params );
    }
};

} // namespace initial_conditions
} // namespace heliosk

#endif // end HELIOSK_INITIAL_CONDITIONS_SOD_SHOCK_TUBE_HPP

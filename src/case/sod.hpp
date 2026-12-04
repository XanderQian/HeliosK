#ifndef HELIOSK_CASE_SOD_HPP
#define HELIOSK_CASE_SOD_HPP

#include "case/case_base.hpp"
#include "model/euler_model.hpp"

namespace heliosk
{
namespace cases
{

//---------------------------------------------------------------------------//
/*!
  \file sod.hpp
  \brief Classical 1D Sod shock tube along the x-axis.

  Discontinuity at normalized x-coordinate xi_0 = 0.5:
      xi_0 < 0.5 : (rho, u, p) = (1.0,   0.0, 1.0)
      xi_0 >= 0.5: (rho, u, p) = (0.125, 0.0, 0.1)
*/
template <class M>
    requires( model::UsesEulerFlux<M>::value && model::PhysicalModel<M> )
struct Sod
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
        using PIdx = typename M::PIdx;
        Scalar P[M::nprim()]{};
        if ( xi[0] < split_xi )
        {
            P[PIdx::rho] = rho_left;
            P[PIdx::p] = p_left;
        }
        else
        {
            P[PIdx::rho] = rho_right;
            P[PIdx::p] = p_right;
        }
        M::primToCons( P, U, params );
    }
};

} // namespace cases
} // namespace heliosk

#endif // end HELIOSK_CASE_SOD_HPP

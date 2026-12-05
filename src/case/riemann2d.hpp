#ifndef HELIOSK_CASE_RIEMANN2D_HPP
#define HELIOSK_CASE_RIEMANN2D_HPP

#include "case/case_base.hpp"
#include "model/euler_model.hpp"

namespace heliosk
{
namespace cases
{

//---------------------------------------------------------------------------//
/*!
  \file riemann2d.hpp
  \brief Four-quadrant 2D Riemann problem (Configuration 3, extruded in 3D).

  Quadrant primitive states (rho, u, v, p) around (xi_x, xi_y) = (0.5, 0.5)
  for gamma = 1.4.
*/
template <class M>
    requires( model::UsesEulerFlux<M>::value && model::PhysicalModel<M> )
struct Riemann2D
{
    using ModelType = M;
    using Params = typename M::Params;

    Kokkos::Array<Scalar, 4> upper_right{ 1.5, 0.0, 0.0, 1.5 };
    Kokkos::Array<Scalar, 4> upper_left{ 0.5323, 1.206, 0.0, 0.3 };
    Kokkos::Array<Scalar, 4> lower_left{ 0.138, 1.206, 1.206, 0.029 };
    Kokkos::Array<Scalar, 4> lower_right{ 0.5323, 0.0, 1.206, 0.3 };
    Scalar split_x = 0.5;
    Scalar split_y = 0.5;

    KOKKOS_INLINE_FUNCTION void
    operator()( const Kokkos::Array<Scalar, Dim>& /*x*/,
                const Kokkos::Array<Scalar, Dim>& xi, Scalar* U,
                const Params& params ) const noexcept
    {
        const auto& q = xi[1] >= split_y
                            ? ( xi[0] >= split_x ? upper_right : upper_left )
                            : ( xi[0] >= split_x ? lower_right : lower_left );

        using PIdx = typename M::PIdx;
        Scalar P[M::nprim()]{};
        P[PIdx::rho] = q[0];
        P[PIdx::u] = q[1];
        P[PIdx::u + 1] = q[2];
        P[PIdx::p] = q[3];

        M::primToCons( P, U, params );
    }
};

} // namespace cases
} // namespace heliosk

#endif // end HELIOSK_CASE_RIEMANN2D_HPP

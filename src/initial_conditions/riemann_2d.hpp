//---------------------------------------------------------------------------//
/*!
  \file riemann_2d.hpp
  \brief Four-quadrant 2D Riemann problem (Configuration 3, extruded in 3D).

  Quadrant primitive states (rho, u, v, p) around (xi_x, xi_y) = (0.5, 0.5)
  for gamma = 1.4.
*/
#ifndef HELIOSK_INITIAL_CONDITIONS_RIEMANN_2D_HPP
#define HELIOSK_INITIAL_CONDITIONS_RIEMANN_2D_HPP

#include "initial_conditions/cell_state.hpp"
#include "model/euler_model.hpp"

namespace heliosk
{
namespace initial_conditions
{
template <class M>
    requires model::EulerFluxModel<M>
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

        using PrimitiveIndex = typename M::PrimitiveIndex;
        Scalar P[M::nprim()]{};
        P[PrimitiveIndex::rho] = q[0];
        P[PrimitiveIndex::u] = q[1];
        P[PrimitiveIndex::u + 1] = q[2];
        P[PrimitiveIndex::p] = q[3];

        M::primToCons( P, U, params );
    }
};

} // namespace initial_conditions
} // namespace heliosk

#endif // end HELIOSK_INITIAL_CONDITIONS_RIEMANN_2D_HPP

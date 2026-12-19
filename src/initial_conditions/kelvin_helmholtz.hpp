//---------------------------------------------------------------------------//
/*!
  \file kelvin_helmholtz.hpp
  \brief Periodic double shear layer Kelvin-Helmholtz instability.

  Smoothly smoothed jet in the x-y plane (extruded uniformly along z in 3D):
      rho_inner = 2.0, rho_outer = 1.0,
      u_inner   = +0.5, u_outer  = -0.5, p = 2.5,
      v         = amplitude * sin( 2 * pi * mode * xi_x ).
*/
#ifndef HELIOSK_INITIAL_CONDITIONS_KELVIN_HELMHOLTZ_HPP
#define HELIOSK_INITIAL_CONDITIONS_KELVIN_HELMHOLTZ_HPP

#include "initial_conditions/cell_state.hpp"
#include "model/euler_model.hpp"

namespace heliosk
{
namespace initial_conditions
{
template <class M>
    requires model::EulerFluxModel<M>
struct KelvinHelmholtz
{
    using ModelType = M;
    using Params = typename M::Params;

    Scalar rho_inner = 2.0;
    Scalar rho_outer = 1.0;
    Scalar u_inner = 0.5;
    Scalar u_outer = -0.5;
    Scalar pressure = 2.5;
    Scalar thickness = 0.025;
    Scalar amplitude = 0.01;
    int mode = 2;

    KOKKOS_INLINE_FUNCTION void
    operator()( const Kokkos::Array<Scalar, Dim>& /*x*/,
                const Kokkos::Array<Scalar, Dim>& xi, Scalar* U,
                const Params& params ) const noexcept
    {
        constexpr Scalar pi = Scalar( 3.141592653589793238462643383279502884 );
        const Scalar H =
            Scalar( 0.5 ) *
            ( Scalar( 1.0 ) -
              Kokkos::tanh( Kokkos::cos( Scalar( 2.0 ) * pi * xi[1] ) /
                            ( Scalar( 2.0 ) * pi * thickness ) ) );

        using PrimitiveIndex = typename M::PrimitiveIndex;
        Scalar P[M::nprim()]{};
        P[PrimitiveIndex::rho] = rho_outer + ( rho_inner - rho_outer ) * H;
        P[PrimitiveIndex::u] = u_outer + ( u_inner - u_outer ) * H;
        P[PrimitiveIndex::u + 1] =
            amplitude * Kokkos::sin( Scalar( 2.0 ) * pi * mode * xi[0] );
        P[PrimitiveIndex::p] = pressure;

        M::primToCons( P, U, params );
    }
};

} // namespace initial_conditions
} // namespace heliosk

#endif // end HELIOSK_INITIAL_CONDITIONS_KELVIN_HELMHOLTZ_HPP

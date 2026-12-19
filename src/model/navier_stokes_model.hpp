//---------------------------------------------------------------------------//
/*!
  \file navier_stokes_model.hpp
  \brief Compressible Navier-Stokes equations.
  Single-component viscous compressible flow. Conservative state
  U = (rho, rho u, E) with E = rho e + rho |u|^2 / 2, primitive state
  P = (rho, u, p). Extends the inviscid Euler physics with constant
  transport properties: shear viscosity mu, bulk viscosity mu_b, and
  thermal conductivity kappa closed through the Prandtl number,
  kappa = mu cp / Pr with cp = gamma / (gamma - 1) in the ideal-gas
  normalization R = 1 (temperature T = p / rho).

  The viscous stress tensor and heat flux are not part of the inviscid
  hyperbolic flux; they are evaluated separately by the viscous flux
  kernels in finite_volume/viscous_flux.hpp:
    tau_ij = mu ( du_i/dx_j + du_j/dx_i ) + ( mu_b - 2 mu / 3 ) div(u) delta_ij
    q_d    = -kappa dT/dx_d

  \tparam Gas  Equation of state type. Must satisfy the EquationOfState
               concept (static internalEnergy / pressure / soundSpeedSquared
               device functions and a trivially copyable Params type).
*/
#ifndef HELIOSK_MODEL_NAVIER_STOKES_MODEL_HPP
#define HELIOSK_MODEL_NAVIER_STOKES_MODEL_HPP

#include "model/euler_model.hpp"

namespace heliosk
{
namespace model
{

//! Navier-Stokes adds viscous stress and heat conduction to the Euler
//! conservation laws. The hyperbolic flux depends only on the gas parameters.
template <eos::EquationOfState Gas>
class NavierStokesModel : public EulerModel<Gas>
{
  public:
    struct Params : Gas::Params
    {
        bool enabled = false;
        Scalar shear_viscosity = 0.0; //!< Dynamic viscosity mu.
        Scalar bulk_viscosity = 0.0;  //!< Bulk viscosity mu_b.
        Scalar prandtl = 0.71;        //!< Prandtl number Pr = mu cp / kappa.
    };

    //! Temperature T = p / rho in the ideal-gas normalization R = 1.
    KOKKOS_INLINE_FUNCTION static Scalar temperature( const Scalar rho,
                                                      const Scalar p ) noexcept
    {
        return p / rho;
    }

    //! Shear viscosity mu. Constant-property model for now; a
    //! temperature-dependent variant (e.g. Sutherland) plugs in here.
    KOKKOS_INLINE_FUNCTION static Scalar
    shearViscosity( const Params& params ) noexcept
    {
        return params.shear_viscosity;
    }

    //! Second viscosity coefficient lambda = mu_b - 2 mu / 3 multiplying the
    //! volumetric part div(u) delta_ij of the viscous stress tensor.
    KOKKOS_INLINE_FUNCTION static Scalar
    secondViscosity( const Params& params ) noexcept
    {
        return params.bulk_viscosity - 2.0 * params.shear_viscosity / 3.0;
    }

    //! Constant-volume specific heat cv = 1 / (gamma - 1) in the ideal-gas
    //! normalization R = 1.
    KOKKOS_INLINE_FUNCTION static Scalar
    isochoricHeatCapacity( const Params& params ) noexcept
    {
        return Scalar( 1.0 ) / ( params.gamma - Scalar( 1.0 ) );
    }

    //! Constant-pressure specific heat cp = gamma / (gamma - 1) in the
    //! ideal-gas normalization R = 1.
    KOKKOS_INLINE_FUNCTION static Scalar
    isobaricHeatCapacity( const Params& params ) noexcept
    {
        return params.gamma / ( params.gamma - Scalar( 1.0 ) );
    }

    //! Thermal conductivity kappa = mu cp / Pr with the calorically perfect
    //! cp = gamma / (gamma - 1) in the normalization R = 1. Zero Prandtl
    //! number disables heat conduction.
    KOKKOS_INLINE_FUNCTION static Scalar
    thermalConductivity( const Params& params ) noexcept
    {
        if ( params.prandtl <= 0.0 )
            return 0.0;
        return params.shear_viscosity * isobaricHeatCapacity( params ) /
               params.prandtl;
    }

    //! Viscous stress tensor component tau_{dir,j} at a cell face given the
    //! velocity gradient tensor grad[i][j] = du_i/dx_j.
    KOKKOS_INLINE_FUNCTION static Scalar
    viscousStress( const Scalar grad[Dim][Dim], const int dir, const int j,
                   const Params& params ) noexcept
    {
        const Scalar mu = params.shear_viscosity;
        const Scalar lambda = secondViscosity( params );
        Scalar stress = mu * ( grad[j][dir] + grad[dir][j] );
        if ( dir == j )
        {
            Scalar divergence = 0.0;
            for ( std::size_t d = 0; d < Dim; ++d )
                divergence += grad[d][d];
            stress += lambda * divergence;
        }
        return stress;
    }
};

} // namespace model
} // namespace heliosk

#endif // end HELIOSK_MODEL_NAVIER_STOKES_MODEL_HPP

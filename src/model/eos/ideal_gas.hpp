//---------------------------------------------------------------------------//
/*!
  \file ideal_gas.hpp
  \brief Calorically perfect ideal gas EOS.

  p = (gamma - 1) rho e, rho e = p / (gamma - 1), c^2 = gamma p / rho.
*/
#ifndef HELIOSK_MODEL_EOS_IDEAL_GAS_HPP
#define HELIOSK_MODEL_EOS_IDEAL_GAS_HPP

#include <cmath>

#include <Kokkos_Core.hpp>

#include "model/conservation_laws.hpp"

namespace heliosk
{
namespace model
{
namespace eos
{

struct IdealGas
{
    //! Runtime parameters, trivially copyable for kernel capture.
    struct Params
    {
        Scalar gamma = 1.4;
    };

    // gamma = cp/cv > 1 makes rho e = p/(gamma-1) positive for p > 0.
    // A finite gamma is required for finite thermal energy and c^2.
    static bool valid( const Params& params ) noexcept
    {
        return std::isfinite( params.gamma ) && params.gamma > Scalar( 1.0 );
    }

    // p = (gamma - 1) rho e, where rho e is internal energy density.
    KOKKOS_INLINE_FUNCTION static Scalar
    pressure( Scalar, Scalar rho_e, const Params& params ) noexcept
    {
        return ( params.gamma - 1.0 ) * rho_e;
    }

    // rho e = p / (gamma - 1), with gamma > 1.
    KOKKOS_INLINE_FUNCTION static Scalar
    internalEnergy( Scalar, Scalar p, const Params& params ) noexcept
    {
        return p / ( params.gamma - 1.0 );
    }

    // c^2 = (partial p / partial rho)_s = gamma p / rho.
    KOKKOS_INLINE_FUNCTION static Scalar
    soundSpeedSquared( Scalar rho, Scalar p, const Params& params ) noexcept
    {
        return params.gamma * p / rho;
    }
};

} // namespace eos
} // namespace model
} // namespace heliosk

#endif // end HELIOSK_MODEL_EOS_IDEAL_GAS_HPP

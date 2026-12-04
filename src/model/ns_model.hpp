#ifndef HELIOSK_MODEL_NS_MODEL_HPP
#define HELIOSK_MODEL_NS_MODEL_HPP

#include <string>
#include <type_traits>
#include <vector>

#include <Kokkos_Core.hpp>

#include "model.hpp"
#include "types.hpp"

namespace heliosk
{
namespace model
{

/*!
  \file ns_model.hpp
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
  kernels in equation/viscous_flux.hpp:
    tau_ij = mu ( du_i/dx_j + du_j/dx_i ) + ( mu_b - 2 mu / 3 ) div(u) delta_ij
    q_d    = -kappa dT/dx_d

  \tparam Gas  Equation of state type. Must satisfy the EquationOfState
               concept (static internalEnergy / pressure / soundSpeedSquared
               device functions and a trivially copyable Params type).
*/

//---------------------------------------------------------------------------//
// Runtime transport parameters extending the gas EOS parameters.
//---------------------------------------------------------------------------//
template <class Gas>
struct NSParams : Gas::Params
{
    bool enabled = false;         //!< Runtime viscous-term enable switch.
    Scalar shear_viscosity = 0.0; //!< Shear viscosity mu.
    Scalar bulk_viscosity = 0.0;  //!< Bulk viscosity mu_b (Stokes hypothesis).
    Scalar prandtl = 0.71;        //!< Prandtl number Pr = mu cp / kappa.
};

//---------------------------------------------------------------------------//
template <class Gas>
class NSModel : public Model<NSModel<Gas>, NSParams<Gas>>
{
  public:
    using EOSType = Gas;
    using Params = NSParams<Gas>;

    //! Compile-time detection tags used by computeRHS to select the Euler
    //! hyperbolic subsystem and enable viscous flux evaluation plus the
    //! parabolic time-step constraint.
    static constexpr bool uses_euler_flux = true;
    static constexpr bool is_viscous = true;

    //-----------------------------------------------------------------------//
    // State layout.
    //-----------------------------------------------------------------------//
    struct PIdx
    {
        enum
        {
            rho = 0,
            u = 1,
            p = 1 + Dim,
            nprim = Dim + 2
        };
    };

    struct CIdx
    {
        enum
        {
            rho = 0,
            rhou = 1,
            E = 1 + Dim,
            ncons = Dim + 2
        };
    };

    static std::vector<std::string> primitiveVarNames()
    {
        if constexpr ( Dim == 2 )
            return { "rho", "u", "v", "p" };
        else
            return { "rho", "u", "v", "w", "p" };
    }

    static std::vector<std::string> conservativeVarNames()
    {
        if constexpr ( Dim == 2 )
            return { "rho", "rhou", "rhov", "E" };
        else
            return { "rho", "rhou", "rhov", "rhow", "E" };
    }

    //-----------------------------------------------------------------------//
    // Model interface implementation.
    //-----------------------------------------------------------------------//
    KOKKOS_INLINE_FUNCTION static constexpr int ncons_impl() noexcept
    {
        return CIdx::ncons;
    }

    KOKKOS_INLINE_FUNCTION static constexpr int nprim_impl() noexcept
    {
        return PIdx::nprim;
    }

    KOKKOS_INLINE_FUNCTION static Scalar getDensity( const Scalar* P ) noexcept
    {
        return P[PIdx::rho];
    }

    KOKKOS_INLINE_FUNCTION static constexpr int numMass() noexcept { return 1; }

    KOKKOS_INLINE_FUNCTION static constexpr Kokkos::Array<int, 1>
    massIndices() noexcept
    {
        return { static_cast<int>( CIdx::rho ) };
    }

    KOKKOS_INLINE_FUNCTION static void
    primToCons_impl( const Scalar* P, Scalar* C, const Params& params ) noexcept
    {
        const Scalar rho = P[PIdx::rho];
        C[CIdx::rho] = rho;
        Scalar kinetic = 0.0;
        for ( std::size_t d = 0; d < Dim; ++d )
        {
            const Scalar u = P[PIdx::u + d];
            C[CIdx::rhou + d] = rho * u;
            kinetic += 0.5 * rho * u * u;
        }
        C[CIdx::E] = Gas::internalEnergy( rho, P[PIdx::p], params ) + kinetic;
    }

    KOKKOS_INLINE_FUNCTION static void
    consToPrim_impl( const Scalar* C, Scalar* P, const Params& params ) noexcept
    {
        const Scalar rho = C[CIdx::rho];
        P[PIdx::rho] = rho;
        Scalar kinetic = 0.0;
        for ( std::size_t d = 0; d < Dim; ++d )
        {
            const Scalar u = C[CIdx::rhou + d] / rho;
            P[PIdx::u + d] = u;
            kinetic += 0.5 * rho * u * u;
        }
        P[PIdx::p] = Gas::pressure( rho, C[CIdx::E] - kinetic, params );
    }

    KOKKOS_INLINE_FUNCTION static void
    fluxFromPrim_impl( const Scalar* P, int dir, Scalar* F,
                       const Params& params ) noexcept
    {
        const Scalar rho = P[PIdx::rho];
        const Scalar p = P[PIdx::p];
        const Scalar un = P[PIdx::u + dir];
        Scalar kinetic = 0.0;
        F[CIdx::rho] = rho * un;
        for ( std::size_t d = 0; d < Dim; ++d )
        {
            const Scalar u = P[PIdx::u + d];
            kinetic += 0.5 * rho * u * u;
            F[CIdx::rhou + d] =
                rho * un * u + ( d == (std::size_t)dir ? p : 0.0 );
        }
        F[CIdx::E] =
            ( Gas::internalEnergy( rho, p, params ) + kinetic + p ) * un;
    }

    KOKKOS_INLINE_FUNCTION static void
    fluxFromCons_impl( const Scalar* C, int dir, Scalar* F,
                       const Params& params ) noexcept
    {
        Scalar P[PIdx::nprim];
        consToPrim_impl( C, P, params );
        fluxFromPrim_impl( P, dir, F, params );
    }

    //-----------------------------------------------------------------------//
    // Transport properties.
    //-----------------------------------------------------------------------//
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

//---------------------------------------------------------------------------//
template <class>
struct IsNSModel : std::false_type
{
};

template <class E>
struct IsNSModel<NSModel<E>> : std::true_type
{
};

} // namespace model
} // namespace heliosk

#endif // end HELIOSK_MODEL_NS_MODEL_HPP

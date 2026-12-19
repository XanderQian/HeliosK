//---------------------------------------------------------------------------//
/*!
  \file euler_model.hpp
  \brief Compressible Euler equations.

  Single-component inviscid compressible flow. Conservative state
  U = (rho, rho u, E) with E = rho e + rho |u|^2 / 2, primitive state
  P = (rho, u, p). The equation of state supplies the thermal relation
  between rho e, rho and p.

  \tparam Gas  Single-phase equation of state.
*/
#ifndef HELIOSK_MODEL_EULER_MODEL_HPP
#define HELIOSK_MODEL_EULER_MODEL_HPP

#include <string>
#include <vector>

#include <Kokkos_Core.hpp>

#include "math/precision.hpp"
#include "model/conservation_laws.hpp"

namespace heliosk
{
namespace model
{

template <eos::EquationOfState Gas>
class EulerModel
{
  public:
    using EOSType = Gas;
    using Params = typename Gas::Params;

    //! The inviscid Euler equations are themselves the Euler hyperbolic
    //! subsystem used by the finite-volume flux kernels.
    static constexpr bool uses_euler_flux = true;

    //! Primitive component indices. Velocities form the contiguous block
    //! [u, u+Dim).
    struct PrimitiveIndex
    {
        enum
        {
            rho = 0,
            u = 1,
            p = 1 + Dim,
            nprim = Dim + 2
        };
    };

    //! Conservative component indices. Momenta form the contiguous block
    //! [rhou, rhou+Dim).
    struct ConservedIndex
    {
        enum
        {
            rho = 0,
            rhou = 1,
            E = 1 + Dim,
            ncons = Dim + 2
        };
    };

    //! Primitive variable names, for output. Host only.
    static std::vector<std::string> primitiveVarNames()
    {
        if constexpr ( Dim == 2 )
            return { "rho", "u", "v", "p" };
        else
            return { "rho", "u", "v", "w", "p" };
    }

    //! Conservative variable names, for output. Host only.
    static std::vector<std::string> conservativeVarNames()
    {
        if constexpr ( Dim == 2 )
            return { "rho", "rhou", "rhov", "E" };
        else
            return { "rho", "rhou", "rhov", "rhow", "E" };
    }

    KOKKOS_INLINE_FUNCTION static constexpr int ncons() noexcept
    {
        return ConservedIndex::ncons;
    }

    KOKKOS_INLINE_FUNCTION static constexpr int nprim() noexcept
    {
        return PrimitiveIndex::nprim;
    }

    KOKKOS_INLINE_FUNCTION static Scalar getDensity( const Scalar* P ) noexcept
    {
        return P[PrimitiveIndex::rho];
    }

    //! Number of mass-like conservative components, each advected with the
    //! star-state volume scaling in contact-resolving Riemann solvers.
    //! Single-phase Euler: just the density.
    KOKKOS_INLINE_FUNCTION static constexpr int numMass() noexcept { return 1; }

    //! Conservative indices of the mass components.
    KOKKOS_INLINE_FUNCTION static constexpr Kokkos::Array<int, 1>
    massIndices() noexcept
    {
        return { static_cast<int>( ConservedIndex::rho ) };
    }

    //-----------------------------------------------------------------------//
    // U = (rho, rho u, E), E = rho e + rho |u|^2 / 2.
    // The EOS supplies rho e from density and pressure.
    KOKKOS_INLINE_FUNCTION static void
    primToCons( const Scalar* P, Scalar* C, const Params& params ) noexcept
    {
        const Scalar rho = P[PrimitiveIndex::rho];
        C[ConservedIndex::rho] = rho;
        Scalar kinetic = 0.0;
        for ( std::size_t d = 0; d < Dim; ++d )
        {
            const Scalar u = P[PrimitiveIndex::u + d];
            C[ConservedIndex::rhou + d] = rho * u;
            kinetic += 0.5 * rho * u * u;
        }
        C[ConservedIndex::E] =
            Gas::internalEnergy( rho, P[PrimitiveIndex::p], params ) + kinetic;
    }

    //-----------------------------------------------------------------------//
    // u = (rho u)/rho, rho e = E - |rho u|^2/(2 rho).
    // Pressure follows from the thermal energy, not total energy.
    KOKKOS_INLINE_FUNCTION static void
    consToPrim( const Scalar* C, Scalar* P, const Params& params ) noexcept
    {
        const Scalar rho = C[ConservedIndex::rho];
        P[PrimitiveIndex::rho] = rho;
        Scalar kinetic = 0.0;
        for ( std::size_t d = 0; d < Dim; ++d )
        {
            const Scalar u = C[ConservedIndex::rhou + d] / rho;
            P[PrimitiveIndex::u + d] = u;
            kinetic += 0.5 * rho * u * u;
        }
        P[PrimitiveIndex::p] =
            Gas::pressure( rho, C[ConservedIndex::E] - kinetic, params );
    }

    //-----------------------------------------------------------------------//
    // F_n = (rho u_n, rho u_n u + p n, (E + p) u_n).
    // Pressure transports momentum normally and does work at rate p u_n.
    KOKKOS_INLINE_FUNCTION static void
    fluxFromPrim( const Scalar* P, int dir, Scalar* F,
                  const Params& params ) noexcept
    {
        const Scalar rho = P[PrimitiveIndex::rho];
        const Scalar p = P[PrimitiveIndex::p];
        const Scalar un = P[PrimitiveIndex::u + dir];
        Scalar kinetic = 0.0;
        F[ConservedIndex::rho] = rho * un;
        for ( std::size_t d = 0; d < Dim; ++d )
        {
            const Scalar u = P[PrimitiveIndex::u + d];
            kinetic += 0.5 * rho * u * u;
            F[ConservedIndex::rhou + d] =
                rho * un * u +
                ( d == static_cast<std::size_t>( dir ) ? p : 0.0 );
        }
        F[ConservedIndex::E] =
            ( Gas::internalEnergy( rho, p, params ) + kinetic + p ) * un;
    }

    //-----------------------------------------------------------------------//
    // F_n(U) = F_n(P(U)); p = p(rho, E - rho |u|^2/2).
    KOKKOS_INLINE_FUNCTION static void
    fluxFromCons( const Scalar* C, int dir, Scalar* F,
                  const Params& params ) noexcept
    {
        Scalar P[PrimitiveIndex::nprim];
        consToPrim( C, P, params );
        fluxFromPrim( P, dir, F, params );
    }
};

} // namespace model
} // namespace heliosk

#endif // end HELIOSK_MODEL_EULER_MODEL_HPP

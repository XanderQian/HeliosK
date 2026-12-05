#ifndef HELIOSK_MODEL_EULER_MODEL_HPP
#define HELIOSK_MODEL_EULER_MODEL_HPP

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

//---------------------------------------------------------------------------//
/*!
  \file euler_model.hpp
  \brief Compressible Euler equations.

  Single-component inviscid compressible flow. Conservative state
  U = (rho, rho u, E) with E = rho e + rho |u|^2 / 2, primitive state
  P = (rho, u, p). The equation of state supplies the thermal relation
  between rho e, rho and p.

  \tparam Gas  Equation of state type. Must provide static device functions
               internalEnergy( rho, p, params ) -> rho e and
               pressure( rho, rhoe, params ) -> p, plus a trivially copyable
               Params type.
*/
template <class Gas>
class EulerModel : public Model<EulerModel<Gas>, typename Gas::Params>
{
  public:
    using EOSType = Gas;
    using Params = typename Gas::Params;

    //! The inviscid Euler equations are themselves the Euler hyperbolic
    //! subsystem used by the finite-volume flux kernels.
    static constexpr bool uses_euler_flux = true;

    //! Primitive component indices. Velocities form the contiguous block
    //! [u, u+Dim).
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

    //! Conservative component indices. Momenta form the contiguous block
    //! [rhou, rhou+Dim).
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

    //! Number of mass-like conservative components, each advected with the
    //! star-state volume scaling in contact-resolving Riemann solvers.
    //! Single-phase Euler: just the density.
    KOKKOS_INLINE_FUNCTION static constexpr int numMass() noexcept { return 1; }

    //! Conservative indices of the mass components.
    KOKKOS_INLINE_FUNCTION static constexpr Kokkos::Array<int, 1>
    massIndices() noexcept
    {
        return { static_cast<int>( CIdx::rho ) };
    }

    //-----------------------------------------------------------------------//
    // U = (rho, rho u, E), E = rho e + rho |u|^2 / 2.
    // The EOS supplies rho e from density and pressure.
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

    //-----------------------------------------------------------------------//
    // u = (rho u)/rho, rho e = E - |rho u|^2/(2 rho).
    // Pressure follows from the thermal energy, not total energy.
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

    //-----------------------------------------------------------------------//
    // F_n = (rho u_n, rho u_n u + p n, (E + p) u_n).
    // Pressure transports momentum normally and does work at rate p u_n.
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

    //-----------------------------------------------------------------------//
    // F_n(U) = F_n(P(U)); p = p(rho, E - rho |u|^2/2).
    KOKKOS_INLINE_FUNCTION static void
    fluxFromCons_impl( const Scalar* C, int dir, Scalar* F,
                       const Params& params ) noexcept
    {
        Scalar P[PIdx::nprim];
        consToPrim_impl( C, P, params );
        fluxFromPrim_impl( P, dir, F, params );
    }
};

//! Euler model trait.
template <class>
struct IsEulerModel : std::false_type
{
};

template <class E>
struct IsEulerModel<EulerModel<E>> : std::true_type
{
};

} // namespace model
} // namespace heliosk

#endif // end HELIOSK_MODEL_EULER_MODEL_HPP

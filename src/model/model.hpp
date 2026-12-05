#ifndef HELIOSK_MODEL_MODEL_HPP
#define HELIOSK_MODEL_MODEL_HPP

#include <concepts>
#include <type_traits>

#include <Kokkos_Core.hpp>

#include "types.hpp"

namespace heliosk
{
namespace model
{

//---------------------------------------------------------------------------//
/*!
  \file model.hpp
  \brief CRTP base for physical models.

  A physical model defines point-wise physics only: how conservative and
  primitive states convert into each other and what the physical flux is.
  It has no knowledge of grids, stencils, halos, or time integration and
  carries no data. All functions are static and device-callable so that
  kernels can use the model with zero overhead.

  Derived models implement the _impl functions; this base forwards to them
  through the CRTP type, so there is no virtual dispatch anywhere.
*/
template <class Derived, class Parameters>
class Model
{
  public:
    //! Runtime physical parameters (e.g. EOS constants), trivially copyable
    //! so they can be captured by value into Kokkos kernels.
    using Params = Parameters;

    //! Number of conservative components.
    KOKKOS_INLINE_FUNCTION static constexpr int ncons() noexcept
    {
        return Derived::ncons_impl();
    }

    //! Number of primitive components.
    KOKKOS_INLINE_FUNCTION static constexpr int nprim() noexcept
    {
        return Derived::nprim_impl();
    }

    //! Convert a conservative state C to a primitive state P.
    KOKKOS_INLINE_FUNCTION static void
    consToPrim( const Scalar* C, Scalar* P, const Params& params ) noexcept
    {
        Derived::consToPrim_impl( C, P, params );
    }

    //! Convert a primitive state P to a conservative state C.
    KOKKOS_INLINE_FUNCTION static void
    primToCons( const Scalar* P, Scalar* C, const Params& params ) noexcept
    {
        Derived::primToCons_impl( P, C, params );
    }

    //! Physical flux in direction dir from a primitive state.
    KOKKOS_INLINE_FUNCTION static void
    fluxFromPrim( const Scalar* P, int dir, Scalar* F,
                  const Params& params ) noexcept
    {
        Derived::fluxFromPrim_impl( P, dir, F, params );
    }

    //! Physical flux in direction dir from a conservative state.
    KOKKOS_INLINE_FUNCTION static void
    fluxFromCons( const Scalar* C, int dir, Scalar* F,
                  const Params& params ) noexcept
    {
        Derived::fluxFromCons_impl( C, dir, F, params );
    }
};

//---------------------------------------------------------------------------//
//! Compile-time contract every physical model must satisfy.
template <class M>
concept PhysicalModel = std::is_trivially_copyable_v<typename M::Params> &&
                        requires( const Scalar* P, Scalar* Q, int dir,
                                  const typename M::Params& params ) {
                            M::PIdx::u;
                            M::PIdx::p;
                            { M::ncons() } -> std::same_as<int>;
                            { M::nprim() } -> std::same_as<int>;
                            {
                                M::primToCons( P, Q, params )
                            } -> std::same_as<void>;
                            {
                                M::consToPrim( P, Q, params )
                            } -> std::same_as<void>;
                            {
                                M::fluxFromPrim( P, dir, Q, params )
                            } -> std::same_as<void>;
                            {
                                M::fluxFromCons( P, dir, Q, params )
                            } -> std::same_as<void>;
                            { M::getDensity( P ) } -> std::same_as<Scalar>;
                        };

//! Model classification traits, for compile-time dispatch of numerical
//! methods on model kind. Models specialize their own IsXxxModel trait.
template <class>
struct IsModel : std::false_type
{
};

template <class Derived, class Params>
struct IsModel<Model<Derived, Params>> : std::true_type
{
};

//! Whether a model uses the compressible Euler flux as its hyperbolic
//! subsystem. Models opt in with a static constexpr uses_euler_flux member;
//! this includes both inviscid Euler and viscous Navier-Stokes models.
template <class M, class Enable = void>
struct UsesEulerFlux : std::false_type
{
};

template <class M>
struct UsesEulerFlux<M, std::void_t<decltype( M::uses_euler_flux )>>
    : std::bool_constant<M::uses_euler_flux>
{
};

//! Whether a model carries viscous stresses and heat conduction. Models opt
//! in with a static constexpr is_viscous member.
template <class M, class Enable = void>
struct IsViscousModel : std::false_type
{
};

template <class M>
struct IsViscousModel<M, std::void_t<decltype( M::is_viscous )>>
    : std::bool_constant<M::is_viscous>
{
};

} // namespace model
} // namespace heliosk

#endif // end HELIOSK_MODEL_MODEL_HPP

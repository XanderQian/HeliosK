#ifndef HELIOSK_RIEMANN_RIEMANN_HPP
#define HELIOSK_RIEMANN_RIEMANN_HPP

#include <concepts>
#include <type_traits>
#include <utility>

#include "types.hpp"
#include "../../model/model.hpp"

namespace heliosk
{
namespace riemann
{

//---------------------------------------------------------------------------//
/*!
  \file riemann.hpp
  \brief CRTP base and contract for Riemann solvers.

  A Riemann solver computes the numerical flux across a cell face from
  primitive left/right states:

      solve( params, PL, PR, dir, F )
      solve( params, PL, PR, dir, F, un_face )

  Inputs are primitive states because reconstruction is performed in
  primitive variables; solvers convert internally. The optional overload
  additionally reports the face normal velocity, needed by moving-mesh
  and face-advection numerics. The base only forwards; the concept below
  is the real contract.
*/
template <class Derived>
class Riemann
{
  public:
    template <class... Args>
        requires requires( Args&&... args ) {
            Derived::impl( std::forward<Args>( args )... );
        }
    KOKKOS_INLINE_FUNCTION static decltype( auto )
    solve( Args&&... args ) noexcept
    {
        return Derived::impl( std::forward<Args>( args )... );
    }
};

//! Riemann solver compile-time contract.
template <class R, class M>
concept RiemannSolver =
    model::PhysicalModel<M> && std::same_as<typename R::ModelType, M> &&
    std::same_as<typename R::Params, typename M::Params> &&
    requires( const typename M::Params& params, const Scalar* P, int dir,
              Scalar* F, Scalar& un ) {
        { R::solve( params, P, P, dir, F ) } -> std::same_as<void>;
        { R::solve( params, P, P, dir, F, un ) } -> std::same_as<void>;
    };

} // namespace riemann
} // namespace heliosk

#endif // end HELIOSK_RIEMANN_RIEMANN_HPP

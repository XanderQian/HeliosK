#ifndef HELIOSK_HYDRO_RECONSTRUCTION_RECONSTRUCTION_HPP
#define HELIOSK_HYDRO_RECONSTRUCTION_RECONSTRUCTION_HPP

#include <array>

#include <Kokkos_Core.hpp>

#include "types.hpp"

namespace heliosk
{
namespace hydro
{

//---------------------------------------------------------------------------//
/*!
  \file reconstruction.hpp
  \brief CRTP base for face-centered reconstruction interpolators.

  Face index convention: face i lies between cell (i-1) and cell i.
  An interpolator is pure point-wise interpolation mathematics: it consumes
  already-gathered scalar stencils and produces the left/right face states.
  It knows nothing about grids, views, components, or models - gathering
  stencils is the driver kernel's business.

  The compile-time stencil metadata is the contract with the rest of the
  system: offsetsL/offsetsR tell the kernel which cells to gather relative
  to the face, and requiredNumGhost is the halo width the mesh must
  provide for this scheme.
*/
template <class Derived>
struct Interpolator
{
    //! Stencil size per side.
    KOKKOS_INLINE_FUNCTION static constexpr int stencilSize() noexcept
    {
        return Derived::stencilSize_impl();
    }

    //! Cell offsets for the left state, relative to the face index.
    KOKKOS_INLINE_FUNCTION static constexpr auto offsetsL() noexcept
    {
        return Derived::offsetsL_impl();
    }

    //! Cell offsets for the right state, relative to the face index.
    KOKKOS_INLINE_FUNCTION static constexpr auto offsetsR() noexcept
    {
        return Derived::offsetsR_impl();
    }

    //! Ghost cell layers required for safe stencil access.
    KOKKOS_INLINE_FUNCTION static constexpr int requiredNumGhost() noexcept
    {
        return Derived::requiredNumGhost_impl();
    }

    //! Reconstruct (qL, qR) at one face from the two gathered stencils.
    KOKKOS_INLINE_FUNCTION static void
    reconstructFace( const Scalar* sL, const Scalar* sR, Scalar& qL,
                     Scalar& qR ) noexcept
    {
        Derived::impl_face( sL, sR, qL, qR );
    }
};

} // namespace hydro
} // namespace heliosk

#endif // end HELIOSK_HYDRO_RECONSTRUCTION_RECONSTRUCTION_HPP

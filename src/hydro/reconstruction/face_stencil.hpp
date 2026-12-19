//---------------------------------------------------------------------------//
/*! \file face_stencil.hpp
    \brief Finite-volume stencils and primitive traces at cell faces.
*/
#ifndef HELIOSK_HYDRO_RECONSTRUCTION_FACE_STENCIL_HPP
#define HELIOSK_HYDRO_RECONSTRUCTION_FACE_STENCIL_HPP

#include <array>
#include <concepts>

#include <Kokkos_Core.hpp>

#include "math/precision.hpp"

namespace heliosk
{
namespace hydro
{

//---------------------------------------------------------------------------//
/*!
  \brief Cell offsets about face i between cells i-1 and i.

  The left stencil starts at i-ceil(N/2). Reflecting each offset about the
  face produces the right stencil in the order used by the same polynomial.
  A scheme that needs ascending indices on both sides can supply offsetsR().
*/
template <int NumCells>
    requires( NumCells > 0 )
struct FaceStencil
{
    KOKKOS_INLINE_FUNCTION static constexpr int stencilSize() noexcept
    {
        return NumCells;
    }

    KOKKOS_INLINE_FUNCTION static constexpr int requiredNumGhost() noexcept
    {
        return ( NumCells + 1 ) / 2;
    }

    static consteval auto offsetsL() noexcept
    {
        std::array<int, NumCells> offsets{};
        for ( int i = 0; i < NumCells; ++i )
            offsets[i] = i - requiredNumGhost();
        return offsets;
    }

    static consteval auto offsetsR() noexcept
    {
        auto offsets = offsetsL();
        for ( int& offset : offsets )
            offset = -1 - offset;
        return offsets;
    }
};

//---------------------------------------------------------------------------//
//! The reconstruction order determines the width of the halo at compile time.
template <class R>
concept FaceReconstruction =
    requires( const Scalar* stencil, Scalar& left, Scalar& right ) {
        { R::stencilSize() } -> std::same_as<int>;
        { R::requiredNumGhost() } -> std::same_as<int>;
        R::offsetsL();
        R::offsetsR();
        {
            R::reconstructFace( stencil, stencil, left, right )
        } -> std::same_as<void>;
    };

//! Gather the pair of stencils from a contiguous strip of primitive states.
//! Only the resulting Kokkos array is indexed at run time on the device.
template <FaceReconstruction R>
inline constexpr auto face_offsets = []
{
    constexpr int size = R::stencilSize();
    constexpr int width = R::requiredNumGhost();
    constexpr auto left = R::offsetsL();
    constexpr auto right = R::offsetsR();
    Kokkos::Array<int, 2 * size> indices{};
    for ( int s = 0; s < size; ++s )
    {
        indices[s] = width + left[s];
        indices[size + s] = width + right[s];
    }
    return indices;
}();

//! Interpolate all primitive components in the order specified by the scheme.
template <FaceReconstruction Reconstruction, int NumPrim>
KOKKOS_INLINE_FUNCTION void reconstructPrimitives(
    const Scalar (
        &primitive )[2 * Reconstruction::requiredNumGhost()][NumPrim],
    Scalar* left, Scalar* right )
{
    constexpr int size = Reconstruction::stencilSize();
    constexpr auto offsets = face_offsets<Reconstruction>;
    for ( int c = 0; c < NumPrim; ++c )
    {
        Scalar sl[size], sr[size];
        for ( int s = 0; s < size; ++s )
        {
            sl[s] = primitive[offsets[s]][c];
            sr[s] = primitive[offsets[size + s]][c];
        }
        Reconstruction::reconstructFace( sl, sr, left[c], right[c] );
    }
}

} // namespace hydro
} // namespace heliosk

#endif // end HELIOSK_HYDRO_RECONSTRUCTION_FACE_STENCIL_HPP

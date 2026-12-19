//---------------------------------------------------------------------------//
/*!
  \file low_mach.hpp
  \brief Compile-time low-Mach dissipation-correction policies for HLL-family
  Riemann solvers.

  Godunov-type fluxes scale their acoustic dissipation with the sound speed,
  so the artificial viscosity grows like 1/Ma relative to the physical
  convective transport as Ma -> 0 (Guillard & Viozat 1999; Rieper 2011).
  Following the HLLC-LM construction of Fleischmann, Adami & Adams (JCP
  2020, "A shock-stable modification of the HLLC Riemann solver with reduced
  numerical dissipation"), the correction rescales the acoustic signal
  speeds entering the dissipative part of the flux by

      phi = sin( min(1, Ma_local / ma_limit) * pi/2 ),

  while the contact-wave dissipation and the star states are left
  unmodified. phi is exactly 1 once Ma_local >= ma_limit (explicitly
  clamped, since sin(pi/2) does not evaluate to exactly 1.0), so the
  classical scheme is recovered in transonic and supersonic flow.

  The local Mach number is based on the face-NORMAL velocity component,
      Ma_local = max( |un_L|/c_L, |un_R|/c_R ),
  as in the reference implementation: the grid-aligned shock instability
  the correction addresses is triggered in the transverse fluxes where the
  normal velocity vanishes, and the acoustic dissipation of a face Riemann
  problem is driven by the normal wave motion only.

  The policies are compile-time switches: LowMachOff::scaling folds to the
  constant 1 at compile time and the correction adds zero runtime cost.
*/
#ifndef HELIOSK_HYDRO_RIEMANN_LOW_MACH_HPP
#define HELIOSK_HYDRO_RIEMANN_LOW_MACH_HPP

#include <numbers>

#include <Kokkos_Core.hpp>

#include "math/precision.hpp"

namespace heliosk
{
namespace riemann
{

//! Disabled correction: constant unit scaling, optimized away entirely.
struct LowMachOff
{
    static constexpr bool active = false;

    template <class SoundSpeedType, class ModelType>
    KOKKOS_INLINE_FUNCTION static constexpr Scalar
    scaling( const Scalar* /*PL*/, const Scalar* /*PR*/, int /*dir*/,
             const typename ModelType::Params& /*params*/ ) noexcept
    {
        return Scalar( 1.0 );
    }
};

//! HLLC-LM style sine scaling with configurable activation limit Ma_limit.
template <double MaLimit = 0.1>
struct LowMachOn
{
    static constexpr bool active = true;
    static constexpr Scalar ma_limit = Scalar( MaLimit );

    template <class SoundSpeedType, class ModelType>
    KOKKOS_INLINE_FUNCTION static Scalar
    scaling( const Scalar* PL, const Scalar* PR, int dir,
             const typename ModelType::Params& params ) noexcept
    {
        using PrimitiveIndex = typename ModelType::PrimitiveIndex;
        constexpr Scalar pi_half = std::numbers::pi_v<Scalar> / 2;

        const Scalar cL = SoundSpeedType::evaluate( PL, params );
        const Scalar cR = SoundSpeedType::evaluate( PR, params );
        const Scalar tiny = Scalar( 1.0e-30 );
        const Scalar machL = Kokkos::fabs( PL[PrimitiveIndex::u + dir] ) /
                             Kokkos::fmax( cL, tiny );
        const Scalar machR = Kokkos::fabs( PR[PrimitiveIndex::u + dir] ) /
                             Kokkos::fmax( cR, tiny );
        const Scalar mach = Kokkos::fmax( machL, machR );
        // Clamp explicitly: sin(pi/2) is not guaranteed to evaluate to
        // exactly 1.0, but above ma_limit the correction must switch off
        // bitwise.
        if ( mach >= ma_limit )
            return Scalar( 1.0 );
        return Kokkos::sin( mach / ma_limit * pi_half );
    }
};

} // namespace riemann
} // namespace heliosk

#endif // end HELIOSK_HYDRO_RIEMANN_LOW_MACH_HPP

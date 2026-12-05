#ifndef HELIOSK_RIEMANN_LOWMACH_HPP
#define HELIOSK_RIEMANN_LOWMACH_HPP

#include <Kokkos_Core.hpp>

#include "types.hpp"

namespace heliosk
{
namespace riemann
{

//---------------------------------------------------------------------------//
/*!
  \file lowmach.hpp
  \brief Compile-time low-Mach dissipation-correction policies for HLL-family
  Riemann solvers.

  Godunov-type fluxes scale their acoustic dissipation with the sound speed,
  so the artificial viscosity grows like 1/Ma relative to the physical
  convective transport as Ma -> 0 (Guillard & Viozat 1999; Rieper 2011).
  Following the HLLC-LM construction of Fleischmann, Adami & Adams (JCP
  2020, "A shock-stable modification of the HLLC Riemann solver with reduced
  numerical dissipation"), the correction rescales the signal speeds that
  enter the dissipative part of the flux by

      phi = sin( min(1, Ma_local / ma_limit) * pi/2 ),

  while the star states (or, for HLL/HLLE, the central wave-weighted flux)
  are still formed with the original wave-speed estimates. phi is exactly
  1 once Ma_local >= ma_limit (explicitly clamped, since sin(pi/2) does
  not evaluate to exactly 1.0), so the classical scheme is recovered in
  transonic and supersonic flow.

  The local Mach number uses the orientation-independent form
      Ma_local = max( |u_L|/c_L, |u_R|/c_R )
  with the full velocity magnitude on each side, as in the L2Roe variant of
  Rieper's fix, so shear layers aligned with a face do not overtrigger the
  reduction.

  The policies are compile-time switches: LowMachOff::scaling folds to the
  constant 1 at compile time and the correction adds zero runtime cost.
*/

//! Disabled correction: constant unit scaling, optimized away entirely.
struct LowMachOff
{
    static constexpr bool active = false;

    template <class SoundSpeedType, class ModelType>
    KOKKOS_INLINE_FUNCTION static constexpr Scalar
    scaling( const Scalar* /*PL*/, const Scalar* /*PR*/,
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
    scaling( const Scalar* PL, const Scalar* PR,
             const typename ModelType::Params& params ) noexcept
    {
        using PIdx = typename ModelType::PIdx;
        constexpr Scalar pi_half = Scalar( 1.57079632679489661923 );

        const Scalar cL = SoundSpeedType::evaluate( PL, params );
        const Scalar cR = SoundSpeedType::evaluate( PR, params );
        Scalar magL = Scalar( 0.0 ), magR = Scalar( 0.0 );
        for ( std::size_t d = 0; d < Dim; ++d )
        {
            magL += PL[PIdx::u + d] * PL[PIdx::u + d];
            magR += PR[PIdx::u + d] * PR[PIdx::u + d];
        }
        const Scalar tiny = Scalar( 1.0e-30 );
        const Scalar machL = Kokkos::sqrt( magL ) / Kokkos::fmax( cL, tiny );
        const Scalar machR = Kokkos::sqrt( magR ) / Kokkos::fmax( cR, tiny );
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

#endif // end HELIOSK_RIEMANN_LOWMACH_HPP

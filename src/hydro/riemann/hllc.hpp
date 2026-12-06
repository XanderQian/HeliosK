#ifndef HELIOSK_RIEMANN_HLLC_HPP
#define HELIOSK_RIEMANN_HLLC_HPP

#include <Kokkos_Core.hpp>

#include "../../model/model.hpp"
#include "lowmach.hpp"
#include "riemann.hpp"
#include "types.hpp"
#include "wavespeed/wavespeed.hpp"

namespace heliosk
{
namespace riemann
{

//! Models with the contact-wave structure HLLC needs: velocity and
//! pressure primitives, momentum and energy conservatives, and the mass
//! component classification.
template <class M>
concept ContactModel = model::PhysicalModel<M> && requires {
    M::PIdx::u;
    M::PIdx::p;
    M::CIdx::E;
    M::CIdx::rhou;
    { M::numMass() } -> std::same_as<int>;
    M::massIndices()[0];
};

//---------------------------------------------------------------------------//
/*!
  \file hllc.hpp
  \brief HLLC contact-restoring Riemann solver.

  Restores the contact wave missing from HLL: star pressure and velocity
  follow from Rankine-Hugoniot matching across the two outer waves, and
  each conservative component is updated with the star-state scaling of
  its own jump relation.

  The optional LowMach policy implements the HLLC-LM correction of
  Fleischmann, Adami & Adams (JCP 2020) in its centralized formulation

    F = 1/2 (FL + FR) - 1/2 [ phi SR (UR - U*R) + phi SL (UL - U*L)
                              + |S*| (U*R - U*L) ],

  where the acoustic wave jumps are scaled by the Mach-dependent factor
  phi but the contact-wave dissipation |S*| (U*R - U*L) keeps full
  strength and the star states are still computed from the original
  wave-speed estimates. The central form is essential: at phi -> 0 the
  scheme degrades to a centered flux with contact dissipation, whereas
  scaling the signal speed in the upwind form FK + SK (U* - UK) would
  remove all dissipation including the contact term and produce
  grid-scale noise. With the default disabled policy the classical
  upwind-assembled flux is used unchanged.
*/
template <ContactModel Model, class Wave, class LowMach = LowMachOff>
    requires WaveSpeedEstimate<Wave, Model>
struct HLLC final : Riemann<HLLC<Model, Wave, LowMach>>
{
    using ModelType = Model;
    using Params = typename Model::Params;
    using WaveSpeedType = Wave;

    KOKKOS_INLINE_FUNCTION static void impl( const Params& params,
                                             const Scalar* PL, const Scalar* PR,
                                             int dir, Scalar* F ) noexcept
    {
        Scalar un = Scalar( 0.0 );
        impl( params, PL, PR, dir, F, un );
    }

    KOKKOS_INLINE_FUNCTION static void impl( const Params& params,
                                             const Scalar* PL, const Scalar* PR,
                                             int dir, Scalar* F,
                                             Scalar& un_face ) noexcept
    {
        using CIdx = typename Model::CIdx;
        using PIdx = typename Model::PIdx;
        constexpr int ncons = Model::ncons();
        Scalar qL[ncons], qR[ncons], FL[ncons], FR[ncons];
        Model::primToCons( PL, qL, params );
        Model::primToCons( PR, qR, params );
        Model::fluxFromPrim( PL, dir, FL, params );
        Model::fluxFromPrim( PR, dir, FR, params );
        Scalar SL, SR;
        Wave::estimate( PL, PR, dir, SL, SR, params );
        const Scalar uL = PL[PIdx::u + dir], uR = PR[PIdx::u + dir];
        const Scalar pL = PL[PIdx::p], pR = PR[PIdx::p];
        if ( SL >= 0.0 )
        {
            un_face = uL;
            for ( int m = 0; m < ncons; ++m )
                F[m] = FL[m];
            return;
        }
        if ( SR <= 0.0 )
        {
            un_face = uR;
            for ( int m = 0; m < ncons; ++m )
                F[m] = FR[m];
            return;
        }
        const Scalar rhoL = Model::getDensity( PL );
        const Scalar rhoR = Model::getDensity( PR );
        const Scalar rhoL_dL = rhoL * ( SL - uL );
        const Scalar rhoR_dR = rhoR * ( SR - uR );

        // S* = [pR-pL + rhoL(SL-uL)uL - rhoR(SR-uR)uR]
        //      / [rhoL(SL-uL) - rhoR(SR-uR)].
        // Preserve the denominator sign when bounding its magnitude.
        const Scalar denom = rhoL_dL - rhoR_dR;
        const Scalar denom_safe = ( Kokkos::fabs( denom ) > 1.e-14 )
                                      ? denom
                                      : ( denom < 0.0 ? -1.e-14 : 1.e-14 );
        const Scalar S_star =
            ( pR - pL + rhoL_dL * uL - rhoR_dR * uR ) / denom_safe;
        un_face = S_star;

        if constexpr ( LowMach::active )
        {
            // Centralized HLLC-LM flux: acoustic wave-speed jumps scaled
            // by phi, contact-wave dissipation at full strength. Both
            // star states are required; they use the original SL/SR.
            const Scalar phi =
                LowMach::template scaling<typename Wave::SoundSpeedType, Model>(
                    PL, PR, dir, params );

            Scalar qstarL[ncons], qstarR[ncons];
            for ( int side = 0; side < 2; ++side )
            {
                const Scalar* qK = ( side == 0 ) ? qL : qR;
                Scalar* qstar = ( side == 0 ) ? qstarL : qstarR;
                const Scalar SK = ( side == 0 ) ? SL : SR;
                const Scalar uK = ( side == 0 ) ? uL : uR;
                const Scalar pK = ( side == 0 ) ? pL : pR;
                const Scalar rhoK = ( side == 0 ) ? rhoL : rhoR;
                const Scalar rhoK_dK = ( side == 0 ) ? rhoL_dL : rhoR_dR;

                const Scalar denom_star = SK - S_star;
                const Scalar denom_star_safe =
                    ( Kokkos::fabs( denom_star ) > 1.e-14 )
                        ? denom_star
                        : ( denom_star < 0.0 ? -1.e-14 : 1.e-14 );
                const Scalar chi = ( SK - uK ) / denom_star_safe;
                const Scalar rho_star = rhoK_dK / denom_star_safe;

                const auto mids = Model::massIndices();
                for ( int t = 0; t < Model::numMass(); ++t )
                {
                    const int idx = mids[t];
                    qstar[idx] = qK[idx] * chi;
                }
                if constexpr ( requires {
                                   Model::numAdvected();
                                   Model::advectedIndices();
                               } )
                {
                    const auto aids = Model::advectedIndices();
                    for ( int t = 0; t < Model::numAdvected(); ++t )
                    {
                        const int idx = aids[t];
                        qstar[idx] = qK[idx] * chi;
                    }
                }

                const Scalar EK = qK[CIdx::E];
                qstar[CIdx::E] =
                    ( rhoK_dK * EK / rhoK +
                      ( S_star - uK ) * ( S_star * rhoK_dK + pK ) ) /
                    denom_star_safe;

                for ( std::size_t d = 0; d < Dim; ++d )
                {
                    const int idx = CIdx::rhou + d;
                    qstar[idx] = ( d == (std::size_t)dir ) ? rho_star * S_star
                                                           : qK[idx] * chi;
                }
            }

            const Scalar absS = Kokkos::fabs( S_star );
            for ( int m = 0; m < ncons; ++m )
            {
                F[m] = Scalar( 0.5 ) * ( ( FL[m] + FR[m] ) -
                                         ( phi * SR * ( qR[m] - qstarR[m] ) +
                                           phi * SL * ( qL[m] - qstarL[m] ) +
                                           absS * ( qstarR[m] - qstarL[m] ) ) );
            }
            return;
        }

        const bool left = S_star >= 0.0;
        const Scalar* qK = left ? qL : qR;
        const Scalar* FK = left ? FL : FR;
        const Scalar SK = left ? SL : SR;
        const Scalar rhoK_dK = left ? rhoL_dL : rhoR_dR;
        const Scalar rhoK = left ? rhoL : rhoR;
        const Scalar pK = left ? pL : pR;
        const Scalar uK = left ? uL : uR;
        for ( int m = 0; m < ncons; ++m )
            F[m] = FK[m];

        const Scalar denom_star = SK - S_star;
        const Scalar denom_star_safe =
            ( Kokkos::fabs( denom_star ) > 1.e-14 )
                ? denom_star
                : ( denom_star < 0.0 ? -1.e-14 : 1.e-14 );

        // Mass components: U* = UK (SK-uK)/(SK-S*),
        // F* = FK + SK (U* - UK).
        const Scalar rho_star = rhoK_dK / denom_star_safe;
        const auto mids = Model::massIndices();
        for ( int t = 0; t < Model::numMass(); ++t )
        {
            const int idx = mids[t];
            const Scalar U_star = qK[idx] * ( SK - uK ) / denom_star_safe;
            F[idx] = FK[idx] + SK * ( U_star - qK[idx] );
        }

        // Advected scalars declared by the model ride the same scaling.
        if constexpr ( requires {
                           Model::numAdvected();
                           Model::advectedIndices();
                       } )
        {
            const auto aids = Model::advectedIndices();
            for ( int t = 0; t < Model::numAdvected(); ++t )
            {
                const int idx = aids[t];
                const Scalar U_star = qK[idx] * ( SK - uK ) / denom_star_safe;
                F[idx] = FK[idx] + SK * ( U_star - qK[idx] );
            }
        }

        // Energy: rearranged so the nested division disappears,
        //   E* = [rhoK_dK EK/rhoK + (S*-uK)(S* rhoK_dK + pK)] / (SK - S*).
        // The naive form degenerates to 0*inf when SK ~ uK.
        const Scalar EK = qK[CIdx::E];
        const Scalar E_star = ( rhoK_dK * EK / rhoK +
                                ( S_star - uK ) * ( S_star * rhoK_dK + pK ) ) /
                              denom_star_safe;
        F[CIdx::E] = FK[CIdx::E] + SK * ( E_star - EK );

        // Momentum: normal velocity is S*, tangential velocities are uK,t.
        for ( std::size_t d = 0; d < Dim; ++d )
        {
            const int idx = CIdx::rhou + d;
            const Scalar vel_star =
                ( d == (std::size_t)dir ) ? S_star : qK[idx] / rhoK;
            F[idx] = FK[idx] + SK * ( rho_star * vel_star - qK[idx] );
        }
    }
};

} // namespace riemann
} // namespace heliosk

#endif // end HELIOSK_RIEMANN_HLLC_HPP

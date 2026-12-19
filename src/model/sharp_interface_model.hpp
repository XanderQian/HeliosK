//---------------------------------------------------------------------------//
/*! \file sharp_interface_model.hpp
    \brief Two separate Euler states and a signed-distance material interface.

    Positive phi denotes liquid. Both material states are retained, including
    ghost-fluid extensions, but the physical state is selected by the sign of
    phi. No density, pressure or EOS interpolation is performed. The final
    stored component is a derived geometric liquid area fraction, not a
    transported mixture variable.
*/
#ifndef HELIOSK_MODEL_SHARP_INTERFACE_MODEL_HPP
#define HELIOSK_MODEL_SHARP_INTERFACE_MODEL_HPP

#include "model/eos/stiffened_gas.hpp"
#include "model/euler_model.hpp"

namespace heliosk
{
namespace model
{

using SharpPhaseModel = EulerModel<eos::StiffenedGas>;

struct SharpInterfaceEOS
{
    struct Params
    {
        Scalar gamma = 1.4; // Legacy parser/disabled laser configuration.
        StiffenedMaterial liquid;
        StiffenedMaterial gas;
        Scalar surface_tension = 0.0;
        Scalar capillary_cfl = 0.5;
        int reinitialization_interval = 50;
        int reinitialization_steps = 4;
        Scalar reinitialization_cfl = 0.3;
    };

    static bool valid( const Params& p )
    {
        return Dim == 2 && eos::StiffenedGas::valid( p.liquid ) &&
               eos::StiffenedGas::valid( p.gas ) &&
               std::isfinite( p.surface_tension ) && p.surface_tension >= 0.0 &&
               std::isfinite( p.capillary_cfl ) && p.capillary_cfl > 0.0 &&
               p.capillary_cfl <= 1.0 && p.reinitialization_interval >= 0 &&
               p.reinitialization_steps >= 0 &&
               p.reinitialization_steps <= 20 &&
               std::isfinite( p.reinitialization_cfl ) &&
               p.reinitialization_cfl > 0.0 && p.reinitialization_cfl <= 0.5;
    }
};

class SharpInterfaceModel
{
  public:
    using Phase = SharpPhaseModel;
    using EOSType = SharpInterfaceEOS;
    using Params = EOSType::Params;
    static constexpr bool uses_euler_flux = true;
    static constexpr bool has_sharp_interface = true;
    static constexpr int phase_components = Dim + 2;

    struct ConservedIndex
    {
        enum
        {
            rho = 0,
            rhou = 1,
            E = Dim + 1,
            liquid = 0,
            gas = phase_components,
            phi = 2 * phase_components,
            alpha = phi + 1,
            ncons = alpha + 1
        };
    };
    struct PrimitiveIndex
    {
        enum
        {
            rho = 0,
            u = 1,
            p = Dim + 1,
            liquid = phase_components,
            gas = 2 * phase_components,
            liquid_mass_fraction = 3 * phase_components,
            phi = liquid_mass_fraction + 1,
            alpha = phi + 1,
            nprim = alpha + 1
        };
    };

    KOKKOS_INLINE_FUNCTION static constexpr int ncons() noexcept
    {
        return ConservedIndex::ncons;
    }
    KOKKOS_INLINE_FUNCTION static constexpr int nprim() noexcept
    {
        return PrimitiveIndex::nprim;
    }
    KOKKOS_INLINE_FUNCTION static Scalar getDensity( const Scalar* p )
    {
        return p[PrimitiveIndex::rho];
    }
    KOKKOS_INLINE_FUNCTION static constexpr int numMass() { return 2; }
    KOKKOS_INLINE_FUNCTION static constexpr Kokkos::Array<int, 2> massIndices()
    {
        return { ConservedIndex::liquid, ConservedIndex::gas };
    }
    KOKKOS_INLINE_FUNCTION static bool isNormalMomentum( int component,
                                                         int dir )
    {
        return component == ConservedIndex::liquid + 1 + dir ||
               component == ConservedIndex::gas + 1 + dir;
    }
    KOKKOS_INLINE_FUNCTION static void
    consToPrim( const Scalar* u, Scalar* p, const Params& params ) noexcept
    {
        SharpPhaseModel::consToPrim( u + ConservedIndex::liquid,
                                     p + PrimitiveIndex::liquid,
                                     params.liquid );
        SharpPhaseModel::consToPrim( u + ConservedIndex::gas,
                                     p + PrimitiveIndex::gas, params.gas );
        const bool liquid = u[ConservedIndex::phi] >= 0.0;
        const int selected =
            liquid ? PrimitiveIndex::liquid : PrimitiveIndex::gas;
        for ( int c = 0; c < phase_components; ++c )
            p[c] = p[selected + c];
        p[PrimitiveIndex::liquid_mass_fraction] = liquid ? 1.0 : 0.0;
        p[PrimitiveIndex::phi] = u[ConservedIndex::phi];
        p[PrimitiveIndex::alpha] = u[ConservedIndex::alpha];
    }
    KOKKOS_INLINE_FUNCTION static void
    primToCons( const Scalar* p, Scalar* u, const Params& params ) noexcept
    {
        const Scalar* liquid =
            p[PrimitiveIndex::liquid] > 0.0 ? p + PrimitiveIndex::liquid : p;
        const Scalar* gas =
            p[PrimitiveIndex::gas] > 0.0 ? p + PrimitiveIndex::gas : p;
        SharpPhaseModel::primToCons( liquid, u + ConservedIndex::liquid,
                                     params.liquid );
        SharpPhaseModel::primToCons( gas, u + ConservedIndex::gas, params.gas );
        u[ConservedIndex::phi] = p[PrimitiveIndex::phi];
        u[ConservedIndex::alpha] = p[PrimitiveIndex::alpha];
    }
    KOKKOS_INLINE_FUNCTION static void
    fluxFromPrim( const Scalar* p, int dir, Scalar* f,
                  const Params& params ) noexcept
    {
        SharpPhaseModel::fluxFromPrim( p + PrimitiveIndex::liquid, dir,
                                       f + ConservedIndex::liquid,
                                       params.liquid );
        SharpPhaseModel::fluxFromPrim( p + PrimitiveIndex::gas, dir,
                                       f + ConservedIndex::gas, params.gas );
        f[ConservedIndex::phi] = f[ConservedIndex::alpha] = 0.0;
    }
    KOKKOS_INLINE_FUNCTION static void
    fluxFromCons( const Scalar* u, int dir, Scalar* f,
                  const Params& params ) noexcept
    {
        Scalar p[PrimitiveIndex::nprim];
        consToPrim( u, p, params );
        fluxFromPrim( p, dir, f, params );
    }
    KOKKOS_INLINE_FUNCTION static Scalar
    soundSpeedSquared( const Scalar* p, const Params& params )
    {
        const auto material =
            p[PrimitiveIndex::phi] >= 0.0 ? params.liquid : params.gas;
        return eos::StiffenedGas::soundSpeedSquared(
            p[PrimitiveIndex::rho], p[PrimitiveIndex::p], material );
    }
    KOKKOS_INLINE_FUNCTION static bool validComposition( const Scalar* u )
    {
        return Kokkos::isfinite( u[ConservedIndex::phi] ) &&
               Kokkos::isfinite( u[ConservedIndex::alpha] ) &&
               u[ConservedIndex::alpha] >= -1.0e-12 &&
               u[ConservedIndex::alpha] <= 1.0 + 1.0e-12;
    }
    //! Both phase extensions must remain thermodynamically admissible during
    //! AMR interpolation, including the phase not selected at the cell center.
    KOKKOS_INLINE_FUNCTION static bool validPhaseStates( const Scalar* p )
    {
        for ( int offset : { PrimitiveIndex::liquid, PrimitiveIndex::gas } )
            if ( !Kokkos::isfinite( p[offset] ) || p[offset] <= 1.0e-13 ||
                 !Kokkos::isfinite( p[offset + Dim + 1] ) ||
                 p[offset + Dim + 1] <= 1.0e-13 )
                return false;
        return true;
    }
    static std::vector<std::string> primitiveVarNames()
    {
        return { "rho",
                 "u",
                 "v",
                 "p",
                 "liquid_rho",
                 "liquid_u",
                 "liquid_v",
                 "liquid_p",
                 "gas_rho",
                 "gas_u",
                 "gas_v",
                 "gas_p",
                 "liquid_mass_fraction",
                 "level_set",
                 "volume_fraction" };
    }
    static std::vector<std::string> conservativeVarNames()
    {
        return { "liquid_rho", "liquid_rhou",    "liquid_rhov", "liquid_E",
                 "gas_rho",    "gas_rhou",       "gas_rhov",    "gas_E",
                 "level_set",  "volume_fraction" };
    }
};

} // namespace model
} // namespace heliosk
#endif // end HELIOSK_MODEL_SHARP_INTERFACE_MODEL_HPP

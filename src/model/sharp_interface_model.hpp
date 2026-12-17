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

#include "model/euler_model.hpp"
#include "model/two_phase_model.hpp"

namespace heliosk
{
namespace model
{

struct SharpPhaseEOS
{
    using Params = StiffenedMaterial;
    KOKKOS_INLINE_FUNCTION static Scalar internalEnergy( Scalar, Scalar p,
                                                         const Params& m )
    {
        return ( p + m.gamma * m.pressure_offset ) / ( m.gamma - 1.0 );
    }
    KOKKOS_INLINE_FUNCTION static Scalar pressure( Scalar, Scalar rhoe,
                                                   const Params& m )
    {
        return ( m.gamma - 1.0 ) * rhoe - m.gamma * m.pressure_offset;
    }
    KOKKOS_INLINE_FUNCTION static Scalar
    soundSpeedSquared( Scalar rho, Scalar p, const Params& m )
    {
        return m.gamma * ( p + m.pressure_offset ) / rho;
    }
};

using SharpPhaseModel = EulerModel<SharpPhaseEOS>;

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
        TwoPhaseEOS::Params materials;
        materials.liquid = p.liquid;
        materials.gas = p.gas;
        materials.surface_tension = p.surface_tension;
        materials.capillary_cfl = p.capillary_cfl;
        return Dim == 2 && TwoPhaseEOS::valid( materials ) &&
               p.reinitialization_interval >= 0 &&
               p.reinitialization_steps >= 0 &&
               p.reinitialization_steps <= 20 &&
               std::isfinite( p.reinitialization_cfl ) &&
               p.reinitialization_cfl > 0.0 && p.reinitialization_cfl <= 0.5;
    }
};

class SharpInterfaceModel
    : public Model<SharpInterfaceModel, SharpInterfaceEOS::Params>
{
  public:
    using Phase = SharpPhaseModel;
    using EOSType = SharpInterfaceEOS;
    using Params = EOSType::Params;
    static constexpr bool uses_euler_flux = true;
    static constexpr bool has_sharp_interface = true;
    static constexpr int phase_components = Dim + 2;

    struct CIdx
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
    struct PIdx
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

    KOKKOS_INLINE_FUNCTION static constexpr int ncons_impl()
    {
        return CIdx::ncons;
    }
    KOKKOS_INLINE_FUNCTION static constexpr int nprim_impl()
    {
        return PIdx::nprim;
    }
    KOKKOS_INLINE_FUNCTION static Scalar getDensity( const Scalar* p )
    {
        return p[PIdx::rho];
    }
    KOKKOS_INLINE_FUNCTION static constexpr int numMass() { return 2; }
    KOKKOS_INLINE_FUNCTION static constexpr Kokkos::Array<int, 2> massIndices()
    {
        return { CIdx::liquid, CIdx::gas };
    }
    KOKKOS_INLINE_FUNCTION static bool isNormalMomentum( int component,
                                                         int dir )
    {
        return component == CIdx::liquid + 1 + dir ||
               component == CIdx::gas + 1 + dir;
    }
    KOKKOS_INLINE_FUNCTION static void
    consToPrim_impl( const Scalar* u, Scalar* p, const Params& params )
    {
        SharpPhaseModel::consToPrim( u + CIdx::liquid, p + PIdx::liquid,
                                     params.liquid );
        SharpPhaseModel::consToPrim( u + CIdx::gas, p + PIdx::gas, params.gas );
        const bool liquid = u[CIdx::phi] >= 0.0;
        const int selected = liquid ? PIdx::liquid : PIdx::gas;
        for ( int c = 0; c < phase_components; ++c )
            p[c] = p[selected + c];
        p[PIdx::liquid_mass_fraction] = liquid ? 1.0 : 0.0;
        p[PIdx::phi] = u[CIdx::phi];
        p[PIdx::alpha] = u[CIdx::alpha];
    }
    KOKKOS_INLINE_FUNCTION static void
    primToCons_impl( const Scalar* p, Scalar* u, const Params& params )
    {
        const Scalar* liquid = p[PIdx::liquid] > 0.0 ? p + PIdx::liquid : p;
        const Scalar* gas = p[PIdx::gas] > 0.0 ? p + PIdx::gas : p;
        SharpPhaseModel::primToCons( liquid, u + CIdx::liquid, params.liquid );
        SharpPhaseModel::primToCons( gas, u + CIdx::gas, params.gas );
        u[CIdx::phi] = p[PIdx::phi];
        u[CIdx::alpha] = p[PIdx::alpha];
    }
    KOKKOS_INLINE_FUNCTION static void fluxFromPrim_impl( const Scalar* p,
                                                          int dir, Scalar* f,
                                                          const Params& params )
    {
        SharpPhaseModel::fluxFromPrim( p + PIdx::liquid, dir, f + CIdx::liquid,
                                       params.liquid );
        SharpPhaseModel::fluxFromPrim( p + PIdx::gas, dir, f + CIdx::gas,
                                       params.gas );
        f[CIdx::phi] = f[CIdx::alpha] = 0.0;
    }
    KOKKOS_INLINE_FUNCTION static void fluxFromCons_impl( const Scalar* u,
                                                          int dir, Scalar* f,
                                                          const Params& params )
    {
        Scalar p[PIdx::nprim];
        consToPrim_impl( u, p, params );
        fluxFromPrim_impl( p, dir, f, params );
    }
    KOKKOS_INLINE_FUNCTION static Scalar
    soundSpeedSquared( const Scalar* p, const Params& params )
    {
        const auto material = p[PIdx::phi] >= 0.0 ? params.liquid : params.gas;
        return SharpPhaseEOS::soundSpeedSquared( p[PIdx::rho], p[PIdx::p],
                                                 material );
    }
    KOKKOS_INLINE_FUNCTION static bool validComposition( const Scalar* u )
    {
        return Kokkos::isfinite( u[CIdx::phi] ) &&
               Kokkos::isfinite( u[CIdx::alpha] ) &&
               u[CIdx::alpha] >= -1.0e-12 && u[CIdx::alpha] <= 1.0 + 1.0e-12;
    }
    //! Both phase extensions must remain thermodynamically admissible during
    //! AMR interpolation, including the phase not selected at the cell center.
    KOKKOS_INLINE_FUNCTION static bool validPhaseStates( const Scalar* p )
    {
        for ( int offset : { PIdx::liquid, PIdx::gas } )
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

//---------------------------------------------------------------------------//
/*! \file two_phase_model.hpp
    \brief Pressure-equilibrium two-material Euler flow with a conservative
    Level Set (regularized liquid indicator).

    Each material obeys p = (gamma-1) rho e - gamma p_inf. The phases share
    velocity and pressure, but have independent mass, EOS and optical data.
    There is no phase change or thermal-equilibrium assumption.
*/
#ifndef HELIOSK_MODEL_TWO_PHASE_MODEL_HPP
#define HELIOSK_MODEL_TWO_PHASE_MODEL_HPP

#include <cmath>
#include <string>
#include <vector>

#include "model/model.hpp"
#include "physics/ionization.hpp"
#include "physics/physical_constants.hpp"

namespace heliosk
{
namespace model
{

struct StiffenedMaterial
{
    Scalar gamma = 1.4;
    Scalar pressure_offset = 0.0;
    Scalar heat_capacity = 1.0;
    Scalar atomic_mass_A = 1.0;
    Scalar ionization_Z = 0.0;
    physics::IonizationModel ionization_model = physics::IonizationModel::Fixed;
    int atomic_number = 0;

    KOKKOS_INLINE_FUNCTION Scalar meanCharge( Scalar density,
                                              Scalar temperature ) const
    {
        if ( ionization_model == physics::IonizationModel::Neutral )
            return 0.0;
        if ( ionization_model == physics::IonizationModel::ThomasFermi )
            return physics::thomasFermiCharge( density, temperature,
                                               atomic_mass_A, atomic_number );
        return ionization_Z;
    }
};

struct TwoPhaseEOS
{
    struct Params
    {
        //! Retained for legacy input interfaces; not a mixture EOS parameter.
        Scalar gamma = 1.4;
        StiffenedMaterial liquid;
        StiffenedMaterial gas;
        Scalar interface_width = 0.01;
        Scalar compression_speed = 0.0;
        //! Constant interfacial tension (N/m for SI input); 2D support only.
        Scalar surface_tension = 0.0;
        //! Safety factor for explicitly integrated capillary waves.
        Scalar capillary_cfl = 0.25;
        //! Kapila pressure-equilibrium volume response instead of passive
        //! alpha.
        bool compressible_volume_fraction = false;
    };

    static bool valid( const Params& p ) noexcept
    {
        for ( const auto& m : { p.liquid, p.gas } )
        {
            if ( !std::isfinite( m.gamma ) || m.gamma <= 1.0 ||
                 !std::isfinite( m.pressure_offset ) ||
                 m.pressure_offset < 0.0 || !std::isfinite( m.heat_capacity ) ||
                 m.heat_capacity <= 0.0 || !std::isfinite( m.atomic_mass_A ) ||
                 m.atomic_mass_A <= 0.0 || !std::isfinite( m.ionization_Z ) ||
                 m.ionization_Z < 0.0 )
                return false;
            if ( m.ionization_model == physics::IonizationModel::ThomasFermi &&
                 ( m.atomic_number < 1 || m.atomic_number > 118 ) )
                return false;
        }
        if constexpr ( Dim != 2 )
            if ( p.surface_tension != 0.0 )
                return false;
        return std::isfinite( p.surface_tension ) && p.surface_tension >= 0.0 &&
               std::isfinite( p.capillary_cfl ) && p.capillary_cfl > 0.0 &&
               p.capillary_cfl <= 1.0 && std::isfinite( p.interface_width ) &&
               p.interface_width > 0.0 &&
               std::isfinite( p.compression_speed ) &&
               p.compression_speed >= 0.0;
    }

    KOKKOS_INLINE_FUNCTION static Scalar coefficient( Scalar alpha,
                                                      const Params& p )
    {
        return alpha / ( p.liquid.gamma - 1.0 ) +
               ( 1.0 - alpha ) / ( p.gas.gamma - 1.0 );
    }

    KOKKOS_INLINE_FUNCTION static Scalar offset( Scalar alpha, const Params& p )
    {
        return alpha * p.liquid.gamma * p.liquid.pressure_offset /
                   ( p.liquid.gamma - 1.0 ) +
               ( 1.0 - alpha ) * p.gas.gamma * p.gas.pressure_offset /
                   ( p.gas.gamma - 1.0 );
    }

    KOKKOS_INLINE_FUNCTION static Scalar
    internalEnergy( Scalar alpha, Scalar pressure, const Params& p )
    {
        return coefficient( alpha, p ) * pressure + offset( alpha, p );
    }

    //! With rho*e = A*p + B, the frozen mixture has gamma = 1 + 1/A
    //! and p_inf = B/(A+1). Use the pure-phase limit for roundoff at
    //! the endpoints, consistent with the bounded face fractions.
    KOKKOS_INLINE_FUNCTION static Scalar frozenPressureOffset( Scalar alpha,
                                                               const Params& p )
    {
        if ( alpha <= 0 )
            return p.gas.pressure_offset;
        if ( alpha >= 1 )
            return p.liquid.pressure_offset;
        return offset( alpha, p ) / ( 1.0 + coefficient( alpha, p ) );
    }

    //! Kapila uses the individual phase bulk moduli in Wood's relation.
    //! Only the frozen volume model admits tension on the mixture alone.
    KOKKOS_INLINE_FUNCTION static bool admissiblePressure( Scalar alpha,
                                                           Scalar pressure,
                                                           const Params& p,
                                                           Scalar minimum )
    {
        if ( !p.compressible_volume_fraction )
            pressure += frozenPressureOffset( alpha, p );
        return Kokkos::isfinite( pressure ) && pressure > minimum;
    }
};

class TwoPhaseModel : public Model<TwoPhaseModel, TwoPhaseEOS::Params>
{
  public:
    using EOSType = TwoPhaseEOS;
    using Params = TwoPhaseEOS::Params;
    static constexpr bool uses_euler_flux = true;
    static constexpr bool has_level_set = true;

    struct PIdx
    {
        enum
        {
            rho = 0,
            u = 1,
            p = Dim + 1,
            liquid_mass_fraction = Dim + 2,
            alpha = Dim + 3,
            nprim = Dim + 4
        };
    };
    struct CIdx
    {
        enum
        {
            rho = 0,
            rhou = 1,
            E = Dim + 1,
            liquid_mass = Dim + 2,
            alpha = Dim + 3,
            ncons = Dim + 4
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
        return { CIdx::rho, CIdx::liquid_mass };
    }
    KOKKOS_INLINE_FUNCTION static constexpr int numAdvected() { return 1; }
    KOKKOS_INLINE_FUNCTION static constexpr Kokkos::Array<int, 1>
    advectedIndices()
    {
        return { CIdx::alpha };
    }

    KOKKOS_INLINE_FUNCTION static void
    primToCons_impl( const Scalar* p, Scalar* u, const Params& params )
    {
        const Scalar rho = p[PIdx::rho];
        u[CIdx::rho] = rho;
        u[CIdx::liquid_mass] = rho * p[PIdx::liquid_mass_fraction];
        u[CIdx::alpha] = p[PIdx::alpha];
        Scalar kinetic = 0.0;
        for ( std::size_t d = 0; d < Dim; ++d )
        {
            const Scalar v = p[PIdx::u + d];
            u[CIdx::rhou + d] = rho * v;
            kinetic += 0.5 * rho * v * v;
        }
        u[CIdx::E] =
            EOSType::internalEnergy( p[PIdx::alpha], p[PIdx::p], params ) +
            kinetic;
    }

    KOKKOS_INLINE_FUNCTION static void
    consToPrim_impl( const Scalar* u, Scalar* p, const Params& params )
    {
        const Scalar rho = u[CIdx::rho];
        const Scalar alpha = u[CIdx::alpha];
        p[PIdx::rho] = rho;
        p[PIdx::alpha] = alpha;
        p[PIdx::liquid_mass_fraction] = u[CIdx::liquid_mass] / rho;
        Scalar kinetic = 0.0;
        for ( std::size_t d = 0; d < Dim; ++d )
        {
            p[PIdx::u + d] = u[CIdx::rhou + d] / rho;
            kinetic += 0.5 * u[CIdx::rhou + d] * p[PIdx::u + d];
        }
        p[PIdx::p] =
            ( u[CIdx::E] - kinetic - EOSType::offset( alpha, params ) ) /
            EOSType::coefficient( alpha, params );
    }

    KOKKOS_INLINE_FUNCTION static Scalar
    frozenSoundSpeedSquared( const Scalar* p, const Params& params )
    {
        const Scalar alpha = p[PIdx::alpha];
        const Scalar a = EOSType::coefficient( alpha, params );
        const Scalar shifted =
            p[PIdx::p] + EOSType::frozenPressureOffset( alpha, params );
        return ( a + 1.0 ) * shifted / ( a * p[PIdx::rho] );
    }

    //! Equilibrium acoustic speed (Wood) when phase volumes can respond to
    //! compression. Numerics enclose both this and the frozen-indicator speed.
    KOKKOS_INLINE_FUNCTION static Scalar
    soundSpeedSquared( const Scalar* p, const Params& params )
    {
        if ( !params.compressible_volume_fraction )
            return frozenSoundSpeedSquared( p, params );
        const Scalar alpha = p[PIdx::alpha];
        const Scalar liquid_bulk =
            params.liquid.gamma *
            ( p[PIdx::p] + params.liquid.pressure_offset );
        const Scalar gas_bulk =
            params.gas.gamma * ( p[PIdx::p] + params.gas.pressure_offset );
        return 1.0 / ( p[PIdx::rho] *
                       ( alpha / liquid_bulk + ( 1.0 - alpha ) / gas_bulk ) );
    }

    //! Coefficient alpha+K in dt(alpha)+div(alpha*u)=(alpha+K)*div(u).
    //! Evaluating this ratio directly avoids subtracting nearly equal alpha
    //! and -K for a stiff liquid mixed with a compressible ambient gas.
    KOKKOS_INLINE_FUNCTION static Scalar
    volumeDilatationCoefficient( Scalar alpha, Scalar pressure,
                                 const Params& params )
    {
        if ( !params.compressible_volume_fraction )
            return alpha;
        const Scalar liquid_bulk =
            params.liquid.gamma * ( pressure + params.liquid.pressure_offset );
        const Scalar gas_bulk =
            params.gas.gamma * ( pressure + params.gas.pressure_offset );
        return alpha * gas_bulk /
               ( alpha * gas_bulk + ( 1.0 - alpha ) * liquid_bulk );
    }

    KOKKOS_INLINE_FUNCTION static Scalar
    volumeDilatationCoefficient( const Scalar* u, const Params& params )
    {
        if ( !params.compressible_volume_fraction )
            return u[CIdx::alpha];
        Scalar p[PIdx::nprim];
        consToPrim_impl( u, p, params );
        return volumeDilatationCoefficient( p[PIdx::alpha], p[PIdx::p],
                                            params );
    }

    KOKKOS_INLINE_FUNCTION static void fluxFromPrim_impl( const Scalar* p,
                                                          int dir, Scalar* f,
                                                          const Params& params )
    {
        Scalar u[CIdx::ncons];
        primToCons_impl( p, u, params );
        const Scalar un = p[PIdx::u + dir];
        for ( int c = 0; c < CIdx::ncons; ++c )
            f[c] = u[c] * un;
        f[CIdx::rhou + dir] += p[PIdx::p];
        f[CIdx::E] += p[PIdx::p] * un;
    }

    KOKKOS_INLINE_FUNCTION static void fluxFromCons_impl( const Scalar* u,
                                                          int dir, Scalar* f,
                                                          const Params& params )
    {
        Scalar p[PIdx::nprim];
        consToPrim_impl( u, p, params );
        fluxFromPrim_impl( p, dir, f, params );
    }

    //! Phase-aware mean charge and electron-weighted temperature. The optional
    //! gas-only state is used for propagation outside an opaque liquid surface.
    KOKKOS_INLINE_FUNCTION static void
    electronState( const Scalar* u, const Scalar* p, const Params& params,
                   Scalar& ne, Scalar& te, Scalar& z,
                   bool include_liquid = true )
    {
        Scalar electron[2]{}, temperature[2]{};
        const Scalar alpha = p[PIdx::alpha];
        const Scalar masses[2] = { u[CIdx::liquid_mass],
                                   u[CIdx::rho] - u[CIdx::liquid_mass] };
        const Scalar fractions[2] = { alpha, 1.0 - alpha };
        Scalar charge = 0.0;
        for ( int phase = 0; phase < 2; ++phase )
        {
            if ( ( phase == 0 && !include_liquid ) || fractions[phase] <= 0.0 ||
                 masses[phase] <= 0.0 )
                continue;
            const auto m = phase == 0 ? params.liquid : params.gas;
            const Scalar density = masses[phase] / fractions[phase];
            temperature[phase] =
                ( p[PIdx::p] + m.pressure_offset ) /
                ( ( m.gamma - 1.0 ) * density * m.heat_capacity );
            const Scalar z_phase = m.meanCharge( density, temperature[phase] );
            electron[phase] = z_phase * masses[phase] /
                              ( m.atomic_mass_A * physics::atomic_mass );
            charge += z_phase * electron[phase];
        }
        ne = electron[0] + electron[1];
        te = ne > 0.0 ? ( electron[0] * temperature[0] +
                          electron[1] * temperature[1] ) /
                            ne
                      : 0.0;
        z = ne > 0.0 ? charge / ne : 0.0;
    }

    static constexpr Scalar mass_fraction_tolerance = 1.0e-10;
    static constexpr Scalar volume_fraction_tolerance = 1.0e-12;

    KOKKOS_INLINE_FUNCTION static bool validComposition( const Scalar* u )
    {
        const Scalar rho = u[CIdx::rho], mass = u[CIdx::liquid_mass];
        const Scalar alpha = u[CIdx::alpha];
        // Total and liquid mass are evolved conservatively as separate
        // components. Long double-precision integrations accumulate a tiny
        // difference in pure liquid; allow relative roundoff without clipping
        // either conserved quantity or accepting resolved negative phases.
        const Scalar mass_roundoff = mass_fraction_tolerance * rho;
        constexpr Scalar volume_roundoff = volume_fraction_tolerance;
        return Kokkos::isfinite( alpha ) && alpha >= -volume_roundoff &&
               alpha <= 1.0 + volume_roundoff && Kokkos::isfinite( mass ) &&
               mass >= -mass_roundoff && mass - rho <= mass_roundoff;
    }

    //! Summing the face contributions and subtracting liquid from total
    //! mass costs a few ulps. Keep a margin inside the cell tolerances.
    //! A marginal initial fraction may remain unchanged or move inward.
    KOKKOS_INLINE_FUNCTION static bool
    validFluxComposition( const Scalar* u, const Scalar* trial )
    {
        constexpr Scalar margin = 64 * Kokkos::epsilon_v<Scalar>;
        constexpr Scalar da = volume_fraction_tolerance - margin;
        const Scalar a = trial[CIdx::alpha];
        if ( ( a < -da && a < u[CIdx::alpha] ) ||
             ( a > 1 + da && a > u[CIdx::alpha] ) )
            return false;

        const Scalar rho = trial[CIdx::rho], mass = trial[CIdx::liquid_mass];
        const Scalar dm = ( mass_fraction_tolerance - margin ) * rho;
        if ( mass < -dm )
            return mass / rho >= u[CIdx::liquid_mass] / u[CIdx::rho];
        if ( mass - rho > dm )
            return ( mass - rho ) / rho <=
                   ( u[CIdx::liquid_mass] - u[CIdx::rho] ) / u[CIdx::rho];
        return true;
    }

    static std::vector<std::string> primitiveVarNames()
    {
        if constexpr ( Dim == 2 )
            return { "rho",      "u", "v", "p", "liquid_mass_fraction",
                     "level_set" };
        else
            return { "rho",      "u", "v", "w", "p", "liquid_mass_fraction",
                     "level_set" };
    }
    static std::vector<std::string> conservativeVarNames()
    {
        if constexpr ( Dim == 2 )
            return { "rho", "rhou", "rhov", "E", "liquid_mass", "level_set" };
        else
            return { "rho", "rhou",        "rhov",     "rhow",
                     "E",   "liquid_mass", "level_set" };
    }
};

} // namespace model
} // namespace heliosk

#endif // end HELIOSK_MODEL_TWO_PHASE_MODEL_HPP

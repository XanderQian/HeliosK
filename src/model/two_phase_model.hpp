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

#include "model/conservation_laws.hpp"
#include "model/eos/stiffened_gas.hpp"
#include "physics/physical_constants.hpp"

namespace heliosk
{
namespace model
{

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
        if ( !eos::StiffenedGas::valid( p.liquid ) ||
             !eos::StiffenedGas::valid( p.gas ) )
            return false;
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

class TwoPhaseModel
{
  public:
    using EOSType = TwoPhaseEOS;
    using Params = TwoPhaseEOS::Params;
    static constexpr bool uses_euler_flux = true;
    static constexpr bool has_level_set = true;

    struct PrimitiveIndex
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
    struct ConservedIndex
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
        return { ConservedIndex::rho, ConservedIndex::liquid_mass };
    }
    KOKKOS_INLINE_FUNCTION static constexpr int numAdvected() { return 1; }
    KOKKOS_INLINE_FUNCTION static constexpr Kokkos::Array<int, 1>
    advectedIndices()
    {
        return { ConservedIndex::alpha };
    }

    KOKKOS_INLINE_FUNCTION static void
    primToCons( const Scalar* p, Scalar* u, const Params& params ) noexcept
    {
        const Scalar rho = p[PrimitiveIndex::rho];
        u[ConservedIndex::rho] = rho;
        u[ConservedIndex::liquid_mass] =
            rho * p[PrimitiveIndex::liquid_mass_fraction];
        u[ConservedIndex::alpha] = p[PrimitiveIndex::alpha];
        Scalar kinetic = 0.0;
        for ( std::size_t d = 0; d < Dim; ++d )
        {
            const Scalar v = p[PrimitiveIndex::u + d];
            u[ConservedIndex::rhou + d] = rho * v;
            kinetic += 0.5 * rho * v * v;
        }
        u[ConservedIndex::E] =
            EOSType::internalEnergy( p[PrimitiveIndex::alpha],
                                     p[PrimitiveIndex::p], params ) +
            kinetic;
    }

    KOKKOS_INLINE_FUNCTION static void
    consToPrim( const Scalar* u, Scalar* p, const Params& params ) noexcept
    {
        const Scalar rho = u[ConservedIndex::rho];
        const Scalar alpha = u[ConservedIndex::alpha];
        p[PrimitiveIndex::rho] = rho;
        p[PrimitiveIndex::alpha] = alpha;
        p[PrimitiveIndex::liquid_mass_fraction] =
            u[ConservedIndex::liquid_mass] / rho;
        Scalar kinetic = 0.0;
        for ( std::size_t d = 0; d < Dim; ++d )
        {
            p[PrimitiveIndex::u + d] = u[ConservedIndex::rhou + d] / rho;
            kinetic +=
                0.5 * u[ConservedIndex::rhou + d] * p[PrimitiveIndex::u + d];
        }
        p[PrimitiveIndex::p] = ( u[ConservedIndex::E] - kinetic -
                                 EOSType::offset( alpha, params ) ) /
                               EOSType::coefficient( alpha, params );
    }

    KOKKOS_INLINE_FUNCTION static Scalar
    frozenSoundSpeedSquared( const Scalar* p, const Params& params )
    {
        const Scalar alpha = p[PrimitiveIndex::alpha];
        const Scalar a = EOSType::coefficient( alpha, params );
        const Scalar shifted = p[PrimitiveIndex::p] +
                               EOSType::frozenPressureOffset( alpha, params );
        return ( a + 1.0 ) * shifted / ( a * p[PrimitiveIndex::rho] );
    }

    //! Equilibrium acoustic speed (Wood) when phase volumes can respond to
    //! compression. Numerics enclose both this and the frozen-indicator speed.
    KOKKOS_INLINE_FUNCTION static Scalar
    soundSpeedSquared( const Scalar* p, const Params& params )
    {
        if ( !params.compressible_volume_fraction )
            return frozenSoundSpeedSquared( p, params );
        const Scalar alpha = p[PrimitiveIndex::alpha];
        const Scalar liquid_bulk =
            params.liquid.gamma *
            ( p[PrimitiveIndex::p] + params.liquid.pressure_offset );
        const Scalar gas_bulk =
            params.gas.gamma *
            ( p[PrimitiveIndex::p] + params.gas.pressure_offset );
        return 1.0 / ( p[PrimitiveIndex::rho] *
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
            return u[ConservedIndex::alpha];
        Scalar p[PrimitiveIndex::nprim];
        consToPrim( u, p, params );
        return volumeDilatationCoefficient( p[PrimitiveIndex::alpha],
                                            p[PrimitiveIndex::p], params );
    }

    KOKKOS_INLINE_FUNCTION static void
    fluxFromPrim( const Scalar* p, int dir, Scalar* f,
                  const Params& params ) noexcept
    {
        Scalar u[ConservedIndex::ncons];
        primToCons( p, u, params );
        const Scalar un = p[PrimitiveIndex::u + dir];
        const Scalar pressure = p[PrimitiveIndex::p];
        for ( int c = 0; c < ConservedIndex::ncons; ++c )
            f[c] = u[c] * un;
        f[ConservedIndex::rhou + dir] += pressure;
        f[ConservedIndex::E] += pressure * un;
    }

    KOKKOS_INLINE_FUNCTION static void
    fluxFromCons( const Scalar* u, int dir, Scalar* f,
                  const Params& params ) noexcept
    {
        Scalar p[PrimitiveIndex::nprim];
        consToPrim( u, p, params );
        fluxFromPrim( p, dir, f, params );
    }

    //! Phase-aware mean charge and electron-weighted temperature. The optional
    //! gas-only state is used for propagation outside an opaque liquid surface.
    KOKKOS_INLINE_FUNCTION static void
    electronState( const Scalar* u, const Scalar* p, const Params& params,
                   Scalar& ne, Scalar& te, Scalar& z,
                   bool include_liquid = true )
    {
        Scalar electron[2]{}, temperature[2]{};
        const Scalar alpha = p[PrimitiveIndex::alpha];
        const Scalar masses[2] = { u[ConservedIndex::liquid_mass],
                                   u[ConservedIndex::rho] -
                                       u[ConservedIndex::liquid_mass] };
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
                ( p[PrimitiveIndex::p] + m.pressure_offset ) /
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
        const Scalar rho = u[ConservedIndex::rho],
                     mass = u[ConservedIndex::liquid_mass];
        const Scalar alpha = u[ConservedIndex::alpha];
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
        const Scalar a = trial[ConservedIndex::alpha];
        if ( ( a < -da && a < u[ConservedIndex::alpha] ) ||
             ( a > 1 + da && a > u[ConservedIndex::alpha] ) )
            return false;

        const Scalar rho = trial[ConservedIndex::rho],
                     mass = trial[ConservedIndex::liquid_mass];
        const Scalar dm = ( mass_fraction_tolerance - margin ) * rho;
        if ( mass < -dm )
            return mass / rho >=
                   u[ConservedIndex::liquid_mass] / u[ConservedIndex::rho];
        if ( mass - rho > dm )
            return ( mass - rho ) / rho <=
                   ( u[ConservedIndex::liquid_mass] - u[ConservedIndex::rho] ) /
                       u[ConservedIndex::rho];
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

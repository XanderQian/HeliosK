//---------------------------------------------------------------------------//
/*!
  \file feos.hpp
  \brief Equilibrium tin EOS with the Frankfurt FEOS Maxwell construction.

  All quantities are SI. The Euler interface uses internal energy per volume
  (rho e), while the temperature-indexed table stores specific energy (J/kg).
  Interpolate pressure in density, but extensive quantities per mass in
  specific volume so the Maxwell lever rule survives interpolation. The same
  temperature segments, split at saturation, serve both lookup directions.
*/
#ifndef HELIOSK_MODEL_EOS_FEOS_HPP
#define HELIOSK_MODEL_EOS_FEOS_HPP

#include <Kokkos_Core.hpp>
#include <limits>
#include <string>

#include "model/conservation_laws.hpp"

namespace heliosk
{
namespace model
{
namespace eos
{

struct Feos
{
    //! Immutable host/device copies retained until Kokkos finalization.
    struct Params
    {
        const Scalar* host = nullptr;
        const Scalar* device = nullptr;
        int nr = 0, nt = 0;

        KOKKOS_INLINE_FUNCTION const Scalar* data() const
        {
            KOKKOS_IF_ON_DEVICE( ( return device; ) )
            KOKKOS_IF_ON_HOST( ( return host; ) )
        }
        KOKKOS_INLINE_FUNCTION const Scalar* density() const
        {
            return data() + 3;
        }
        KOKKOS_INLINE_FUNCTION const Scalar* temperature() const
        {
            return density() + nr;
        }
        KOKKOS_INLINE_FUNCTION const Scalar* liquid() const
        {
            return temperature() + nt;
        }
        KOKKOS_INLINE_FUNCTION const Scalar* vapor() const
        {
            return liquid() + nt;
        }
        KOKKOS_INLINE_FUNCTION const Scalar* states() const
        {
            return vapor() + nt;
        }
    };

    //! Read and validate the table before entering any device kernel.
    static Params load( const std::string& path );
    //! The serialized thermodynamic data exclude the derived edge states.
    static constexpr std::size_t tableEntries( std::size_t nr, std::size_t nt )
    {
        return 3 + nr + 3 * nt + nr * nt * Count;
    }
    KOKKOS_INLINE_FUNCTION static bool valid( const Params& p )
    {
        return p.host && p.device && p.nr >= 2 && p.nt >= 2;
    }

    KOKKOS_INLINE_FUNCTION static Scalar minimumTemperature( const Params& p )
    {
        return p.temperature()[0];
    }
    KOKKOS_INLINE_FUNCTION static Scalar maximumTemperature( const Params& p )
    {
        return p.temperature()[p.nt - 1];
    }
    KOKKOS_INLINE_FUNCTION static Scalar criticalTemperature( const Params& p )
    {
        return p.data()[0];
    }
    KOKKOS_INLINE_FUNCTION static Scalar criticalDensity( const Params& p )
    {
        return p.data()[1];
    }
    KOKKOS_INLINE_FUNCTION static Scalar criticalPressure( const Params& p )
    {
        return p.data()[2];
    }

  private:
    enum Quantity
    {
        Pressure,
        Energy,
        SoundSpeed,
        Charge,
        HeatCapacity,
        Count,
        Temperature
    };

    //! Weight of the upper knot. Off-table diagnostics use the nearest edge.
    KOKKOS_INLINE_FUNCTION static Scalar weight( Scalar x, Scalar lo,
                                                 Scalar hi )
    {
        return Kokkos::clamp( ( x - lo ) / ( hi - lo ), 0., 1. );
    }
    KOKKOS_INLINE_FUNCTION static Scalar mix( Scalar lo, Scalar hi, Scalar f )
    {
        return f == 1 ? hi : lo + f * ( hi - lo );
    }

    KOKKOS_INLINE_FUNCTION static int interval( const Scalar* axis, int n,
                                                Scalar x )
    {
        int lo = 0, hi = n - 1;
        while ( hi - lo > 1 )
        {
            const int mid = ( lo + hi ) / 2;
            if ( x < axis[mid] )
                hi = mid;
            else
                lo = mid;
        }
        return lo;
    }

    //! Property and its partial derivative with respect to density.
    struct Sample
    {
        Scalar value;
        Scalar slope;
    };

    //! Interpolate two neighbouring density knots, inserting the saturated
    //! state when the interval straddles either phase boundary.
    struct Isochore
    {
        const Params& p;
        Scalar rho, a, b;
        const Scalar* low;
        const Scalar* high;

        KOKKOS_INLINE_FUNCTION Isochore( Scalar density, const Params& table )
            : p( table )
            , rho( Kokkos::clamp( density, p.density()[0],
                                  p.density()[p.nr - 1] ) )
        {
            const int i = interval( p.density(), p.nr, rho );
            a = p.density()[i];
            b = p.density()[i + 1];
            low = p.states() + i * p.nt * Count;
            high = low + p.nt * Count;
        }

        KOKKOS_INLINE_FUNCTION Sample mixture( int j, Scalar density,
                                               Quantity q ) const
        {
            const Scalar* line = p.states() + ( p.nr * p.nt + j ) * Count;
            if ( q == Pressure )
                return { line[0], 0 };
            const int k = q == Energy ? 1 : 3;
            const Scalar latent = line[k + 1] / density;
            return { line[k] + latent, -latent / density };
        }

        KOKKOS_INLINE_FUNCTION Sample sample( int j, Quantity q ) const
        {
            if ( q == Temperature )
                return { p.temperature()[j], 0 };
            const int k = Count * j + q;
            Scalar left = a, right = b, x = low[k], y = high[k];
            if ( p.temperature()[j] < criticalTemperature( p ) )
            {
                const Scalar liquid = p.liquid()[j], vapor = p.vapor()[j];
                if ( rho >= vapor && rho <= liquid )
                    return mixture( j, rho, q );
                if ( rho < vapor && right > vapor )
                {
                    right = vapor;
                    y = mixture( j, vapor, q ).value;
                }
                else if ( rho > liquid && left < liquid )
                {
                    left = liquid;
                    x = mixture( j, liquid, q ).value;
                }
            }
            const Scalar fraction = weight( rho, left, right );
            const Scalar slope = ( y - x ) / ( right - left );
            if ( q == Pressure )
                return { mix( x, y, fraction ), slope };
            return { mix( x, y, fraction * ( right / rho ) ),
                     slope * ( left / rho ) * ( right / rho ) };
        }
    };

    //! Two monotone isochoric knots. Their temperatures may move with rho
    //! if the phase boundary falls between two tabulated isotherms.
    struct Segment
    {
        Sample low, high;

        KOKKOS_INLINE_FUNCTION Scalar at( Scalar f ) const
        {
            return mix( low.value, high.value, f );
        }
    };

    struct PhaseInterval
    {
        const Isochore& curve;
        int j;
        int critical = 0;
        Scalar crossing = 0;
        Scalar crossing_slope = 0;
        int side = 0;

        KOKKOS_INLINE_FUNCTION Segment bounds( Quantity q ) const
        {
            const auto& p = curve.p;
            auto low = curve.sample( j, q );
            auto high = curve.sample( j + 1, q );
            if ( critical )
            {
                // Insert the critical point on the pressure isotherm
                // between the two nearest single-phase knots.
                const auto* t = p.temperature();
                const Scalar f =
                    weight( criticalTemperature( p ), t[j], t[j + 1] );
                Sample point{ mix( low.value, high.value, f ),
                              mix( low.slope, high.slope, f ) };
                if ( q == Pressure )
                {
                    const auto* edges =
                        p.states() + ( p.nr + 1 ) * p.nt * Count;
                    if ( curve.rho >= edges[0] && curve.rho <= edges[1] )
                    {
                        const Scalar dr = curve.rho - criticalDensity( p );
                        point.slope = edges[dr < 0 ? 2 : 3];
                        point.value = criticalPressure( p ) + dr * point.slope;
                    }
                }
                if ( critical < 0 )
                    high = point;
                else
                    low = point;
            }
            if ( side )
            {
                // Extend the upper isotherm's Maxwell line to this density
                // to evaluate its limiting value at the crossing.
                const auto end = q == Temperature
                                     ? high
                                     : curve.mixture( j + 1, curve.rho, q );
                // Keep the *whole* Maxwell segment inside the dome. Splitting
                // it numerically would lose the exact pressure plateau and
                // cancel two large slope terms in the cold acoustic limit.
                if ( side < 0 )
                    high = end;
                else
                    low = { mix( low.value, end.value, crossing ),
                            mix( low.slope, end.slope, crossing ) +
                                crossing_slope * ( end.value - low.value ) };
            }
            return { low, high };
        }

        // Test the same moving knots for ordinary lookups and the
        // coupled energy-temperature balance.
        template <class Reached>
        KOKKOS_INLINE_FUNCTION PhaseInterval( const Isochore& isochore,
                                              int index, Reached reached )
            : curve( isochore )
            , j( index )
        {
            const auto& p = curve.p;
            const auto* t = p.temperature();
            const Scalar tc = criticalTemperature( p );
            if ( t[j] >= tc )
                return;
            if ( t[j + 1] > tc )
            {
                critical = -1;
                if ( reached( *this, 1. ) )
                {
                    critical = 1;
                    return;
                }
            }
            if ( curve.rho < p.vapor()[j] || curve.rho > p.liquid()[j] )
                return;
            const auto* boundary =
                curve.rho < criticalDensity( p ) ? p.vapor() : p.liquid();
            if ( ( curve.rho - boundary[j] ) *
                     ( curve.rho - boundary[j + 1] ) >=
                 0 )
                return;
            crossing_slope = 1 / ( boundary[j + 1] - boundary[j] );
            crossing = ( curve.rho - boundary[j] ) * crossing_slope;
            side = -1;
            if ( reached( *this, crossing ) )
                side = 1;
        }
    };

    //! Euler acoustic derivative along de = P drho / rho^2. Differentiate
    //! the actual interpolation, including the moving saturation knots.
    KOKKOS_INLINE_FUNCTION static Scalar
    lookup( Scalar rho, Scalar x, const Params& p, Quantity from, Quantity to )
    {
        const Isochore curve( rho, p );
        int lo = 0, hi = p.nt - 1;
        while ( hi - lo > 1 )
        {
            const int mid = ( lo + hi ) / 2;
            // Forming rho*e and dividing by rho can move an exact knot
            // a few ulps below itself, depending on the energy datum.
            // Keep the same one-sided derivative as a direct T lookup.
            const Scalar knot = curve.sample( mid, from ).value;
            if ( from == Energy && x < knot &&
                 knot - x <= 8 * std::numeric_limits<Scalar>::epsilon() * knot )
                x = knot;
            if ( x < knot )
                hi = mid;
            else
                lo = mid;
        }
        const PhaseInterval phase(
            curve, lo, [=]( const PhaseInterval& interval, Scalar f )
            { return x >= interval.bounds( from ).at( f ); } );
        const auto axis = phase.bounds( from );
        const Scalar f = weight( x, axis.low.value, axis.high.value );
        if ( to == SoundSpeed || to == HeatCapacity )
        {
            const auto energy = phase.bounds( Energy );
            const Scalar de = energy.high.value - energy.low.value;
            if ( to == HeatCapacity )
                return de / ( axis.high.value - axis.low.value );
            const auto pressure =
                from == Pressure ? axis : phase.bounds( Pressure );
            const Scalar pr = mix( pressure.low.value, pressure.high.value, f );
            const Scalar dp = mix( pressure.low.slope, pressure.high.slope, f );
            const Scalar er = mix( energy.low.slope, energy.high.slope, f );
            return dp + ( pressure.high.value - pressure.low.value ) / de *
                            ( pr / ( curve.rho * curve.rho ) - er );
        }
        return phase.bounds( to ).at( f );
    }

  public:
    //! Strict conservation-law admissibility. No extrapolation or repair.
    KOKKOS_INLINE_FUNCTION static bool inRange( Scalar rho, Scalar rho_e,
                                                const Params& p )
    {
        if ( !valid( p ) ||
             !( rho >= p.density()[0] && rho <= p.density()[p.nr - 1] ) )
            return false;
        const Isochore curve( rho, p );
        return rho_e >= rho * curve.sample( 0, Energy ).value &&
               rho_e <= rho * curve.sample( p.nt - 1, Energy ).value;
    }

    KOKKOS_INLINE_FUNCTION static Scalar temperature( Scalar rho, Scalar rho_e,
                                                      const Params& p )
    {
        return lookup( rho, rho_e / rho, p, Energy, Temperature );
    }

    /*!
      \brief Invert the equilibrium energy with a linear radiation response.

      Solve rho e(T) + tangent (T - temperature) = initial + gain.
      Both energies are per volume, and tangent is in J/(m^3 K). The
      equilibrium isochore remains piecewise linear and monotone under
      this shift, including across a moving saturation boundary. Return
      NaN if the table does not bracket the root.
    */
    KOKKOS_INLINE_FUNCTION static Scalar
    exchangeTemperature( Scalar rho, Scalar initial, Scalar gain,
                         Scalar temperature, Scalar tangent, const Params& p )
    {
        constexpr Scalar invalid = std::numeric_limits<Scalar>::quiet_NaN();
        if ( !valid( p ) ||
             !( rho >= p.density()[0] && rho <= p.density()[p.nr - 1] ) ||
             !Kokkos::isfinite( initial ) || !Kokkos::isfinite( gain ) ||
             !Kokkos::isfinite( temperature ) || !Kokkos::isfinite( tangent ) ||
             tangent < 0 )
            return invalid;

        // Subtract the initial energy before adding the exchange so that
        // a large energy datum does not swallow a small source. Scale the
        // response before multiplying by the temperature difference.
        const Scalar scale = 1 / Kokkos::max( 1., tangent );
        const Scalar slope = Kokkos::min( 1., tangent );
        const auto residual = [=]( Scalar e, Scalar t )
        {
            const Scalar stored = rho * e;
            const Scalar change = stored == initial ? 0. : stored - initial;
            return scale * ( change - gain ) + slope * ( t - temperature );
        };
        const Isochore curve( rho, p );
        int lo = 0, hi = p.nt - 1;
        while ( hi - lo > 1 )
        {
            const int mid = ( lo + hi ) / 2;
            if ( residual( curve.sample( mid, Energy ).value,
                           p.temperature()[mid] ) > 0 )
                hi = mid;
            else
                lo = mid;
        }
        const PhaseInterval phase(
            curve, lo,
            [=]( const PhaseInterval& interval, Scalar f )
            {
                return residual( interval.bounds( Energy ).at( f ),
                                 interval.bounds( Temperature ).at( f ) ) <= 0;
            } );
        const auto e = phase.bounds( Energy ), t = phase.bounds( Temperature );
        const Scalar low = residual( e.low.value, t.low.value );
        const Scalar high = residual( e.high.value, t.high.value );
        if ( !( low <= 0 && high >= 0 ) )
            return invalid;
        return low == 0 ? t.low.value : t.at( weight( 0., low, high ) );
    }

    KOKKOS_INLINE_FUNCTION static Scalar pressure( Scalar rho, Scalar rho_e,
                                                   const Params& p )
    {
        return lookup( rho, rho_e / rho, p, Energy, Pressure );
    }

    KOKKOS_INLINE_FUNCTION static Scalar
    internalEnergy( Scalar rho, Scalar pressure, const Params& p )
    {
        return rho * lookup( rho, pressure, p, Pressure, Energy );
    }

    KOKKOS_INLINE_FUNCTION static Scalar
    soundSpeedSquared( Scalar rho, Scalar pressure, const Params& p )
    {
        return lookup( rho, pressure, p, Pressure, SoundSpeed );
    }

    KOKKOS_INLINE_FUNCTION static Scalar
    pressureAtTemperature( Scalar rho, Scalar t, const Params& p )
    {
        return lookup( rho, t, p, Temperature, Pressure );
    }

    KOKKOS_INLINE_FUNCTION static Scalar specificEnergy( Scalar rho, Scalar t,
                                                         const Params& p )
    {
        return lookup( rho, t, p, Temperature, Energy );
    }

    KOKKOS_INLINE_FUNCTION static Scalar
    soundSpeedSquaredAtTemperature( Scalar rho, Scalar t, const Params& p )
    {
        return lookup( rho, t, p, Temperature, SoundSpeed );
    }

    //! For a Maxwell mixture this is an effective mass-weighted charge.
    KOKKOS_INLINE_FUNCTION static Scalar meanCharge( Scalar rho, Scalar t,
                                                     const Params& p )
    {
        return lookup( rho, t, p, Temperature, Charge );
    }

    //! Right derivative of the piecewise linear caloric relation in J/kg/K.
    KOKKOS_INLINE_FUNCTION static Scalar heatCapacity( Scalar rho, Scalar t,
                                                       const Params& p )
    {
        return lookup( rho, t, p, Temperature, HeatCapacity );
    }

    //! Vapor mass fraction below Tc. No distinct vapor phase above Tc.
    KOKKOS_INLINE_FUNCTION static Scalar vaporFraction( Scalar rho, Scalar t,
                                                        const Params& p )
    {
        if ( t >= criticalTemperature( p ) )
            return 0;
        const auto* axis = p.temperature();
        const int j = interval( axis, p.nt, t );
        const Scalar f = weight(
            t, axis[j], Kokkos::min( axis[j + 1], criticalTemperature( p ) ) );
        const Scalar liquid = mix( p.liquid()[j], p.liquid()[j + 1], f );
        const Scalar vapor = mix( p.vapor()[j], p.vapor()[j + 1], f );
        if ( rho >= liquid )
            return 0;
        if ( rho <= vapor )
            return 1;
        return ( liquid - rho ) / ( liquid - vapor ) * ( vapor / rho );
    }
};

} // namespace eos
} // namespace model
} // namespace heliosk

#endif // end HELIOSK_MODEL_EOS_FEOS_HPP

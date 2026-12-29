//---------------------------------------------------------------------------//
/*!
  \file opacity.hpp
  \brief Spectral mass opacities and group-integrated blackbody emission.
*/
#ifndef HELIOSK_RADIATION_OPACITY_HPP
#define HELIOSK_RADIATION_OPACITY_HPP

#include <string>

#include <Kokkos_Core.hpp>

#include "math/precision.hpp"
#include "physics/physical_constants.hpp"

namespace heliosk
{
namespace radiation
{
inline constexpr Scalar radiation_constant = 7.56573325028e-16; //!< J m^-3 K^-4
inline constexpr Scalar kelvin_per_ev =
    physics::elementary_charge / physics::boltzmann;

struct Opacity
{
    Scalar absorption, emission, rosseland; //!< Mass opacities [m^2/kg].
};

//---------------------------------------------------------------------------//
struct Planck
{
    Scalar energy;     //!< Equilibrium group energy density [J/m^3].
    Scalar derivative; //!< Its temperature derivative [J/(m^3 K)].

    static constexpr Scalar normalization =
        15 / ( physics::pi * physics::pi * physics::pi * physics::pi );

    //! Normalized integral from 0 to x, for x < 1. Bernoulli expansion.
    KOKKOS_INLINE_FUNCTION static Scalar low( Scalar x )
    {
        const Scalar y = x * x;
        Scalar p = -3617.0 / ( 510.0 * 20922789888000.0 * 19 );
        p = 7.0 / ( 6.0 * 87178291200.0 * 17 ) + y * p;
        p = -691.0 / ( 2730.0 * 479001600.0 * 15 ) + y * p;
        p = 1.0 / 622702080.0 + y * p;
        p = -1.0 / 13305600.0 + y * p;
        p = 1.0 / 272160.0 + y * p;
        p = -1.0 / 5040.0 + y * p;
        p = 1.0 / 60.0 + y * p;
        return normalization * x * y * ( 1.0 / 3 - x / 8 + y * p );
    }

    //! Integral from x >= 1 to infinity. Integrate each x^3 exp(-n x)
    //! analytically, retaining small Wien tails even if 1 - b(x) rounds to 0.
    KOKKOS_INLINE_FUNCTION static Scalar high( Scalar x )
    {
        if ( x > 745 )
            return 0;
        const Scalar q = Kokkos::exp( -x );
        Scalar sum = 0, power = q;
        for ( int n = 1; n <= 40; ++n )
        {
            const Scalar r = 1.0 / n;
            const Scalar term =
                power * r *
                ( x * ( x * ( x + 3 * r ) + 6 * r * r ) + 6 * r * r * r );
            sum += term;
            if ( term <= 1.e-16 * sum )
                break;
            power *= q;
        }
        return normalization * sum;
    }

    //! x b'(x), including the Rayleigh-Jeans and Wien endpoints.
    KOKKOS_INLINE_FUNCTION static Scalar slope( Scalar x )
    {
        if ( x <= 0 || x > 745 )
            return 0;
        return normalization * x * x * x * x * Kokkos::exp( -x ) /
               ( -Kokkos::expm1( -x ) );
    }

    //! Dimensionless edges are photon energies divided by kT.
    KOKKOS_INLINE_FUNCTION static Planck integrate( Scalar t, Scalar lo,
                                                    Scalar hi )
    {
        const Scalar fraction = lo >= 1  ? high( lo ) - high( hi )
                                : hi < 1 ? low( hi ) - low( lo )
                                         : 1 - low( lo ) - high( hi );
        const Scalar scale = radiation_constant * t * t * t;
        return { scale * t * Kokkos::max( 0., fraction ),
                 scale * Kokkos::max( 0., 4 * fraction + slope( lo ) -
                                              slope( hi ) ) };
    }
};

//---------------------------------------------------------------------------//
/*!
  \brief SN8LTE01 or arbitrary-band SNMGFLD1 table (or constant gray opacity).

  The CULPPAMR3D tin.py files store natural logarithms of the mass opacities
  on a uniform log-temperature, log-density mesh. Values outside the table
  use the nearest endpoint. The last band also contains all higher energies.
*/
class OpacityTable
{
  public:
    explicit OpacityTable( Scalar gray_opacity = 100 );
    explicit OpacityTable( const std::string& path );

    KOKKOS_INLINE_FUNCTION int groups() const
    {
        return _values.data() ? _values.extent_int( 3 ) : 1;
    }

    KOKKOS_INLINE_FUNCTION Planck planck( int group, Scalar temperature ) const
    {
        const Scalar inv_t = kelvin_per_ev / temperature;
        const Scalar lo = group == 0 ? 0 : _edges( group ) * inv_t;
        const Scalar hi =
            group + 1 == groups() ? 1.e300 : _edges( group + 1 ) * inv_t;
        return Planck::integrate( temperature, lo, hi );
    }

    KOKKOS_INLINE_FUNCTION Opacity at( int group, Scalar rho,
                                       Scalar temperature ) const
    {
        if ( !_values.data() )
            return { _gray, _gray, _gray };
        const int nt = _values.extent_int( 0 ), nr = _values.extent_int( 1 );
        const Scalar tx =
            Kokkos::clamp( _t_scale * Kokkos::log( temperature / _t_min ), 0.,
                           Scalar( nt - 1 ) );
        const Scalar ry = Kokkos::clamp(
            _rho_scale * Kokkos::log( rho / _rho_min ), 0., Scalar( nr - 1 ) );
        const int i = Kokkos::min( int( tx ), nt - 2 );
        const int j = Kokkos::min( int( ry ), nr - 2 );
        const Scalar x = tx - i, y = ry - j;
        Scalar k[3];
        const int means = _values.extent_int( 2 );
        for ( int m = 0; m < means; ++m )
            k[m] = Kokkos::exp(
                ( 1 - x ) * ( ( 1 - y ) * _values( i, j, m, group ) +
                              y * _values( i, j + 1, m, group ) ) +
                x * ( ( 1 - y ) * _values( i + 1, j, m, group ) +
                      y * _values( i + 1, j + 1, m, group ) ) );
        return { k[0], k[means - 2], k[means - 1] };
    }

  private:
    Scalar _gray = 0;
    Scalar _t_min = 0, _t_scale = 0, _rho_min = 0, _rho_scale = 0;
    Kokkos::View<Scalar*> _edges;
    Kokkos::View<Scalar****, Kokkos::LayoutRight> _values;
};

} // namespace radiation
} // namespace heliosk

#endif // end HELIOSK_RADIATION_OPACITY_HPP

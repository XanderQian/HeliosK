//---------------------------------------------------------------------------//
/*!
  \file helmholtz.hpp
  \brief Finite-analytic s and p waves in a stratified passive plasma.
*/
#ifndef HELIOSK_LASER_HELMHOLTZ_HPP
#define HELIOSK_LASER_HELMHOLTZ_HPP

#include "math/precision.hpp"
#include <Kokkos_Complex.hpp>
#include <Kokkos_Core.hpp>

namespace heliosk
{
namespace laser
{
//---------------------------------------------------------------------------//
using Complex = Kokkos::complex<Scalar>;

//! Relative permittivity for exp(-i omega t).
KOKKOS_INLINE_FUNCTION Complex drudePermittivity( Scalar ne_nc,
                                                  Scalar nu_omega )
{
    return 1.0 - ne_nc / Complex( 1.0, nu_omega );
}

struct OpticalLayer
{
    Complex epsilon;
    Scalar thickness; //!< Vacuum phase thickness, omega dz / c.
};

struct WavePower
{
    Scalar reflected = 0;
    Scalar transmitted = 0;
    Scalar absorbed = 0;
    Scalar reflected_p_fraction = 0;
    Scalar transmitted_p_fraction = 0;
};

namespace wave
{
//! Tangential (E,H) for s, (H,-E) for p. Re(f conj(g)) is proportional to
//! the normal Poynting flux for either choice. Both fields are continuous.
struct Fields
{
    Complex f, g;
    Scalar log_scale = 0;

    //! Transfer right to left. Extract exp(Im(delta)) before taking the
    //! complex sine or cosine, even for a layer thousands of skins thick.
    KOKKOS_INLINE_FUNCTION void propagate( const OpticalLayer& layer, Complex q,
                                           bool p, Scalar alpha2 )
    {
        const Complex delta = q * layer.thickness;
        const Scalar a = 0.5 * Kokkos::expm1( -2 * delta.imag() );
        const Scalar c = Kokkos::cos( delta.real() );
        const Scalar s = Kokkos::sin( delta.real() );
        const Complex cosine( ( 1 + a ) * c, a * s );
        const Complex sine( -a * c, -( 1 + a ) * s ); // scaled -i sin(delta)
        const Complex sinc =
            q == 0.0 ? Complex( 0, -layer.thickness ) : sine / q;
        Complex fg = sinc;
        Complex gf = sine * q;
        if ( p )
        {
            fg *= layer.epsilon;
            // q^2 / epsilon = 1 at normal incidence, including the ENZ limit.
            if ( alpha2 == 0 )
                gf = sinc;
            else if ( layer.epsilon == 0.0 && layer.thickness > 0 )
            {
                // Singular, lossless epsilon=0 at oblique incidence is an
                // impenetrable p barrier. No flux reaches the layers behind it.
                f = 0.0;
                g = 1.0;
                log_scale += 1024;
                return;
            }
            else if ( layer.thickness > 0 )
                gf /= layer.epsilon;
        }
        const Complex left_f = cosine * f + fg * g;
        const Complex left_g = gf * f + cosine * g;
        const Scalar scale =
            Kokkos::fmax( Kokkos::abs( left_f ), Kokkos::abs( left_g ) );
        log_scale += delta.imag() + Kokkos::log( scale );
        f = left_f / scale;
        g = left_g / scale;
    }

    KOKKOS_INLINE_FUNCTION Scalar flux() const
    {
        return ( f * Kokkos::conj( g ) ).real();
    }
};
} // namespace wave

//---------------------------------------------------------------------------//
/*! \brief Solve RHDLPP Eqs. (65)-(66) with an outgoing substrate wave.

    \param incident Lossless relative permittivity on the incident ray side.
    \param alpha2 Squared transverse wave number in units of (omega/c)^2.
    \param substrate Relative permittivity beyond the last layer.
    \param p_fraction Fraction of incident power in p polarization.
    \param count Number of layers in the column.
    \param column A copyable backward traversal. previous(k) returns layer k,
        absorb(k,a) receives its fraction of the initial incident power.

    The first backward sweep determines the incident amplitude. The second
    reconstructs face fluxes with that normalization and deposits their
    differences. Storage per ray is constant regardless of column depth.
*/
template <class Column>
KOKKOS_INLINE_FUNCTION WavePower helmholtz( Scalar incident, Scalar alpha2,
                                            Complex substrate,
                                            Scalar p_fraction, int count,
                                            const Column& column )
{
    if ( incident <= alpha2 )
        return { 1, 0, 0, p_fraction, 0 };
    const Scalar q0 = Kokkos::sqrt( incident - alpha2 );
    const Complex q_out = Kokkos::sqrt( substrate - alpha2 );
    const Scalar weight[2] = { 1 - p_fraction, p_fraction };
    const Scalar admittance[2] = { q0, q0 / incident };
    Scalar normalization[2]{}, left_scale[2]{};
    WavePower power;
    for ( int sweep = 0; sweep < 2; ++sweep )
    {
        wave::Fields fields[2] = { { 1.0, q_out }, { substrate, q_out } };
        if ( alpha2 == 0 )
            fields[1] = { q_out, 1.0 };
        auto layers = column;
        Scalar right = 0;
        for ( int k = count; k >= 0; --k )
        {
            OpticalLayer layer{};
            if ( k < count )
            {
                layer = layers.previous( k );
                const Complex q = Kokkos::sqrt( layer.epsilon - alpha2 );
                for ( int m = 0; m < 2; ++m )
                    if ( weight[m] > 0 )
                        fields[m].propagate( layer, q, m == 1, alpha2 );
            }
            if ( sweep == 0 )
                continue;
            Scalar left = 0, p_flux = 0;
            for ( int m = 0; m < 2; ++m )
                if ( weight[m] > 0 )
                {
                    const Scalar flux = normalization[m] * fields[m].flux() *
                                        Kokkos::exp( 2 * ( fields[m].log_scale -
                                                           left_scale[m] ) );
                    left += flux;
                    if ( m == 1 )
                        p_flux = flux;
                }
            if ( k == count && left > 0 )
                power.transmitted_p_fraction =
                    Kokkos::clamp( p_flux / left, 0., 1. );
            // Passivity and the incident power bound suppress roundoff in
            // differences of nearly equal face fluxes in transparent layers.
            left = Kokkos::clamp( left, right, 1 - power.reflected );
            if ( k == count )
                power.transmitted = left;
            else
            {
                layers.absorb( k, left - right );
                power.absorbed += left - right;
            }
            right = left;
        }
        if ( sweep == 0 )
        {
            Scalar reflected_p = 0;
            for ( int m = 0; m < 2; ++m )
            {
                if ( weight[m] == 0 )
                    continue;
                const auto& field = fields[m];
                const Complex a = admittance[m] * field.f;
                const Scalar denom = Kokkos::norm( a + field.g );
                const Scalar reflected =
                    weight[m] * Kokkos::norm( a - field.g ) / denom;
                power.reflected += reflected;
                if ( m == 1 )
                    reflected_p = reflected;
                normalization[m] = weight[m] * 4 * admittance[m] / denom;
                left_scale[m] = field.log_scale;
            }
            if ( power.reflected > 0 )
                power.reflected_p_fraction = reflected_p / power.reflected;
            power.reflected = Kokkos::fmin( 1.0, power.reflected );
        }
    }
    return power;
}

} // namespace laser
} // namespace heliosk

#endif // end HELIOSK_LASER_HELMHOLTZ_HPP

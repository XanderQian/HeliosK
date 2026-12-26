#ifndef HELIOSK_VOF_INITIAL_CONDITION_HPP
#define HELIOSK_VOF_INITIAL_CONDITION_HPP

/*! \file initial_condition.hpp
    \brief Liquid volume and momentum of a spherical drop or capped ligament.
*/

#include <array>
#include <cmath>
#include <stdexcept>

#include "math/vector.hpp"
#include "physics/physical_constants.hpp"
#include "vof/mixture_fields.hpp"

namespace heliosk
{
namespace vof
{

//---------------------------------------------------------------------------//
struct InitialCondition
{
    std::array<Scalar, 3> center{ 0, 0, 0 };
    std::array<Scalar, 3> velocity{ 0, 0, 0 }; //! Uniform frame translation.
    Scalar radius = 1;
    Scalar propulsion = 0;   //! Measured axial speed removed in the drop frame.
    Scalar width = 1.5;      //! Raised cosine angular support in radians.
    Scalar perturbation = 0; //! Relative amplitude of the azimuthal mode.
    Scalar length = 0; //! Cylindrical section parallel to x, excluding caps.
    int mode = 8;
    int degree = 32;
    Scalar modulation = 0; //! Relative sinusoidal radius amplitude.
    int waves = 0; //! Axial wavelengths of a periodic filament, or zero.
};

namespace droplet
{
using Point = Kokkos::Array<Scalar, 3>;

//---------------------------------------------------------------------------//
//! Area and first moments of a signed rectangle from (0,0) to (y,z)
//! clipped to the disk of squared radius r2.
struct Section
{
    Scalar area, y, z;
};

KOKKOS_INLINE_FUNCTION
Section diskSection( Scalar y, Scalar z, Scalar r2 )
{
    if ( r2 <= 0 || y == 0 || z == 0 )
        return { 0, 0, 0 };
    const Scalar r = Kokkos::sqrt( r2 );
    const Scalar a = Kokkos::min( Kokkos::abs( y ), r );
    const Scalar b = Kokkos::min( Kokkos::abs( z ), r );
    const Scalar sy = y > 0 ? 1 : -1;
    const Scalar sz = z > 0 ? 1 : -1;
    if ( a * a + b * b <= r2 )
        return { sy * sz * a * b, sz * a * a * b / 2, sy * a * b * b / 2 };
    const Scalar u = Kokkos::sqrt( Kokkos::max( Scalar( 0 ), r2 - b * b ) );
    const Scalar v = Kokkos::sqrt( Kokkos::max( Scalar( 0 ), r2 - a * a ) );
    // Full height for y in [0,u], circular arc on [u,a].
    const Scalar angle = Kokkos::atan2( a * b - u * v, a * u + b * v );
    const Scalar area = ( u * b + a * v + r2 * angle ) / 2;
    return { sy * sz * area,
             sz * ( u * u * b / 2 + ( b * b * b - v * v * v ) / 3 ),
             sy * ( v * v * a / 2 + ( a * a * a - u * u * u ) / 3 ) };
}

struct Portion
{
    Scalar fraction = 0;
    Point centroid{};
};

//---------------------------------------------------------------------------//
/*!
  \brief Integrate a sphere, capsule or periodic filament in a Cartesian cell.

  All coordinates are relative to the drop centre and scaled by the radius.
  Split the axial integral at every disk contact with a transverse edge or
  corner. A cubic change of variable smooths the square roots at either end.
  Unlike centre sampling, this also represents a drop fully inside one cell.
*/
KOKKOS_INLINE_FUNCTION
Portion liquidPortion( const Point& x, const Point& dx, Scalar half_length,
                       Scalar wave_number = 0, Scalar modulation = 0 )
{
    constexpr Scalar pi = physics::pi;
    Scalar near2 = 0, far2 = 0;
    const bool filament = wave_number > 0;
    for ( int d = filament ? 1 : 0; d < 3; ++d )
    {
        const Scalar distance =
            Kokkos::abs( x[d] ) - ( d == 0 ? half_length : 0 );
        const Scalar a = Kokkos::max( Scalar( 0 ), distance - dx[d] / 2 );
        const Scalar b = Kokkos::max( Scalar( 0 ), distance + dx[d] / 2 );
        near2 += a * a;
        far2 += b * b;
    }
    Scalar rmin = 1, rmax = 1;
    if ( filament )
    {
        const Scalar phase = Kokkos::acos( Kokkos::cos( wave_number * x[0] ) );
        const Scalar delta = wave_number * dx[0] / 2;
        rmin += modulation * Kokkos::cos( Kokkos::min( phase + delta, pi ) );
        rmax += modulation *
                Kokkos::cos( Kokkos::max( phase - delta, Scalar( 0 ) ) );
    }
    if ( near2 >= rmax * rmax )
        return { 0, x };
    if ( far2 <= rmin * rmin )
        return { 1, x };

    const Scalar y[] = { x[1] - dx[1] / 2, x[1] + dx[1] / 2, 0 };
    const Scalar z[] = { x[2] - dx[2] / 2, x[2] + dx[2] / 2, 0 };
    Scalar volume = 0;
    Point moment{};
    // Each interval spans at most half a period. Thus each branch of
    // cos(k x) = (r_contact - 1)/modulation contributes at most one cut.
    const int panels = 1 + static_cast<int>( wave_number * dx[0] / pi );
    for ( int panel = 0; panel < panels; ++panel )
    {
        const Scalar lo = x[0] + dx[0] * ( Scalar( panel ) / panels - 0.5 );
        const Scalar hi = x[0] + dx[0] * ( Scalar( panel + 1 ) / panels - 0.5 );
        Scalar cuts[22] = { lo, hi };
        int count = 2;
        for ( int sign = -1; sign <= 1; sign += 2 )
            for ( int t = 0; t < 10; ++t )
            {
                const Scalar radial2 =
                    t == 9 ? 1 : y[t / 3] * y[t / 3] + z[t % 3] * z[t % 3];
                Scalar knot;
                if ( filament )
                {
                    if ( modulation == 0 || t == 9 )
                        continue;
                    const Scalar c =
                        ( Kokkos::sqrt( radial2 ) - 1 ) / modulation;
                    if ( Kokkos::abs( c ) > 1 )
                        continue;
                    const Scalar phase = sign * Kokkos::acos( c );
                    const Scalar period = 2 * pi;
                    const Scalar index =
                        Kokkos::floor( ( wave_number * lo - phase ) / period ) +
                        1;
                    knot = ( phase + period * index ) / wave_number;
                }
                else
                {
                    if ( radial2 > 1 )
                        continue;
                    knot = sign * ( half_length + Kokkos::sqrt( 1 - radial2 ) );
                }
                if ( knot <= lo || knot >= hi )
                    continue;
                int pos = count;
                while ( cuts[pos - 1] > knot )
                {
                    cuts[pos] = cuts[pos - 1];
                    --pos;
                }
                cuts[pos] = knot;
                ++count;
            }

        // Positive nodes of the 12-point Gauss-Legendre rule on [-1,1].
        constexpr Scalar node[] = { 0.1252334085114689, 0.3678314989981802,
                                    0.5873179542866174, 0.7699026741943047,
                                    0.9041172563704749, 0.9815606342467192 };
        constexpr Scalar weight[] = { 0.2491470458134028, 0.2334925365383548,
                                      0.2031674267230659, 0.1600783285433462,
                                      0.1069393259953184, 0.0471753363865118 };
        for ( int s = 1; s < count; ++s )
        {
            const Scalar delta = cuts[s] - cuts[s - 1];
            if ( delta == 0 )
                continue;
            for ( int q = 0; q < 12; ++q )
            {
                const Scalar t =
                    ( 1 + ( q % 2 ? node[q / 2] : -node[q / 2] ) ) / 2;
                const Scalar xp = cuts[s - 1] + delta * t * t * ( 3 - 2 * t );
                Scalar r2;
                if ( filament )
                {
                    const Scalar r =
                        1 + modulation * Kokkos::cos( wave_number * xp );
                    r2 = r * r;
                }
                else
                {
                    const Scalar a = Kokkos::max(
                        Scalar( 0 ), Kokkos::abs( xp ) - half_length );
                    if ( a >= 1 )
                        continue;
                    r2 = 1 - a * a;
                }
                const Scalar w = 3 * delta * weight[q / 2] * t * ( 1 - t );
                for ( int i = 0; i < 2; ++i )
                    for ( int j = 0; j < 2; ++j )
                    {
                        const auto part = diskSection( y[i], z[j], r2 );
                        const Scalar signed_w = i == j ? w : -w;
                        volume += signed_w * part.area;
                        moment[0] += signed_w * xp * part.area;
                        moment[1] += signed_w * part.y;
                        moment[2] += signed_w * part.z;
                    }
            }
        }
    }
    const Scalar cell = dx[0] * dx[1] * dx[2];
    if ( volume <= 0 || volume >= cell )
        return { volume <= 0 ? Scalar( 0 ) : Scalar( 1 ), x };
    for ( int d = 0; d < 3; ++d )
        moment[d] =
            Kokkos::max( x[d] - dx[d] / 2,
                         Kokkos::min( x[d] + dx[d] / 2, moment[d] / volume ) );
    return { volume / cell, moment };
}

//---------------------------------------------------------------------------//
//! Validate the common geometry and frame used by both pressure models.
inline void checkGeometry( const InitialCondition& drop )
{
    for ( int d = 0; d < 3; ++d )
        if ( !std::isfinite( drop.center[d] ) ||
             !std::isfinite( drop.velocity[d] ) )
            throw std::invalid_argument(
                "Non-finite initial position or speed" );
    if ( !std::isfinite( drop.radius ) || drop.radius <= 0 ||
         !std::isfinite( drop.length ) || drop.length < 0 )
        throw std::invalid_argument( "Invalid drop geometry" );
}

//---------------------------------------------------------------------------//
/*!
  \brief Pressure impulse incident from -z. The azimuthal perturbation
  multiplies the raised cosine by 1 + epsilon sin(theta)^m cos(m phi).

  Use associated Legendre functions divided by (-1)^m (2m-1)!! so their
  first term is sin(theta)^m. The coefficient normalization is the integral
  of the squared basis over cos(theta). The l=1 component sets the measured
  translation but is omitted from the velocity in the moving frame.
*/
struct Impulse
{
    static constexpr int max_degree = 64;
    int degree = 0;
    int mode = 0;
    Scalar axis[max_degree + 1]{};
    Scalar azimuth[max_degree + 1]{};

    explicit Impulse( const InitialCondition& drop )
    {
        checkGeometry( drop );
        if ( !std::isfinite( drop.propulsion ) || drop.propulsion < 0 ||
             !( drop.width > 0 && drop.width <= physics::pi ) ||
             drop.degree < 2 || drop.degree > max_degree ||
             !( std::abs( drop.perturbation ) <= 1 ) ||
             ( drop.length > 0 && drop.propulsion > 0 ) ||
             ( drop.perturbation != 0 &&
               ( drop.mode < 2 || drop.mode > drop.degree ||
                 drop.propulsion == 0 ) ) )
            throw std::invalid_argument(
                "Invalid drop geometry or pressure impulse" );
        if ( drop.propulsion == 0 )
            return;
        degree = drop.degree;
        mode = drop.perturbation != 0 ? drop.mode : 0;
        project( axis, drop.width, 0 );
        if ( mode )
            project( azimuth, drop.width, mode );
        const Scalar scale = -drop.propulsion / axis[1];
        for ( int l = 2; l <= degree; ++l )
        {
            axis[l] *= scale;
            azimuth[l] *= scale * drop.perturbation;
        }
        axis[0] = axis[1] = 0;
    }

    void project( Scalar* coeff, Scalar width, int m ) const
    {
        // Composite Simpson quadrature over the illuminated cap only.
        constexpr int panels = 4096;
        for ( int i = 1; i < panels; ++i )
        {
            const Scalar theta = width * i / panels;
            const Scalar s = std::sin( theta );
            const Scalar c = std::cos( theta );
            const Scalar w = width / ( 3 * panels ) * ( i % 2 ? 2 : 1 ) *
                             ( 1 + std::cos( physics::pi * i / panels ) ) * s *
                             std::pow( s, 2 * m );
            Scalar p = 1, prev = 0;
            for ( int l = m; l <= degree; ++l )
            {
                coeff[l] += w * p;
                const Scalar next =
                    ( ( 2 * l + 1 ) * c * p - ( l + m ) * prev ) /
                    ( l + 1 - m );
                prev = p;
                p = next;
            }
        }
        Scalar norm = 2;
        for ( int j = 1; j <= m; ++j )
            norm *= Scalar( 2 * j ) / ( 2 * j + 1 );
        for ( int l = m; l <= degree; ++l )
        {
            coeff[l] /= norm;
            norm *= Scalar( ( 2 * l + 1 ) * ( l + m + 1 ) ) /
                    ( ( 2 * l + 3 ) * ( l - m + 1 ) );
        }
    }

    //! Cartesian solid-harmonic recurrence and its analytic gradient. For
    //! exterior points the decaying potential matches the liquid normal
    //! velocity. Continue the tangential trace through the first gas cells.
    KOKKOS_INLINE_FUNCTION
    Point velocity( Point x, bool gas, Scalar band = 0 ) const
    {
        Scalar r2 = math::dot( x, x );
        const Scalar r = Kokkos::sqrt( r2 );
        const Scalar inv = 1 / Kokkos::max( r, Scalar( 1 ) );
        if ( gas && r > 0 )
        {
            for ( auto& v : x )
                v /= r;
            r2 = 1;
        }
        const Scalar t =
            band > 0
                ? Kokkos::min( Scalar( 1 ),
                               Kokkos::max( Scalar( 0 ), ( r - 1 ) / band ) )
                : 1;
        const Scalar blend = 1 - t * t * ( 3 - 2 * t );
        Point u{};
        for ( int family = 0; family <= ( mode != 0 ); ++family )
        {
            const int m = family ? mode : 0;
            const Scalar* coeff = family ? azimuth : axis;
            Scalar h = 1, imag = 0, prev = 0, decay = inv * inv;
            Point g{}, old{};
            for ( int j = 1; j <= m; ++j )
            {
                g = { j * h, -j * imag, 0 };
                const Scalar real = h * x[0] - imag * x[1];
                imag = h * x[1] + imag * x[0];
                h = real;
                decay *= inv;
            }
            for ( int l = m; l <= degree; ++l )
            {
                const Scalar factor =
                    gas ? -Scalar( l ) / ( l + 1 ) * decay : 1;
                const Scalar a = -( 2 * l + 1 ) * x[2];
                for ( int d = 0; d < 3; ++d )
                {
                    Scalar grad = g[d];
                    if ( gas )
                        grad = factor * ( g[d] - ( 2 * l + 1 ) * h * x[d] ) +
                               blend * ( 1 - factor ) * ( g[d] - l * h * x[d] );
                    u[d] += coeff[l] * grad;
                    const Scalar next =
                        ( a * g[d] - ( d == 2 ? ( 2 * l + 1 ) * h : 0 ) -
                          ( l + m ) * ( 2 * x[d] * prev + r2 * old[d] ) ) /
                        ( l + 1 - m );
                    old[d] = g[d];
                    g[d] = next;
                }
                const Scalar next =
                    ( a * h - ( l + m ) * r2 * prev ) / ( l + 1 - m );
                prev = h;
                h = next;
                decay *= inv;
            }
        }
        return u;
    }
};

//---------------------------------------------------------------------------//
/*!
  \brief Real spherical harmonics of a measured surface pressure impulse.

  The supplied normals use the mesh frame. An arbitrary beam orientation is
  therefore represented by both angular phases without rotating the mesh.
  The real harmonics have squared norm 4 pi / (2 l + 1) on the unit sphere.
  In this convention the three linear harmonics are x, y and z.

  Accumulate the solid-angle quadrature on the host before evaluating the
  field. Copies share the coefficients so the kernel capture stays small.
*/
class SurfaceImpulse
{
  public:
    struct Mode
    {
        Scalar cosine, sine;  //! Surface impulse coefficients in Pa s.
        Scalar axial, radial; //! Recurrence factors for the next degree.
    };

    struct Harmonic
    {
        Scalar value;
        Point gradient;
    };

    static constexpr int max_degree = 32;
    SurfaceImpulse() = default;

    //! Radius and liquid density convert a normalized gradient to velocity.
    SurfaceImpulse( int degree, Scalar radius, Scalar density )
        : _degree( degree )
    {
        if ( degree < 0 || degree > max_degree || !( radius > 0 ) ||
             !( density > 0 ) || !std::isfinite( radius * density ) ||
             !( radius * density > 0 ) )
            throw std::invalid_argument( "Invalid spherical pressure impulse" );
        _speed = -1 / ( radius * density );
        _modes = decltype( _modes )( "surface_impulse",
                                     ( degree + 1 ) * ( degree + 2 ) / 2 );
        int index = 0;
        for ( int m = 0; m <= degree; ++m )
            for ( int l = m; l <= degree; ++l )
            {
                const Scalar a = 1 / std::sqrt( ( l + 1 ) * ( l + 1 ) - m * m );
                _modes( index++ ) = { 0, 0, ( 2 * l + 1 ) * a,
                                      std::sqrt( l * l - m * m ) * a };
            }
    }

    bool empty() const { return _degree < 0; }

    //! Add J(n) dOmega for one unit outward normal in the mesh frame.
    void add( Point normal, Scalar impulse_solid_angle )
    {
        const Scalar norm = normal[0] * normal[0] + normal[1] * normal[1] +
                            normal[2] * normal[2];
        if ( empty() || !( std::abs( norm - 1 ) < 1.e-10 ) ||
             !std::isfinite( impulse_solid_angle ) )
            throw std::invalid_argument( "Invalid pressure quadrature point" );
        harmonics(
            normal,
            [&]( int l, Mode& mode, const Harmonic& c, const Harmonic& s )
            {
                const Scalar weight =
                    impulse_solid_angle * ( 2 * l + 1 ) / ( 4 * physics::pi );
                mode.cosine += weight * c.value;
                mode.sine += weight * s.value;
            } );
    }

    //! Reconstruct the truncated impulse, including its mean and dipole.
    KOKKOS_INLINE_FUNCTION
    Scalar value( Point normal ) const
    {
        Scalar result = 0;
        harmonics( normal, [&]( int, const Mode& mode, const Harmonic& c,
                                const Harmonic& s )
                   { result += mode.cosine * c.value + mode.sine * s.value; } );
        return result;
    }

    //! Physical centre-of-mass speed from the l = 1 pressure impulse.
    KOKKOS_INLINE_FUNCTION
    Point translation() const
    {
        if ( _degree < 1 )
            return {};
        // Order m=0 occupies the first degree+1 entries, then m=1.
        const auto& equator = _modes( _degree + 1 );
        return { _speed * equator.cosine, _speed * equator.sine,
                 _speed * _modes( 1 ).cosine };
    }

    //! Gradient in the translating frame, with x scaled by the drop radius.
    KOKKOS_INLINE_FUNCTION
    Point velocity( Point x, bool gas, Scalar band = 0 ) const
    {
        Point u{};
        if ( _degree < 2 )
            return u;
        const Scalar r = math::norm( x );
        const Scalar inv = 1 / Kokkos::max( r, Scalar( 1 ) );
        if ( gas && r > 0 )
            for ( auto& component : x )
                component /= r;
        const Scalar t =
            band > 0
                ? Kokkos::min( Scalar( 1 ),
                               Kokkos::max( Scalar( 0 ), ( r - 1 ) / band ) )
                : 1;
        const Scalar blend = 1 - t * t * ( 3 - 2 * t );
        Scalar exterior[max_degree + 1];
        if ( gas )
        {
            Scalar decay = inv * inv;
            for ( int l = 1; l <= _degree; ++l )
            {
                decay *= inv;
                exterior[l] = -Scalar( l ) / ( l + 1 ) * decay;
            }
        }
        harmonics(
            x,
            [&]( int l, const Mode& mode, const Harmonic& c, const Harmonic& s )
            {
                if ( l < 2 )
                    return;
                const Scalar h = mode.cosine * c.value + mode.sine * s.value;
                for ( int d = 0; d < 3; ++d )
                {
                    Scalar g =
                        mode.cosine * c.gradient[d] + mode.sine * s.gradient[d];
                    // The decaying exterior solution has the same
                    // normal velocity. Blend only its tangent trace.
                    if ( gas )
                        g = exterior[l] * ( g - ( 2 * l + 1 ) * h * x[d] ) +
                            blend * ( 1 - exterior[l] ) * ( g - l * h * x[d] );
                    u[d] += _speed * g;
                }
            } );
        return u;
    }

  private:
    // Regular solid harmonics in Cartesian coordinates have no singularity
    // at the poles or centre. Start with a normalized (x + i y)^m. At
    // fixed m both phases satisfy H' = a z H - b |x|^2 H_previous.
    template <class Visitor>
    KOKKOS_INLINE_FUNCTION void harmonics( Point x, Visitor visit ) const
    {
        const Scalar r2 = math::dot( x, x );
        Harmonic real{ 1, {} }, imag{};
        int index = 0;
        for ( int m = 0; m <= _degree; ++m )
        {
            if ( m )
            {
                const Scalar a = m == 1 ? 1 : Kokkos::sqrt( 1 - 0.5 / m );
                const Scalar re = a * real.value, im = a * imag.value;
                real = { re * x[0] - im * x[1], { m * re, -m * im, 0 } };
                imag = { im * x[0] + re * x[1], { m * im, m * re, 0 } };
            }
            Harmonic c = real, s = imag, old_c{}, old_s{};
            for ( int l = m; l <= _degree; ++l )
            {
                auto& mode = _modes( index++ );
                visit( l, mode, c, s );
                if ( l == _degree )
                    break;
                const Scalar a = mode.axial * x[2], b = mode.radial * r2;
                auto advance = [&]( Harmonic& h, Harmonic& old )
                {
                    Harmonic next{ a * h.value - b * old.value, {} };
                    for ( int d = 0; d < 3; ++d )
                        next.gradient[d] = a * h.gradient[d] -
                                           b * old.gradient[d] -
                                           2 * mode.radial * x[d] * old.value;
                    next.gradient[2] += mode.axial * h.value;
                    old = h;
                    h = next;
                };
                advance( c, old_c );
                if ( m )
                    advance( s, old_s );
            }
        }
    }

    int _degree = -1;
    Scalar _speed = 0;
    // The host integrates the pulse and the initialization kernel reads
    // these coefficients once per mesh. No time-step data lives here.
    Kokkos::View<Mode*, Kokkos::SharedSpace> _modes;
};

} // namespace droplet

//---------------------------------------------------------------------------//
//! Initialize volume fractions and phase-weighted momenta by centroid
//! quadrature. The solver projects the resulting velocity on the leaf mesh.
template <class PressureImpulse>
inline void initializePhases( MixtureState& state, const Mesh& mesh,
                              const PhaseProperties& properties,
                              const InitialCondition& initial,
                              const PressureImpulse& impulse, bool driven )
{
    if ( initial.waves < 0 ||
         !( initial.modulation >= 0 && initial.modulation < 1 ) ||
         ( initial.waves == 0 && initial.modulation != 0 ) ||
         ( initial.waves > 0 &&
           ( !mesh.globalGrid()->isPeriodic( 0 ) || initial.length != 0 ||
             initial.propulsion != 0 ) ) )
        throw std::invalid_argument(
            "Invalid periodic filament geometry or driving" );
    const Scalar wave_number = 2 * physics::pi * initial.waves *
                               initial.radius / mesh.globalMesh()->extent( 0 );
    const auto dx = mesh.blockCellSizes();
    const auto low = mesh.blockLowCorners();
    const auto values = state.view();
    const int ng = mesh.haloWidth();
    const auto rho_l = properties.rho_liquid;
    const auto rho_g = properties.rho_gas;
    const auto drop = initial;
    Kokkos::parallel_for(
        "vof_initial_condition", cellRange( mesh ),
        KOKKOS_LAMBDA( int b, int i, int j, int k ) {
            const int ijk[3] = { i, j, k };
            droplet::Point x, h;
            for ( int d = 0; d < 3; ++d )
            {
                h[d] = dx( b, d ) / drop.radius;
                x[d] = ( low( b, d ) - drop.center[d] ) / drop.radius +
                       ( ijk[d] - ng + 0.5 ) * h[d];
            }
            const auto portion =
                droplet::liquidPortion( x, h, drop.length / ( 2 * drop.radius ),
                                        wave_number, drop.modulation );
            const Scalar c = portion.fraction;
            values( b, i, j, k, 0 ) = c;
            droplet::Point ul{}, ug{};
            if ( driven )
            {
                if ( c > 0 )
                    ul = impulse.velocity( portion.centroid, false );
                if ( c < 1 )
                {
                    droplet::Point gas_center;
                    for ( int d = 0; d < 3; ++d )
                        gas_center[d] =
                            ( x[d] - c * portion.centroid[d] ) / ( 1 - c );
                    const Scalar band =
                        2 * Kokkos::max( h[0], Kokkos::max( h[1], h[2] ) );
                    ug = impulse.velocity( gas_center, true, band );
                }
            }
            for ( int d = 0; d < 3; ++d )
                values( b, i, j, k, d + 1 ) =
                    ( rho_l * c + rho_g * ( 1 - c ) ) * drop.velocity[d] +
                    rho_l * c * ul[d] + rho_g * ( 1 - c ) * ug[d];
        } );
    Kokkos::fence();
}

//---------------------------------------------------------------------------//
inline void initialize( MixtureState& state, const Mesh& mesh,
                        const PhaseProperties& properties,
                        const InitialCondition& initial )
{
    const droplet::Impulse impulse( initial );
    initializePhases( state, mesh, properties, initial, impulse,
                      impulse.degree > 0 );
}

//! A supplied surface impulse replaces the prescribed raised cosine.
inline void initialize( MixtureState& state, const Mesh& mesh,
                        const PhaseProperties& properties,
                        const InitialCondition& initial,
                        const droplet::SurfaceImpulse& laser )
{
    if ( laser.empty() )
        return initialize( state, mesh, properties, initial );
    droplet::checkGeometry( initial );
    if ( initial.length != 0 || initial.waves != 0 )
        throw std::invalid_argument( "Surface impulse requires a sphere" );
    initializePhases( state, mesh, properties, initial, laser, true );
}

} // namespace vof
} // namespace heliosk

#endif // end HELIOSK_VOF_INITIAL_CONDITION_HPP

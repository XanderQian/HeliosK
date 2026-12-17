#ifndef HELIOSK_VOF_INTERFACE_HPP
#define HELIOSK_VOF_INTERFACE_HPP

//---------------------------------------------------------------------------//
/*!
  \file interface.hpp
  \brief Three-dimensional PLIC geometry and volume-fraction reconstruction.
*/
#include <Kokkos_Core.hpp>
#include <limits>

#include "types.hpp"

namespace heliosk
{
namespace vof
{

using Vector = Kokkos::Array<Scalar, 3>;

//! Liquid satisfies normal . x <= alpha in cell-centred unit coordinates.
struct Plane
{
    Vector normal;
    Scalar alpha;
};

//---------------------------------------------------------------------------//
/*!
  \brief First liquid entry along a unit ray incident on a sphere.
  \param distance Physical distance from the origin, unchanged on a miss.

  Subtract the squared impact parameter from the squared radius. This avoids
  differencing two squared lens distances for a small, distant drop. A tangent
  only touches the surface and an internal origin sees only the exit.
*/
KOKKOS_INLINE_FUNCTION bool
sphereIntersection( const Vector& origin, const Vector& direction,
                    const Vector& center, Scalar radius, Scalar& distance )
{
    Vector offset;
    Scalar projection = 0;
    for ( int d = 0; d < 3; ++d )
    {
        offset[d] = center[d] - origin[d];
        projection += offset[d] * direction[d];
    }
    if ( !( radius > 0 && projection > 0 ) )
        return false;
    Scalar impact2 = 0;
    for ( int d = 0; d < 3; ++d )
    {
        const Scalar normal = offset[d] - projection * direction[d];
        impact2 += normal * normal;
    }
    const Scalar chord2 = radius * radius - impact2;
    if ( !( chord2 > 0 ) )
        return false;
    const Scalar entry = projection - Kokkos::sqrt( chord2 );
    if ( !( entry >= 0 ) || !Kokkos::isfinite( entry ) )
        return false;
    distance = entry;
    return true;
}

//---------------------------------------------------------------------------//
/*!
  \brief Intersect a unit ray with the front of a cell's PLIC polygon.
  \param plane Outward liquid normal and intercept in the centred unit cube.
  \param dx Physical width of the cubic cell.
  \param distance Physical distance from the origin, unchanged on a miss.

  Accept closed polygon edges so a shared edge cannot leave a gap between
  adjacent cells. The nearest-hit reduction chooses a single receiving cell.
*/
KOKKOS_INLINE_FUNCTION bool plicIntersection( const Plane& plane,
                                              const Vector& cell_center,
                                              Scalar dx, const Vector& origin,
                                              const Vector& direction,
                                              Scalar& distance )
{
    constexpr Scalar tolerance = 8 * std::numeric_limits<Scalar>::epsilon();
    Vector offset;
    Scalar incidence = 0, scale = 0, separation = -dx * plane.alpha;
    for ( int d = 0; d < 3; ++d )
    {
        offset[d] = origin[d] - cell_center[d];
        const Scalar component = plane.normal[d] * direction[d];
        incidence -= component;
        scale += Kokkos::fabs( component );
        separation += plane.normal[d] * offset[d];
    }
    if ( !( dx > 0 && incidence > tolerance * scale && separation >= 0 ) )
        return false;
    const Scalar entry = separation / incidence;
    if ( !Kokkos::isfinite( entry ) )
        return false;
    for ( int d = 0; d < 3; ++d )
    {
        const Scalar travel = entry * direction[d];
        const Scalar error = tolerance * ( dx + Kokkos::fabs( offset[d] ) +
                                           Kokkos::fabs( travel ) );
        if ( Kokkos::fabs( offset[d] + travel ) > 0.5 * dx + error )
            return false;
    }
    distance = entry;
    return true;
}

namespace plic
{
//---------------------------------------------------------------------------//
//! Sort the three projected edge lengths once per plane orientation.
KOKKOS_INLINE_FUNCTION Vector widths( const Vector& n )
{
    Scalar a = Kokkos::fabs( n[0] );
    Scalar b = Kokkos::fabs( n[1] );
    Scalar c = Kokkos::fabs( n[2] );
    if ( a > b )
    {
        const Scalar t = a;
        a = b;
        b = t;
    }
    if ( b > c )
    {
        const Scalar t = b;
        b = c;
        c = t;
    }
    if ( a > b )
    {
        const Scalar t = a;
        a = b;
        b = t;
    }
    return { a, b, c };
}

/*!
  \brief Fraction of the centred unit cube below a plane.

  Integrate along the longest projected edge c, using symmetry about the
  centre. Factoring differences of cubes avoids catastrophic cancellation
  for nearly axial cuts. Exactly zero widths never enter a denominator.
*/
KOKKOS_INLINE_FUNCTION Scalar cubeFraction( const Vector& widths,
                                            const Scalar alpha )
{
    const Scalar a = widths[0], b = widths[1], c = widths[2];
    if ( c == 0 )
        return alpha >= 0 ? 1 : 0;

    const Scalar t = 0.5 * ( a + b + c ) - Kokkos::fabs( alpha );
    Scalar volume;
    if ( t <= 0 )
        volume = 0;
    else if ( t >= a + b )
        volume = 0.5 - Kokkos::fabs( alpha ) / c;
    else if ( t <= a )
        volume = ( t / a ) * ( t / b ) * ( t / c ) / 6;
    else if ( t <= b )
        volume = ( 3 * t * ( t - a ) + a * a ) / ( 6 * b * c );
    else
    {
        const Scalar u = a + b - t;
        const Scalar w = t > c ? t - c : 0;
        volume =
            ( t - 0.5 * ( a + b ) +
              ( u * ( u / a ) * ( u / b ) - w * ( w / a ) * ( w / b ) ) / 6 ) /
            c;
    }
    volume = Kokkos::clamp( volume, Scalar( 0 ), Scalar( 0.5 ) );
    return alpha > 0 ? 1 - volume : volume;
}

} // namespace plic

//---------------------------------------------------------------------------//
/*!
  \brief Fraction of a specified sub-box occupied by liquid.
  \param low Lower corner in parent-cell coordinates.
  \param high Upper corner in parent-cell coordinates.
*/
KOKKOS_INLINE_FUNCTION Scalar fraction( const Plane& plane, const Vector& low,
                                        const Vector& high )
{
    Vector projected;
    Scalar alpha = plane.alpha;
    for ( int d = 0; d < 3; ++d )
    {
        projected[d] = plane.normal[d] * ( high[d] - low[d] );
        alpha -= 0.5 * plane.normal[d] * ( high[d] + low[d] );
    }
    return plic::cubeFraction( plic::widths( projected ), alpha );
}

//---------------------------------------------------------------------------//
/*!
  \brief Invert the liquid fraction in [-1/2,1/2]^3.

  Tetrahedral, prism and linear sections have simple inverses. The last
  section has dimensionless derivative between 1/2 and 1. Its Newton steps
  start at the left endpoint, with a bracket to protect against roundoff.
*/
KOKKOS_INLINE_FUNCTION Scalar intercept( const Vector& normal, const Scalar c )
{
    const auto widths = plic::widths( normal );
    const Scalar a = widths[0], b = widths[1], l = widths[2];
    const Scalar half = 0.5 * ( a + b + l );
    if ( c <= 0 )
        return -half;
    if ( c >= 1 )
        return half;
    if ( c == 0.5 || l == 0 )
        return 0;
    const Scalar volume = ( c < 0.5 ? c : 1 - c ) * l;
    if ( volume >= 0.5 * ( a + b ) )
        return ( c - 0.5 ) * l;

    const Scalar corner = a * ( a / b ) / 6;
    Scalar t;
    if ( volume <= corner )
        t = Kokkos::cbrt( 6 * volume * a * b );
    else if ( volume <= 0.5 * ( b - a ) + corner )
        t = 0.5 * a + Kokkos::sqrt( 2 * b * volume - a * a / 12 );
    else
    {
        t = b;
        const Scalar upper = Kokkos::min( half, a + b );
        for ( int iter = 0; iter < 7; ++iter )
        {
            const Scalar u = a + b - t;
            const Scalar w = t > l ? t - l : 0;
            const Scalar du = ( u / a ) * ( u / b );
            const Scalar dw = ( w / a ) * ( w / b );
            const Scalar error =
                t - 0.5 * ( a + b ) + ( u * du - w * dw ) / 6 - volume;
            const Scalar next = Kokkos::clamp(
                t - error / ( 1 - 0.5 * ( du + dw ) ), b, upper );
            if ( next == t )
                break;
            t = next;
        }
    }
    return c < 0.5 ? t - half : half - t;
}

namespace plic
{
//---------------------------------------------------------------------------//
//! Weighted, outward Youngs gradient on a 3 x 3 x 3 stencil.
template <class View>
KOKKOS_INLINE_FUNCTION Vector youngs( const View& v, int b, int i, int j,
                                      int k )
{
    Vector n{ 0, 0, 0 };
    for ( int x = -1; x <= 1; ++x )
        for ( int y = -1; y <= 1; ++y )
            for ( int z = -1; z <= 1; ++z )
            {
                const Scalar c = v( b, i + x, j + y, k + z, 0 );
                const Scalar wx = x == 0 ? 2 : 1;
                const Scalar wy = y == 0 ? 2 : 1;
                const Scalar wz = z == 0 ? 2 : 1;
                n[0] -= x * wy * wz * c;
                n[1] -= y * wx * wz * c;
                n[2] -= z * wx * wy * c;
            }
    return n;
}

KOKKOS_INLINE_FUNCTION Vector unitNormal( const Vector& n )
{
    const Scalar length =
        Kokkos::sqrt( n[0] * n[0] + n[1] * n[1] + n[2] * n[2] );
    if ( length <= 1.e-14 )
        return { 0, 0, 0 };
    return { n[0] / length, n[1] / length, n[2] / length };
}

//! Column indexed along the cyclic permutation (axis + 1, axis + 2, axis).
template <class View>
KOKKOS_INLINE_FUNCTION Scalar sample( const View& v, int b, int i, int j, int k,
                                      int axis, int x, int y, int z )
{
    if ( axis == 0 )
        return v( b, i + z, j + x, k + y, 0 );
    if ( axis == 1 )
        return v( b, i + y, j + z, k + x, 0 );
    return v( b, i + x, j + y, k + z, 0 );
}

//! Predict each neighbour volume with the same plane as in the central cell.
template <class View>
KOKKOS_INLINE_FUNCTION Scalar residual( const Plane& p, const View& v, int b,
                                        int i, int j, int k, Scalar best )
{
    const Vector w = widths( p.normal );
    Scalar error = 0;
    for ( int x = -1; x <= 1; ++x )
        for ( int y = -1; y <= 1; ++y )
            for ( int z = -1; z <= 1; ++z )
            {
                const Scalar alpha = p.alpha - x * p.normal[0] -
                                     y * p.normal[1] - z * p.normal[2];
                const Scalar diff =
                    cubeFraction( w, alpha ) - v( b, i + x, j + y, k + z, 0 );
                error += diff * diff;
                if ( error >= best )
                    return error;
            }
    return error;
}

} // namespace plic

//---------------------------------------------------------------------------//
/*!
  \brief Fit the outward PLIC normal to neighbouring liquid fractions.

  Compare the Youngs orientation with centred column slopes in each viable
  direction. The intercept of every candidate reproduces the central volume.
  The radius-one stencil must be supplied at the same spatial resolution.
*/
template <class View>
KOKKOS_INLINE_FUNCTION Plane reconstruct( const View& v, int b, int i, int j,
                                          int k )
{
    const Scalar c = v( b, i, j, k, 0 );
    if ( c <= 0 || c >= 1 )
        return { { 1, 0, 0 }, c <= 0 ? -0.5 : 0.5 };

    const Vector n = plic::unitNormal( plic::youngs( v, b, i, j, k ) );
    if ( n[0] == 0 && n[1] == 0 && n[2] == 0 )
        return { { 1, 0, 0 }, c - 0.5 };

    Plane p{ n, intercept( n, c ) };
    Scalar best = plic::residual( p, v, b, i, j, k, 28 );
    for ( int axis = 0; axis < 3 && best > 1.e-28; ++axis )
    {
        if ( Kokkos::fabs( n[axis] ) < 0.4 )
            continue;
        Vector slope{ 0, 0, 0 };
        slope[axis] = n[axis] > 0 ? 1 : -1;
        for ( int z = -1; z <= 1; ++z )
        {
            slope[( axis + 1 ) % 3] +=
                0.5 * ( plic::sample( v, b, i, j, k, axis, -1, 0, z ) -
                        plic::sample( v, b, i, j, k, axis, 1, 0, z ) );
            slope[( axis + 2 ) % 3] +=
                0.5 * ( plic::sample( v, b, i, j, k, axis, 0, -1, z ) -
                        plic::sample( v, b, i, j, k, axis, 0, 1, z ) );
        }
        const Vector m = plic::unitNormal( slope );
        const Plane candidate{ m, intercept( m, c ) };
        const Scalar error = plic::residual( candidate, v, b, i, j, k, best );
        if ( error < best )
        {
            best = error;
            p = candidate;
        }
    }
    return p;
}

//---------------------------------------------------------------------------//
} // namespace vof
} // namespace heliosk

#endif // end HELIOSK_VOF_INTERFACE_HPP

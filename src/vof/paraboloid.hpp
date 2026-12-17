#ifndef HELIOSK_VOF_PARABOLOID_HPP
#define HELIOSK_VOF_PARABOLOID_HPP

//---------------------------------------------------------------------------//
/*!
  \file paraboloid.hpp
  \brief Curvature from area-weighted PLIC facets in a local tangent frame.
*/
#include "vof/interface.hpp"

namespace heliosk
{
namespace vof
{
namespace plic
{
//---------------------------------------------------------------------------//
KOKKOS_INLINE_FUNCTION Scalar facetDot( const Vector& a, const Vector& b )
{
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

//! Area and centroid in the cell frame, central second moments along tangents.
struct Facet
{
    Scalar area = 0;
    Vector centroid{};
    Scalar xx = 0, xy = 0, yy = 0;
};

//---------------------------------------------------------------------------//
/*!
  \brief Intersect a plane with the unit cube and integrate its cut polygon.

  Lift a unit square to the plane along the dominant normal component. The
  remaining two cube faces trim it to a polygon of at most six vertices.
  Triangle moments relative to the first vertex avoid subtracting almost
  equal signed areas on small corner cuts.
*/
KOKKOS_INLINE_FUNCTION Facet facetMoments( const Plane& plane, const Vector& t,
                                           const Vector& s )
{
    const auto& n = plane.normal;
    int d = 0;
    for ( int a = 1; a < 3; ++a )
        if ( Kokkos::fabs( n[a] ) > Kokkos::fabs( n[d] ) )
            d = a;
    if ( n[d] == 0 )
        return {};
    const int u = ( d + 1 ) % 3, v = ( d + 2 ) % 3;
    Vector vertices[2][6];
    int count = 4;
    for ( int m = 0; m < count; ++m )
    {
        auto& x = vertices[0][m];
        x[u] = ( m == 1 || m == 2 ) ? 0.5 : -0.5;
        x[v] = m < 2 ? -0.5 : 0.5;
        x[d] = ( plane.alpha - n[u] * x[u] - n[v] * x[v] ) / n[d];
    }
    for ( int side = 0; side < 2; ++side )
    {
        const Scalar sign = side == 0 ? -1 : 1;
        int next = 0;
        for ( int m = 0; m < count; ++m )
        {
            const auto& a = vertices[side][m];
            const auto& b = vertices[side][( m + 1 ) % count];
            const Scalar da = sign * a[d] - 0.5, db = sign * b[d] - 0.5;
            if ( da <= 0 )
                vertices[1 - side][next++] = a;
            if ( ( da < 0 && db > 0 ) || ( da > 0 && db < 0 ) )
            {
                const Scalar f = da / ( da - db );
                auto& x = vertices[1 - side][next++];
                for ( int q = 0; q < 3; ++q )
                    x[q] = a[q] + f * ( b[q] - a[q] );
            }
        }
        if ( next < 3 )
            return {};
        count = next;
    }

    Facet cut;
    const auto& origin = vertices[0][0];
    for ( int m = 1; m + 1 < count; ++m )
    {
        Vector a, b;
        for ( int q = 0; q < 3; ++q )
        {
            a[q] = vertices[0][m][q] - origin[q];
            b[q] = vertices[0][m + 1][q] - origin[q];
        }
        const Scalar area = 0.5 * Kokkos::fabs( a[u] * b[v] - a[v] * b[u] );
        cut.area += area;
        for ( int q = 0; q < 3; ++q )
            cut.centroid[q] += area * ( a[q] + b[q] ) / 3;
        const Scalar x = facetDot( t, a ), y = facetDot( s, a );
        const Scalar r = facetDot( t, b ), w = facetDot( s, b );
        cut.xx += area * ( x * x + x * r + r * r ) / 6;
        cut.yy += area * ( y * y + y * w + w * w ) / 6;
        cut.xy += area * ( 2 * x * y + x * w + r * y + 2 * r * w ) / 12;
    }
    if ( cut.area < 1.e-8 )
        return {};
    for ( int q = 0; q < 3; ++q )
        cut.centroid[q] /= cut.area;
    const Scalar x = facetDot( t, cut.centroid ),
                 y = facetDot( s, cut.centroid );
    cut.xx = cut.xx / cut.area - x * x;
    cut.xy = cut.xy / cut.area - x * y;
    cut.yy = cut.yy / cut.area - y * y;
    for ( int q = 0; q < 3; ++q )
        cut.centroid[q] += origin[q];
    cut.area *= Kokkos::sqrt( facetDot( n, n ) ) / Kokkos::fabs( n[d] );
    return cut;
}

//---------------------------------------------------------------------------//
/*!
  \brief Fit z = a + b x + c y + d x^2 + e xy + f y^2 in cell units.

  Each row constrains the mean height over a projected facet. Its second
  moments account for the variable footprint of oblique and partial cuts.
  Accumulate a thin QR factorization with Givens rotations.
*/
class Paraboloid
{
  public:
    KOKKOS_INLINE_FUNCTION void addFacet( const Facet& cut, Scalar x, Scalar y,
                                          Scalar z, Scalar weight )
    {
        Scalar row[7] = {
            1, x, y, x * x + cut.xx, x * y + cut.xy, y * y + cut.yy, z };
        const Scalar scale = Kokkos::sqrt( weight );
        for ( auto& value : row )
            value *= scale;
        for ( int m = 0; m < 6; ++m )
        {
            if ( row[m] == 0 )
                continue;
            auto& r = _r[m];
            const Scalar length = Kokkos::sqrt( r[m] * r[m] + row[m] * row[m] );
            const Scalar c = r[m] / length, s = row[m] / length;
            r[m] = length;
            for ( int q = m + 1; q < 7; ++q )
            {
                const Scalar next = c * r[q] + s * row[q];
                row[q] = c * row[q] - s * r[q];
                r[q] = next;
            }
        }
        _residual += row[6] * row[6];
        ++_count;
    }

    //! Require independent samples, local support and a small height defect.
    KOKKOS_INLINE_FUNCTION bool curvature( Scalar& kappa ) const
    {
        const Scalar weight = _r[0][0] * _r[0][0];
        if ( _count < 7 || weight < 1 || _residual > 0.01 * weight )
            return false;

        // Estimate conditioning by ||R||_F ||R^{-1}||_F. For the linear
        // subspace the leverage of the origin equals (1 + D^2)/weight,
        // where D is its Mahalanobis distance to the stencil's centre.
        Scalar norm2 = 0, inverse2 = 0;
        for ( int m = 0; m < 6; ++m )
        {
            Scalar row[6];
            for ( int q = m; q < 6; ++q )
            {
                if ( _r[q][q] < 1.e-6 * _r[0][0] )
                    return false;
                Scalar a = q == m ? 1 : 0;
                for ( int j = m; j < q; ++j )
                    a -= row[j] * _r[j][q];
                row[q] = a / _r[q][q];
                norm2 += _r[m][q] * _r[m][q];
                inverse2 += row[q] * row[q];
                if ( m == 0 && q == 2 && weight * inverse2 > 2 )
                    return false;
            }
        }
        if ( norm2 * inverse2 > 1.e4 )
            return false;

        Scalar a[6];
        for ( int m = 5; m >= 0; --m )
        {
            Scalar rhs = _r[m][6];
            for ( int q = m + 1; q < 6; ++q )
                rhs -= _r[m][q] * a[q];
            a[m] = rhs / _r[m][m];
        }
        const Scalar x = a[1], y = a[2], g = 1 + x * x + y * y;
        if ( Kokkos::fabs( a[0] ) > 0.35 || g > 2 )
            return false;
        const Scalar value =
            -2 *
            ( ( 1 + y * y ) * a[3] - x * y * a[4] + ( 1 + x * x ) * a[5] ) /
            ( g * Kokkos::sqrt( g ) );
        if ( !Kokkos::isfinite( value ) || Kokkos::fabs( value ) > 2 )
            return false;
        kappa = value;
        return true;
    }

  private:
    Scalar _r[6][7]{};
    Scalar _residual = 0;
    int _count = 0;
};

//---------------------------------------------------------------------------//
/*!
  \brief Recover dimensionless curvature at the central PLIC facet.
  \param normal Outward normal used as the local height direction.
  \param kappa Sum of principal curvatures times dx, unchanged on failure.

  The two-cell patch plus one reconstruction layer uses three halo layers.
  Orientation and chord tests keep opposite and offset sheets out of the fit.
*/
template <class View>
KOKKOS_INLINE_FUNCTION bool fitParaboloid( const View& v, int b, int i, int j,
                                           int k, const Vector& normal,
                                           Scalar& kappa )
{
    const Vector n = unitNormal( normal );
    const Scalar fraction = v( b, i, j, k, 0 );
    if ( fraction <= 0 || fraction >= 1 || facetDot( n, n ) < 0.5 )
        return false;
    int axis = 0;
    for ( int d = 1; d < 3; ++d )
        if ( Kokkos::fabs( n[d] ) < Kokkos::fabs( n[axis] ) )
            axis = d;
    const int u = ( axis + 1 ) % 3, w = ( axis + 2 ) % 3;
    Vector t{};
    t[u] = -n[w];
    t[w] = n[u];
    t = unitNormal( t );
    const Vector s{ n[1] * t[2] - n[2] * t[1], n[2] * t[0] - n[0] * t[2],
                    n[0] * t[1] - n[1] * t[0] };

    const Plane parent = reconstruct( v, b, i, j, k );
    const Facet center = facetMoments( parent, t, s );
    const Scalar cosine = facetDot( parent.normal, n );
    if ( center.area == 0 || cosine < 0.5 )
        return false;
    Paraboloid fit;
    fit.addFacet( center, 0, 0, 0, center.area * cosine );
    for ( int x = -2; x <= 2; ++x )
        for ( int y = -2; y <= 2; ++y )
            for ( int z = -2; z <= 2; ++z )
            {
                const Scalar c = v( b, i + x, j + y, k + z, 0 );
                if ( ( x == 0 && y == 0 && z == 0 ) || c <= 0 || c >= 1 )
                    continue;
                if ( facetDot( youngs( v, b, i + x, j + y, k + z ), n ) <=
                     1.e-12 )
                    continue;
                const auto plane = reconstruct( v, b, i + x, j + y, k + z );
                const Scalar alignment = facetDot( plane.normal, n );
                if ( alignment < 0.5 )
                    continue;
                const Facet cut = facetMoments( plane, t, s );
                if ( cut.area == 0 )
                    continue;
                const Vector delta{ x + cut.centroid[0] - center.centroid[0],
                                    y + cut.centroid[1] - center.centroid[1],
                                    z + cut.centroid[2] - center.centroid[2] };
                const Scalar radius2 = facetDot( delta, delta );
                const Scalar height = facetDot( delta, n );
                // A chord on a smooth surface is nearly orthogonal to
                // the average of the normals at its two ends.
                if ( radius2 >= 6.25 ||
                     Kokkos::fabs( height + facetDot( delta, plane.normal ) ) >
                         0.8 )
                    continue;
                const Scalar taper = 1 - radius2 / 6.25;
                fit.addFacet( cut, facetDot( delta, t ), facetDot( delta, s ),
                              height, cut.area * alignment * taper * taper );
            }
    return fit.curvature( kappa );
}

} // namespace plic
} // namespace vof
} // namespace heliosk

#endif // end HELIOSK_VOF_PARABOLOID_HPP

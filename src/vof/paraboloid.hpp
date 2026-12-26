//---------------------------------------------------------------------------//
/*!
  \file paraboloid.hpp
  \brief Curvature from area-weighted PLIC facets in a local tangent frame.
*/
#ifndef HELIOSK_VOF_PARABOLOID_HPP
#define HELIOSK_VOF_PARABOLOID_HPP

#include "math/vector.hpp"
#include "vof/plic.hpp"

namespace heliosk
{
namespace vof
{
namespace plic
{
//---------------------------------------------------------------------------//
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
        const Vector a = math::difference( vertices[0][m], origin );
        const Vector b = math::difference( vertices[0][m + 1], origin );
        const Scalar area = 0.5 * Kokkos::fabs( a[u] * b[v] - a[v] * b[u] );
        cut.area += area;
        for ( int q = 0; q < 3; ++q )
            cut.centroid[q] += area * ( a[q] + b[q] ) / 3;
        const Scalar x = math::dot( t, a ), y = math::dot( s, a );
        const Scalar r = math::dot( t, b ), w = math::dot( s, b );
        cut.xx += area * ( x * x + x * r + r * r ) / 6;
        cut.yy += area * ( y * y + y * w + w * w ) / 6;
        cut.xy += area * ( 2 * x * y + x * w + r * y + 2 * r * w ) / 12;
    }
    if ( cut.area < 1.e-8 )
        return {};
    for ( int q = 0; q < 3; ++q )
        cut.centroid[q] /= cut.area;
    const Scalar x = math::dot( t, cut.centroid ),
                 y = math::dot( s, cut.centroid );
    cut.xx = cut.xx / cut.area - x * x;
    cut.xy = cut.xy / cut.area - x * y;
    cut.yy = cut.yy / cut.area - y * y;
    for ( int q = 0; q < 3; ++q )
        cut.centroid[q] += origin[q];
    cut.area *= math::norm( n ) / Kokkos::fabs( n[d] );
    return cut;
}

//---------------------------------------------------------------------------//
/*!
  \brief One reconstructed facet shared by overlapping paraboloid stencils.

  Store its central moments in the two coordinates transverse to the
  largest normal component. The plane equation fixes the third coordinate.
  Transform the moments into each fit's own tangent frame on demand.
*/
struct CellFacet
{
    Vector gradient;
    Plane plane;
    Facet moments;
    int axis;

    KOKKOS_INLINE_FUNCTION Facet project( const Vector& t,
                                          const Vector& s ) const
    {
        if ( moments.area == 0 )
            return {};
        const int u = ( axis + 1 ) % 3, v = ( axis + 2 ) % 3;
        const auto& n = plane.normal;
        const Scalar a = n[u] / n[axis], b = n[v] / n[axis];
        const Scalar x = t[u] - t[axis] * a, y = t[v] - t[axis] * b;
        const Scalar r = s[u] - s[axis] * a, w = s[v] - s[axis] * b;
        const Scalar xx = moments.xx, xy = moments.xy, yy = moments.yy;
        return { moments.area, moments.centroid,
                 x * x * xx + 2 * x * y * xy + y * y * yy,
                 x * r * xx + ( x * w + y * r ) * xy + y * w * yy,
                 r * r * xx + 2 * r * w * xy + w * w * yy };
    }
};

template <class View>
KOKKOS_INLINE_FUNCTION CellFacet reconstructFacet( const View& q, int b, int i,
                                                   int j, int k )
{
    const Plane plane = reconstruct( q, b, i, j, k );
    int axis = 0;
    for ( int d = 1; d < 3; ++d )
        if ( Kokkos::fabs( plane.normal[d] ) >
             Kokkos::fabs( plane.normal[axis] ) )
            axis = d;
    Vector u{}, v{};
    u[( axis + 1 ) % 3] = v[( axis + 2 ) % 3] = 1;
    return { youngs( q, b, i, j, k ), plane, facetMoments( plane, u, v ),
             axis };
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
template <class View, class Facets>
KOKKOS_INLINE_FUNCTION bool fitParaboloid( const View& v, int b, int i, int j,
                                           int k, const Vector& normal,
                                           Scalar& kappa, const Facets& facet )
{
    const Vector n = unitNormal( normal );
    const Scalar fraction = v( b, i, j, k, 0 );
    if ( fraction <= 0 || fraction >= 1 || math::dot( n, n ) < 0.5 )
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
    const Vector s = math::cross( n, t );

    const auto& parent = facet( b, i, j, k );
    const Facet center = parent.project( t, s );
    const Scalar cosine = math::dot( parent.plane.normal, n );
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
                const auto& neighbour = facet( b, i + x, j + y, k + z );
                if ( math::dot( neighbour.gradient, n ) <= 1.e-12 )
                    continue;
                const Scalar alignment = math::dot( neighbour.plane.normal, n );
                if ( alignment < 0.5 )
                    continue;
                const Facet cut = neighbour.project( t, s );
                if ( cut.area == 0 )
                    continue;
                const Vector delta{ x + cut.centroid[0] - center.centroid[0],
                                    y + cut.centroid[1] - center.centroid[1],
                                    z + cut.centroid[2] - center.centroid[2] };
                const Scalar radius2 = math::dot( delta, delta );
                const Scalar height = math::dot( delta, n );
                // A chord on a smooth surface is nearly orthogonal to
                // the average of the normals at its two ends.
                if ( radius2 >= 6.25 ||
                     Kokkos::fabs(
                         height + math::dot( delta, neighbour.plane.normal ) ) >
                         0.8 )
                    continue;
                const Scalar taper = 1 - radius2 / 6.25;
                fit.addFacet( cut, math::dot( delta, t ), math::dot( delta, s ),
                              height, cut.area * alignment * taper * taper );
            }
    return fit.curvature( kappa );
}

//! Pointwise evaluation for a single query without shared facets.
template <class View>
KOKKOS_INLINE_FUNCTION bool fitParaboloid( const View& v, int b, int i, int j,
                                           int k, const Vector& normal,
                                           Scalar& kappa )
{
    return fitParaboloid( v, b, i, j, k, normal, kappa,
                          [&]( int block, int x, int y, int z )
                          { return reconstructFacet( v, block, x, y, z ); } );
}

} // namespace plic
} // namespace vof
} // namespace heliosk

#endif // end HELIOSK_VOF_PARABOLOID_HPP

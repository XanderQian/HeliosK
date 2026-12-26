//---------------------------------------------------------------------------//
/*!
  \file curvature.hpp
  \brief Signed capillary curvature on a protected band of AMR leaf cells.
*/
#ifndef HELIOSK_VOF_CURVATURE_HPP
#define HELIOSK_VOF_CURVATURE_HPP

#include <algorithm>
#include <array>
#include <stdexcept>

#include "math/vector.hpp"
#include "vof/mixture_fields.hpp"
#include "vof/paraboloid.hpp"

namespace heliosk
{
namespace vof
{
//! Persistent codes in the curvature_method plot variable.
enum CurvatureMethod : int
{
    NoInterface = -1,
    FullHeight = 0,
    PartialHeight = 1,
    NormalDivergence = 2,
    FacetFit = 3,
    NeighbourExtension = 4
};

namespace plic
{
//---------------------------------------------------------------------------//
/*!
  \brief Integrate one oriented height with a common origin at the cell centre.

  Search independently for the nearest pure endpoint on either side, as in
  Popinet (2009), section 5.1. Do not integrate a second interface behind a
  pure layer. An unbracketed or reversing transition is not a usable height.
*/
template <class View>
KOKKOS_INLINE_FUNCTION bool columnHeight( const View& v, int b, int i, int j,
                                          int k, int axis, int sign, int x,
                                          int y, Scalar& height )
{
    constexpr Scalar tol = 1.e-10;
    const Scalar center = sample( v, b, i, j, k, axis, x, y, 0 );
    height = center - 0.5;
    for ( int side = -1; side <= 1; side += 2 )
    {
        // Along either ray the amount of the opposite phase must vanish.
        Scalar previous = side > 0 ? center : 1 - center;
        for ( int r = 1; r <= 4 && previous > tol; ++r )
        {
            const Scalar c =
                sample( v, b, i, j, k, axis, x, y, side * sign * r );
            const Scalar amount = side > 0 ? c : 1 - c;
            if ( amount > previous + tol )
                return false;
            height += side * amount;
            previous = amount;
        }
        if ( previous > tol )
            return false;
    }
    return true;
}

//---------------------------------------------------------------------------//
/*!
  \brief Height derivatives on a patch of monotone, single-interface columns.

  Orient the column coordinate toward gas. Fit the quadratic cross term by
  least squares to available diagonal heights, with axial derivatives fixed
  by the central cross. A full patch gives the usual centred mixed derivative.
*/
template <class View>
KOKKOS_INLINE_FUNCTION int heightCurvature( const View& v, int b, int i, int j,
                                            int k, int axis, int sign,
                                            Scalar& kappa )
{
    Scalar h[3][3] = {};
    bool valid[3][3] = {};
    for ( int x = -1; x <= 1; ++x )
        for ( int y = -1; y <= 1; ++y )
        {
            const bool ok = columnHeight( v, b, i, j, k, axis, sign, x, y,
                                          h[x + 1][y + 1] );
            if ( !ok && ( x == 0 || y == 0 ) )
                return NormalDivergence;
            valid[x + 1][y + 1] = ok;
        }

    Scalar hx = 0.5 * ( h[2][1] - h[0][1] );
    Scalar hy = 0.5 * ( h[1][2] - h[1][0] );
    Scalar hxx = h[2][1] + h[0][1] - 2 * h[1][1];
    Scalar hyy = h[1][2] + h[1][0] - 2 * h[1][1];
    Scalar hxy = 0;
    int count = 0;
    for ( int x = 0; x <= 2; x += 2 )
        for ( int y = 0; y <= 2; y += 2 )
            if ( valid[x][y] )
            {
                hxy += ( x - 1 ) * ( y - 1 ) *
                       ( h[x][y] - h[x][1] - h[1][y] + h[1][1] );
                ++count;
            }
    if ( count == 0 )
        return NormalDivergence;
    hxy /= count;
    // For a column average H of a smooth graph h in cell units,
    // H = h + (h_xx + h_yy)/24 + higher derivatives. Combine this
    // correction with the centred differences on the second ring.
    // Fall back to the compact stencil if even one column is suspect.
    if ( count == 4 )
    {
        Scalar ring[2][2][3] = {};
        bool smooth = true;
        for ( int axis2 = 0; axis2 < 2 && smooth; ++axis2 )
            for ( int side = -1; side <= 1 && smooth; side += 2 )
                for ( int offset = -1; offset <= 1; ++offset )
                {
                    Scalar& outer = ring[axis2][( side + 1 ) / 2][offset + 1];
                    const int x = axis2 == 0 ? 2 * side : offset;
                    const int y = axis2 == 1 ? 2 * side : offset;
                    const int a = axis2 == 0 ? side : offset;
                    const int t = axis2 == 1 ? side : offset;
                    const Scalar inner = h[a + 1][t + 1];
                    const Scalar middle =
                        axis2 == 0 ? h[1][t + 1] : h[a + 1][1];
                    if ( !columnHeight( v, b, i, j, k, axis, sign, x, y,
                                        outer ) ||
                         Kokkos::fabs( outer - 2 * inner + middle ) > 0.5 )
                    {
                        smooth = false;
                        break;
                    }
                }
        if ( smooth )
        {
            const Scalar dxxx =
                0.5 * ( ring[0][1][1] - ring[0][0][1] ) - 2 * hx;
            const Scalar dyyy =
                0.5 * ( ring[1][1][1] - ring[1][0][1] ) - 2 * hy;
            const Scalar dxxy =
                0.5 * ( h[2][2] + h[0][2] - h[2][0] - h[0][0] ) - 2 * hy;
            const Scalar dxyy =
                0.5 * ( h[2][2] + h[2][0] - h[0][2] - h[0][0] ) - 2 * hx;
            const Scalar dxxxx =
                ring[0][1][1] + ring[0][0][1] - 2 * h[1][1] - 4 * hxx;
            const Scalar dyyyy =
                ring[1][1][1] + ring[1][0][1] - 2 * h[1][1] - 4 * hyy;
            const Scalar dxxyy = h[2][2] + h[2][0] + h[0][2] + h[0][0] -
                                 4 * h[1][1] - 2 * ( hxx + hyy );
            Scalar cross = -4 * hxy;
            for ( int a = 0; a < 2; ++a )
                cross += 0.25 * ( ring[a][1][2] - ring[a][0][2] -
                                  ring[a][1][0] + ring[a][0][0] );
            hx -= ( 5 * dxxx + dxyy ) / 24;
            hy -= ( 5 * dyyy + dxxy ) / 24;
            hxx -= ( 3 * dxxxx + dxxyy ) / 24;
            hyy -= ( 3 * dyyyy + dxxyy ) / 24;
            hxy -= 5 * cross / 24;
        }
    }
    const Scalar q = 1 + hx * hx + hy * hy;
    kappa =
        -( ( 1 + hy * hy ) * hxx - 2 * hx * hy * hxy + ( 1 + hx * hx ) * hyy ) /
        ( q * Kokkos::sqrt( q ) );
    // Reject nonfinite and unresolved curvatures rather than clipping them.
    if ( Kokkos::fabs( kappa ) > 2 || !Kokkos::isfinite( kappa ) )
        return NormalDivergence;
    return count == 4 ? FullHeight : PartialHeight;
}

//---------------------------------------------------------------------------//
//! Try the most normal column first. Retain a partial patch only if no
//! other well-oriented direction has a complete stencil.
template <class View>
KOKKOS_INLINE_FUNCTION int heightPatch( const View& v, int b, int i, int j,
                                        int k, Vector n, Scalar& kappa )
{
    int best = NormalDivergence;
    for ( int pass = 0; pass < 3; ++pass )
    {
        int d = Kokkos::fabs( n[0] ) >= Kokkos::fabs( n[1] ) ? 0 : 1;
        if ( Kokkos::fabs( n[2] ) > Kokkos::fabs( n[d] ) )
            d = 2;
        if ( Kokkos::fabs( n[d] ) < 0.4 )
            break;
        Scalar candidate = 0;
        const int quality = plic::heightCurvature(
            v, b, i, j, k, d, n[d] > 0 ? 1 : -1, candidate );
        if ( quality < best )
        {
            kappa = candidate;
            best = quality;
        }
        if ( best == FullHeight )
            break;
        n[d] = 0;
    }
    return best;
}

//! Last resort for a patch without enough independent facet samples.
template <class View>
KOKKOS_INLINE_FUNCTION Scalar normalDivergence( const View& v, int b, int i,
                                                int j, int k )
{
    Scalar kappa = 0;
    for ( int d = 0; d < 3; ++d )
    {
        const int x = d == 0, y = d == 1, z = d == 2;
        const auto plus =
            plic::unitNormal( plic::youngs( v, b, i + x, j + y, k + z ) );
        const auto minus =
            plic::unitNormal( plic::youngs( v, b, i - x, j - y, k - z ) );
        kappa += 0.5 * ( plus[d] - minus[d] );
    }
    return kappa;
}

} // namespace plic

//---------------------------------------------------------------------------//
//! Pointwise curvature, positive on liquid drops. Four halo layers required.
template <class View>
KOKKOS_INLINE_FUNCTION Scalar curvature( const View& v, int b, int i, int j,
                                         int k, Scalar dx,
                                         int* method = nullptr )
{
    const Vector normal = plic::unitNormal( plic::youngs( v, b, i, j, k ) );
    Scalar kappa = 0;
    int best = plic::heightPatch( v, b, i, j, k, normal, kappa );
    if ( best == NormalDivergence )
    {
        if ( plic::fitParaboloid( v, b, i, j, k, normal, kappa ) )
            best = FacetFit;
        else
            kappa = plic::normalDivergence( v, b, i, j, k );
    }
    if ( method )
        *method = best;
    return kappa / dx;
}

//---------------------------------------------------------------------------//
//! Mixed-cell method counts plus the number of pure cells on aligned jumps.
using CurvatureCounts = std::array<long long, 6>;

//! Prefer complete centred stencils to partial heights and wider facet fits.
//! This ratio is a numerical choice and cancels on homogeneous patches.
KOKKOS_INLINE_FUNCTION Scalar stencilWeight( Scalar method )
{
    if ( method == Scalar( FullHeight ) )
        return 4;
    return method == Scalar( PartialHeight ) || method == Scalar( FacetFit )
               ? 1
               : 0;
}

//! A face-coincident interface can have two pure neighbours and nonzero
//! tangential curvature. Both cells need a height estimate in that case.
KOKKOS_INLINE_FUNCTION bool alignedInterface( const View& q, int b, int i,
                                              int j, int k )
{
    const Scalar opposite = 1 - q( b, i, j, k, 0 );
    for ( int d = 0; d < 3; ++d )
    {
        const int x = d == 0, y = d == 1, z = d == 2;
        if ( q( b, i + x, j + y, k + z, 0 ) == opposite ||
             q( b, i - x, j - y, k - z, 0 ) == opposite )
            return true;
    }
    return false;
}

//---------------------------------------------------------------------------//
/*!
  \brief Combine nearby estimates from the same side of a resolved surface.

  A single non-recursive average uses only height and facet fits. Opposite
  sheet normals, traces and divergence estimates never supply curvature.
  Weight by cut fraction, normal alignment and inverse squared distance.
  No cell fraction or mass flux is altered.
*/
KOKKOS_INLINE_FUNCTION Scalar surfaceCurvature( const View& q,
                                                const View& patch, int b, int i,
                                                int j, int k, int& method )
{
    const Scalar own = patch( b, i, j, k, 0 );
    const Scalar c = q( b, i, j, k, 0 );
    const Vector normal = plic::unitNormal( plic::youngs( q, b, i, j, k ) );
    // Keep some weight on a valid local estimate even at a grazing cut.
    const Scalar weight =
        2 * stencilWeight( method ) * ( 0.05 + 4 * c * ( 1 - c ) );
    Scalar total = weight, sum = own * weight;
    for ( int x = -1; x <= 1; ++x )
        for ( int y = -1; y <= 1; ++y )
            for ( int z = -1; z <= 1; ++z )
            {
                const int d2 = x * x + y * y + z * z;
                if ( !d2 )
                    continue;
                const Scalar f = q( b, i + x, j + y, k + z, 0 );
                if ( !resolvedCut( f ) )
                    continue;
                const Scalar grade = patch( b, i + x, j + y, k + z, 1 );
                if ( stencilWeight( grade ) == 0 )
                    continue;
                const auto n = plic::unitNormal(
                    plic::youngs( q, b, i + x, j + y, k + z ) );
                const Scalar cosine = math::dot( normal, n );
                if ( cosine < 0.5 )
                    continue;
                const Scalar cosine2 = cosine * cosine;
                const Scalar w = stencilWeight( grade ) * 4 * f * ( 1 - f ) *
                                 cosine2 * cosine2 / d2;
                total += w;
                sum += w * patch( b, i + x, j + y, k + z, 0 );
            }
    if ( total <= 0 )
        return own;
    if ( method == NormalDivergence )
        method = NeighbourExtension;
    return sum / total;
}

//---------------------------------------------------------------------------//
/*!
  \brief Owned fit centres and the union of their two-cell PLIC stencils.

  The same physical location may appear at different resolutions in adjacent
  blocks. Key facets by the receiving block and its local ghost coordinates.
  Reuse the allocations, never the geometry, across successive projections.
*/
struct CurvatureStencils
{
    using Cell = Kokkos::Array<int, 4>;
    Kokkos::View<Cell*> centres, cuts;
    Kokkos::View<int****> index;
    Kokkos::View<plic::CellFacet*> facets;
    Kokkos::View<int> count{ "curvature_count" };
};

//---------------------------------------------------------------------------//
/*!
  \brief Estimate raw curvature on owned cells, then average across seams.
  \param patch Raw curvature, raw method and final method for Silo output.
  \return Local counts in history order. Pure cells on jumps are counted
  separately so that the first five bins always sum to the mixed-cell count.
*/
inline CurvatureCounts computeCurvature( MixtureState& state, const Mesh& mesh,
                                         Cells<1>& kappa, Cells<3>& patch,
                                         CurvatureStencils& stencils )
{
    if ( mesh.haloWidth() < 4 )
        throw std::invalid_argument( "VOF curvature needs four halo layers" );
    fillBoundary( state, mesh, true );
    const auto q = state.view();
    const auto h = mesh.blockCellSizes();
    const auto raw = patch.view();
    const auto values = kappa.view();
    const auto n = mesh.blockCells();
    const int blocks = mesh.numLocalBlocks();
    const std::size_t owned = std::size_t( blocks ) * n[0] * n[1] * n[2];
    const auto exec = Kokkos::DefaultExecutionSpace{};
    if ( stencils.centres.extent( 0 ) < owned )
        Kokkos::realloc( Kokkos::WithoutInitializing, stencils.centres, owned );
    const auto centres = stencils.centres;
    const auto count = stencils.count;
    Kokkos::deep_copy( exec, count, 0 );
    Kokkos::parallel_for(
        "vof_height_curvature", cellRange( mesh ),
        KOKKOS_LAMBDA( int b, int i, int j, int k ) {
            const Scalar c = q( b, i, j, k, 0 );
            int method = NoInterface;
            Scalar value = 0;
            if ( ( c > 0 && c < 1 ) || alignedInterface( q, b, i, j, k ) )
            {
                const Vector normal =
                    plic::unitNormal( plic::youngs( q, b, i, j, k ) );
                method = plic::heightPatch( q, b, i, j, k, normal, value );
                if ( method == NormalDivergence )
                    centres( Kokkos::atomic_fetch_add( &count(), 1 ) ) = {
                        b, i, j, k };
            }
            raw( b, i, j, k, 0 ) = value / h( b, 0 );
            raw( b, i, j, k, 1 ) = method;
            raw( b, i, j, k, 2 ) = method;
        } );

    int fits = 0;
    Kokkos::deep_copy( fits, count );
    if ( fits )
    {
        // Each centre can request at most 125 cuts. A shared ghost or
        // owned cell belongs to exactly one index in this block's stencil.
        if ( stencils.index.extent( 0 ) != std::size_t( blocks ) ||
             stencils.index.extent_int( 1 ) != n[0] + 4 ||
             stencils.index.extent_int( 2 ) != n[1] + 4 ||
             stencils.index.extent_int( 3 ) != n[2] + 4 )
            Kokkos::realloc( Kokkos::WithoutInitializing, stencils.index,
                             blocks, n[0] + 4, n[1] + 4, n[2] + 4 );
        const auto index = stencils.index;
        const std::size_t candidates = std::size_t( fits ) * 125;
        const auto capacity = std::min( index.size(), candidates );
        if ( stencils.cuts.extent( 0 ) < capacity )
            Kokkos::realloc( Kokkos::WithoutInitializing, stencils.cuts,
                             capacity );
        const auto cuts = stencils.cuts;
        const int shift = mesh.haloWidth() - 2;
        Kokkos::deep_copy( exec, count, 0 );
        Kokkos::deep_copy( exec, index, 0 );
        Kokkos::parallel_for(
            "vof_collect_facets", candidates, KOKKOS_LAMBDA( std::size_t t ) {
                const auto cell = centres( t / 125 );
                const int b = cell[0], i = cell[1] + int( t / 25 % 5 ) - 2,
                          j = cell[2] + int( t / 5 % 5 ) - 2,
                          k = cell[3] + int( t % 5 ) - 2;
                const Scalar c = q( b, i, j, k, 0 );
                if ( c <= 0 || c >= 1 )
                    return;
                int* id = &index( b, i - shift, j - shift, k - shift );
                if ( Kokkos::atomic_compare_exchange( id, 0, -1 ) == 0 )
                {
                    const int m = Kokkos::atomic_fetch_add( &count(), 1 );
                    cuts( m ) = { b, i, j, k };
                    Kokkos::atomic_store( id, m + 1 );
                }
            } );
        int size = 0;
        Kokkos::deep_copy( size, count );
        if ( stencils.facets.extent_int( 0 ) < size )
            Kokkos::realloc( Kokkos::WithoutInitializing, stencils.facets,
                             size + size / 4 );
        const auto facets = stencils.facets;
        Kokkos::parallel_for(
            "vof_facet_moments", size, KOKKOS_LAMBDA( int m ) {
                const auto cell = cuts( m );
                facets( m ) = plic::reconstructFacet( q, cell[0], cell[1],
                                                      cell[2], cell[3] );
            } );
        Kokkos::parallel_for(
            "vof_paraboloid_curvature", fits, KOKKOS_LAMBDA( int m ) {
                const auto cell = centres( m );
                const int b = cell[0], i = cell[1], j = cell[2], k = cell[3];
                const Vector normal =
                    plic::unitNormal( plic::youngs( q, b, i, j, k ) );
                const auto facet = [&]( int a, int x, int y,
                                        int z ) -> const plic::CellFacet&
                {
                    return facets( index( a, x - shift, y - shift, z - shift ) -
                                   1 );
                };
                Scalar value = 0;
                int method = FacetFit;
                if ( !plic::fitParaboloid( q, b, i, j, k, normal, value,
                                           facet ) )
                {
                    method = NormalDivergence;
                    value = plic::normalDivergence( q, b, i, j, k );
                }
                raw( b, i, j, k, 0 ) = value / h( b, 0 );
                raw( b, i, j, k, 1 ) = method;
                raw( b, i, j, k, 2 ) = method;
            } );
    }
    // The packed field holds the same unfiltered data on either side of
    // a block seam. The second kernel writes only the third component.
    fillBoundary<1>( patch, mesh );
    long long full = 0, partial = 0, divergence = 0, fit = 0, extended = 0,
              aligned = 0;
    Kokkos::parallel_reduce(
        "vof_surface_curvature", cellRange( mesh ),
        KOKKOS_LAMBDA( int b, int i, int j, int k, long long& a, long long& p,
                       long long& f, long long& r, long long& e,
                       long long& s ) {
            int method = static_cast<int>( raw( b, i, j, k, 1 ) );
            values( b, i, j, k, 0 ) = 0;
            if ( method == NoInterface )
                return;
            values( b, i, j, k, 0 ) =
                surfaceCurvature( q, raw, b, i, j, k, method );
            raw( b, i, j, k, 2 ) = method;
            const Scalar c = q( b, i, j, k, 0 );
            if ( c == 0 || c == 1 )
            {
                ++s;
                return;
            }
            a += method == FullHeight;
            p += method == PartialHeight;
            f += method == NormalDivergence;
            r += method == FacetFit;
            e += method == NeighbourExtension;
        },
        full, partial, divergence, fit, extended, aligned );
    return { full, partial, divergence, fit, extended, aligned };
}

//---------------------------------------------------------------------------//
//! One-off curvature evaluation without retaining the local stencils.
inline CurvatureCounts computeCurvature( MixtureState& state, const Mesh& mesh,
                                         Cells<1>& kappa, Cells<3>& patch )
{
    CurvatureStencils stencils;
    return computeCurvature( state, mesh, kappa, patch, stencils );
}

} // namespace vof
} // namespace heliosk

#endif // end HELIOSK_VOF_CURVATURE_HPP

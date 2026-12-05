#ifndef HELIOSK_IBM_STL_SURFACE_HPP
#define HELIOSK_IBM_STL_SURFACE_HPP

#include <array>
#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

#include <ArborX.hpp>
#include <ArborX_Box.hpp>
#include <ArborX_Point.hpp>
#include <ArborX_Ray.hpp>
#include <ArborX_Triangle.hpp>
#include <Kokkos_Core.hpp>

#include "ibm/ibm_config.hpp"
#include "types.hpp"

namespace heliosk
{
namespace ibm
{

//---------------------------------------------------------------------------//
/*!
  \file stl_surface.hpp
  \brief STL surface loader, pseudonormal SDF evaluator, and ArborX BVH queries.

  Loads ASCII/Binary STL files on host, welds coincident vertices into a
  manifold connectivity graph, precomputes face, edge, and angle-weighted vertex
  pseudonormals (Baerentzen & Aanaes 2005), and transfers triangles to Kokkos
  device memory indexed by ArborX::BVH for GPU-friendly nearest-triangle SDF
  and box-triangle intersection queries. Non-watertight meshes automatically use
  multi-ray parity voting via ArborX::Experimental::Ray when enabled.
*/
struct WeldedTriangleMesh
{
    int num_triangles = 0;
    int num_unique_vertices = 0;
    bool is_watertight = false;
    std::array<Scalar, 3> bounds_min{};
    std::array<Scalar, 3> bounds_max{};
    //! Packed (num_triangles * 9): triangle vertex coordinates (a, b, c).
    std::vector<Scalar> vertices;
    //! Packed (num_triangles * 3): unit face normal.
    std::vector<Scalar> face_normals;
    //! Packed (num_triangles * 9): edge pseudonormals (ab, bc, ca).
    std::vector<Scalar> edge_normals;
    //! Packed (num_triangles * 9): angle-weighted vertex pseudonormals (a,b,c).
    std::vector<Scalar> vertex_normals;
};

//! Load ASCII or Binary STL file, weld vertices, and compute pseudonormals.
WeldedTriangleMesh loadStlMesh( const StlSurfaceConfig& cfg );

//! Construct a WeldedTriangleMesh directly from raw triangle vertex tuples.
WeldedTriangleMesh buildWeldedTriangleMesh(
    const std::vector<std::array<Scalar, 9>>& raw_triangles );

//---------------------------------------------------------------------------//
namespace impl
{

template <class Coord>
KOKKOS_INLINE_FUNCTION void closestPointAndZoneOnTriangle(
    const Coord px, const Coord py, const Coord pz, const Coord ax,
    const Coord ay, const Coord az, const Coord bx, const Coord by,
    const Coord bz, const Coord cx, const Coord cy, const Coord cz, Coord& qx,
    Coord& qy, Coord& qz, int& zone ) noexcept
{
    const Coord abx = bx - ax;
    const Coord aby = by - ay;
    const Coord abz = bz - az;

    const Coord acx = cx - ax;
    const Coord acy = cy - ay;
    const Coord acz = cz - az;

    const Coord apx = px - ax;
    const Coord apy = py - ay;
    const Coord apz = pz - az;

    const Coord d1 = abx * apx + aby * apy + abz * apz;
    const Coord d2 = acx * apx + acy * apy + acz * apz;
    if ( d1 <= Coord( 0.0 ) && d2 <= Coord( 0.0 ) )
    {
        qx = ax;
        qy = ay;
        qz = az;
        zone = 1; // vertex A
        return;
    }

    const Coord bpx = px - bx;
    const Coord bpy = py - by;
    const Coord bpz = pz - bz;
    const Coord d3 = abx * bpx + aby * bpy + abz * bpz;
    const Coord d4 = acx * bpx + acy * bpy + acz * bpz;
    if ( d3 >= Coord( 0.0 ) && d4 <= d3 )
    {
        qx = bx;
        qy = by;
        qz = bz;
        zone = 2; // vertex B
        return;
    }

    const Coord cpx = px - cx;
    const Coord cpy = py - cy;
    const Coord cpz = pz - cz;
    const Coord d5 = abx * cpx + aby * cpy + abz * cpz;
    const Coord d6 = acx * cpx + acy * cpy + acz * cpz;
    if ( d6 >= Coord( 0.0 ) && d5 <= d6 )
    {
        qx = cx;
        qy = cy;
        qz = cz;
        zone = 3; // vertex C
        return;
    }

    const Coord vc = d1 * d4 - d3 * d2;
    if ( vc <= Coord( 0.0 ) && d1 >= Coord( 0.0 ) && d3 <= Coord( 0.0 ) )
    {
        const Coord v = d1 / ( d1 - d3 );
        qx = ax + v * abx;
        qy = ay + v * aby;
        qz = az + v * abz;
        zone = 4; // edge AB
        return;
    }

    const Coord vb = d5 * d2 - d1 * d6;
    if ( vb <= Coord( 0.0 ) && d2 >= Coord( 0.0 ) && d6 <= Coord( 0.0 ) )
    {
        const Coord w = d2 / ( d2 - d6 );
        qx = ax + w * acx;
        qy = ay + w * acy;
        qz = az + w * acz;
        zone = 5; // edge CA
        return;
    }

    const Coord va = d3 * d6 - d5 * d4;
    if ( va <= Coord( 0.0 ) && ( d4 - d3 ) >= Coord( 0.0 ) &&
         ( d5 - d6 ) >= Coord( 0.0 ) )
    {
        const Coord w = ( d4 - d3 ) / ( ( d4 - d3 ) + ( d5 - d6 ) );
        qx = bx + w * ( cx - bx );
        qy = by + w * ( cy - by );
        qz = bz + w * ( cz - bz );
        zone = 6; // edge BC
        return;
    }

    const Coord denom = Coord( 1.0 ) / ( va + vb + vc );
    const Coord v = vb * denom;
    const Coord w = vc * denom;
    qx = ax + abx * v + acx * w;
    qy = ay + aby * v + acy * w;
    qz = az + abz * v + acz * w;
    zone = 0; // face interior
}

//---------------------------------------------------------------------------//
//! Exact Akenine-Moller 13-axis SAT intersection between 3D box and triangle.
template <class Coord>
KOKKOS_INLINE_FUNCTION bool
boxIntersectsTriangle3D( const ArborX::Box<3, Coord>& box,
                         const ArborX::Triangle<3, Coord>& tri ) noexcept
{
    const auto& bmin = box.minCorner();
    const auto& bmax = box.maxCorner();

    const Coord cx = Coord( 0.5 ) * ( bmin[0] + bmax[0] );
    const Coord cy = Coord( 0.5 ) * ( bmin[1] + bmax[1] );
    const Coord cz = Coord( 0.5 ) * ( bmin[2] + bmax[2] );

    const Coord hx = Coord( 0.5 ) * ( bmax[0] - bmin[0] );
    const Coord hy = Coord( 0.5 ) * ( bmax[1] - bmin[1] );
    const Coord hz = Coord( 0.5 ) * ( bmax[2] - bmin[2] );

    const Coord v0x = tri.a[0] - cx;
    const Coord v0y = tri.a[1] - cy;
    const Coord v0z = tri.a[2] - cz;

    const Coord v1x = tri.b[0] - cx;
    const Coord v1y = tri.b[1] - cy;
    const Coord v1z = tri.b[2] - cz;

    const Coord v2x = tri.c[0] - cx;
    const Coord v2y = tri.c[1] - cy;
    const Coord v2z = tri.c[2] - cz;

    // 1. Triangle AABB vs box AABB (3 coordinate axes).
    if ( Kokkos::fmax( v0x, Kokkos::fmax( v1x, v2x ) ) < -hx ||
         Kokkos::fmin( v0x, Kokkos::fmin( v1x, v2x ) ) > hx )
        return false;
    if ( Kokkos::fmax( v0y, Kokkos::fmax( v1y, v2y ) ) < -hy ||
         Kokkos::fmin( v0y, Kokkos::fmin( v1y, v2y ) ) > hy )
        return false;
    if ( Kokkos::fmax( v0z, Kokkos::fmax( v1z, v2z ) ) < -hz ||
         Kokkos::fmin( v0z, Kokkos::fmin( v1z, v2z ) ) > hz )
        return false;

    const Coord e0x = v1x - v0x, e0y = v1y - v0y, e0z = v1z - v0z;
    const Coord e1x = v2x - v1x, e1y = v2y - v1y, e1z = v2z - v1z;
    const Coord e2x = v0x - v2x, e2y = v0y - v2y, e2z = v0z - v2z;

    // 2. 9 edge cross-product axes.
    auto axisTest = [&]( const Coord ax, const Coord ay, const Coord az )
    {
        const Coord p0 = ax * v0x + ay * v0y + az * v0z;
        const Coord p1 = ax * v1x + ay * v1y + az * v1z;
        const Coord p2 = ax * v2x + ay * v2y + az * v2z;
        const Coord rad = hx * Kokkos::fabs( ax ) + hy * Kokkos::fabs( ay ) +
                          hz * Kokkos::fabs( az );
        const Coord pmin = Kokkos::fmin( p0, Kokkos::fmin( p1, p2 ) );
        const Coord pmax = Kokkos::fmax( p0, Kokkos::fmax( p1, p2 ) );
        return !( pmin > rad || pmax < -rad );
    };

    if ( !axisTest( Coord( 0.0 ), -e0z, e0y ) )
        return false;
    if ( !axisTest( Coord( 0.0 ), -e1z, e1y ) )
        return false;
    if ( !axisTest( Coord( 0.0 ), -e2z, e2y ) )
        return false;

    if ( !axisTest( e0z, Coord( 0.0 ), -e0x ) )
        return false;
    if ( !axisTest( e1z, Coord( 0.0 ), -e1x ) )
        return false;
    if ( !axisTest( e2z, Coord( 0.0 ), -e2x ) )
        return false;

    if ( !axisTest( -e0y, e0x, Coord( 0.0 ) ) )
        return false;
    if ( !axisTest( -e1y, e1x, Coord( 0.0 ) ) )
        return false;
    if ( !axisTest( -e2y, e2x, Coord( 0.0 ) ) )
        return false;

    // 3. Triangle face normal axis.
    const Coord nx = e0y * e1z - e0z * e1y;
    const Coord ny = e0z * e1x - e0x * e1z;
    const Coord nz = e0x * e1y - e0y * e1x;
    const Coord rad = hx * Kokkos::fabs( nx ) + hy * Kokkos::fabs( ny ) +
                      hz * Kokkos::fabs( nz );
    const Coord d = nx * v0x + ny * v0y + nz * v0z;
    if ( Kokkos::fabs( d ) > rad )
        return false;

    return true;
}


/*! \brief ArborX nearest-triangle query callback: exact closest point,
 *  pseudo-normal sign, and outputs. Functor because nvcc extended lambdas
 *  are banned as ArborX callbacks (host-side introspection and generic
 *  lambda restrictions).
 */
template <class TriView, class FNView, class ENView, class VNView,
          class DistView, class SignView, class CPView, class PNView>
struct TriNearestCallback
{
    TriView tri_v;
    FNView fn_v;
    ENView en_v;
    VNView vn_v;
    DistView dist_out;
    SignView signs;
    CPView closest_pts;
    PNView pseudo_norms;

    template <class Pred, class Prim>
    KOKKOS_INLINE_FUNCTION void operator()( const Pred& predicate,
                                            const Prim& leaf ) const
    {
        const int q = ArborX::getData( predicate );
        const auto& pt = ArborX::getGeometry( predicate );
        const int tid = leaf.index;
        const auto& tri = tri_v( tid );

        Scalar qx, qy, qz;
        int zone = 0;
        impl::closestPointAndZoneOnTriangle(
            pt[0], pt[1], pt[2], tri.a[0], tri.a[1], tri.a[2], tri.b[0],
            tri.b[1], tri.b[2], tri.c[0], tri.c[1], tri.c[2], qx, qy, qz,
            zone );

        Scalar nx = Scalar( 0.0 ), ny = Scalar( 0.0 ), nz = Scalar( 0.0 );
        if ( zone == 0 )
        {
            nx = fn_v( tid, 0 );
            ny = fn_v( tid, 1 );
            nz = fn_v( tid, 2 );
        }
        else if ( zone <= 3 )
        {
            const int v = zone - 1;
            nx = vn_v( tid, v, 0 );
            ny = vn_v( tid, v, 1 );
            nz = vn_v( tid, v, 2 );
        }
        else
        {
            const int e = ( zone == 4 ) ? 0 : ( ( zone == 6 ) ? 1 : 2 );
            nx = en_v( tid, e, 0 );
            ny = en_v( tid, e, 1 );
            nz = en_v( tid, e, 2 );
        }

        const Scalar dx = pt[0] - qx;
        const Scalar dy = pt[1] - qy;
        const Scalar dz = pt[2] - qz;
        const Scalar dist = Kokkos::sqrt( dx * dx + dy * dy + dz * dz );
        const Scalar dot = dx * nx + dy * ny + dz * nz;

        dist_out( q ) = dist;
        signs( q ) = ( dot >= Scalar( 0.0 ) ) ? 1 : -1;
        closest_pts( q, 0 ) = qx;
        closest_pts( q, 1 ) = qy;
        closest_pts( q, 2 ) = qz;
        pseudo_norms( q, 0 ) = nx;
        pseudo_norms( q, 1 ) = ny;
        pseudo_norms( q, 2 ) = nz;
    }
};

//! Ray-parity hit counter callback for non-watertight sign determination.
template <class HitView>
struct RayHitCountCallback
{
    HitView hit_counts;

    template <class Pred, class Prim>
    KOKKOS_INLINE_FUNCTION void operator()( const Pred& predicate,
                                            const Prim& /*leaf*/ ) const
    {
        const int rid = ArborX::getData( predicate );
        hit_counts( rid ) += 1;
    }
};

//! Box-vs-triangle exact intersect test with early-exit traversal control.
template <class TriView, class HitView>
struct BoxTriIntersectCallback
{
    TriView tri_v;
    HitView hits;

    template <class Pred, class Prim>
    KOKKOS_INLINE_FUNCTION auto operator()( const Pred& predicate,
                                            const Prim& leaf ) const
    {
        const int q = ArborX::getData( predicate );
        const auto& qbox = ArborX::getGeometry( predicate );
        if ( impl::boxIntersectsTriangle3D( qbox, tri_v( leaf.index ) ) )
        {
            hits( q ) = 1;
            return ArborX::CallbackTreeTraversalControl::early_exit;
        }
        return ArborX::CallbackTreeTraversalControl::normal_continuation;
    }
};

} // namespace impl

//---------------------------------------------------------------------------//
/*!
  \brief Device-accelerated STL triangle mesh for signed distance and box
  intersection queries.
*/
template <class MemorySpace = Kokkos::DefaultExecutionSpace::memory_space>
class StlSurface
{
  public:
    using memory_space = MemorySpace;
    using execution_space = typename MemorySpace::execution_space;
    using tri_prim_type =
        ArborX::PairValueIndex<ArborX::Triangle<3, Scalar>, int>;
    using box_prim_type = ArborX::PairValueIndex<ArborX::Box<3, Scalar>, int>;
    using tri_bvh_type =
        ArborX::BoundingVolumeHierarchy<MemorySpace, tri_prim_type>;
    using box_bvh_type =
        ArborX::BoundingVolumeHierarchy<MemorySpace, box_prim_type>;

    StlSurface() = default;

    explicit StlSurface( const StlSurfaceConfig& cfg )
        : _invert( cfg.invert )
        , _slice_z( cfg.slice_z )
        , _ray_sign_fallback( cfg.ray_sign_fallback )
    {
        initializeFromMesh( loadStlMesh( cfg ) );
    }

    StlSurface( const WeldedTriangleMesh& mesh, const bool invert = false,
                const Scalar slice_z = Scalar( 0.0 ),
                const bool ray_sign_fallback = true )
        : _invert( invert )
        , _slice_z( slice_z )
        , _ray_sign_fallback( ray_sign_fallback )
    {
        initializeFromMesh( mesh );
    }

    int numTriangles() const noexcept { return _num_triangles; }
    int numUniqueVertices() const noexcept { return _num_unique_vertices; }
    bool isWatertight() const noexcept { return _is_watertight; }
    bool isInverted() const noexcept { return _invert; }
    Scalar sliceZ() const noexcept { return _slice_z; }

    const std::array<Scalar, 3>& boundsMin() const noexcept
    {
        return _bounds_min;
    }
    const std::array<Scalar, 3>& boundsMax() const noexcept
    {
        return _bounds_max;
    }

    //-----------------------------------------------------------------------//
    //! Evaluate signed distance and outward unit normal at 3D points on device.
    template <class PointsView, class PhiView, class NormalsView>
    void evaluateSignedDistance3D( const PointsView& points, const PhiView& phi,
                                   const NormalsView& normals ) const
    {
        const int npts = static_cast<int>( points.extent( 0 ) );
        if ( npts == 0 || _num_triangles == 0 )
            return;

        execution_space exec{};
        Kokkos::View<ArborX::Point<3, Scalar>*, MemorySpace> qpts(
            Kokkos::view_alloc( Kokkos::WithoutInitializing,
                                "stl_query_points" ),
            npts );
        Kokkos::parallel_for(
            "stl_pack_query_points",
            Kokkos::RangePolicy<execution_space>( exec, 0, npts ),
            KOKKOS_LAMBDA( const int q ) {
                qpts( q ) = ArborX::Point<3, Scalar>{
                    points( q, 0 ), points( q, 1 ), points( q, 2 ) };
            } );

        Kokkos::View<Scalar*, MemorySpace> dist_out(
            Kokkos::view_alloc( Kokkos::WithoutInitializing,
                                "stl_nearest_dist" ),
            npts );
        Kokkos::View<int*, MemorySpace> signs(
            Kokkos::view_alloc( Kokkos::WithoutInitializing, "stl_signs" ),
            npts );
        Kokkos::View<Scalar* [3], MemorySpace> closest_pts(
            Kokkos::view_alloc( Kokkos::WithoutInitializing,
                                "stl_closest_pts" ),
            npts );
        Kokkos::View<Scalar* [3], MemorySpace> pseudo_norms(
            Kokkos::view_alloc( Kokkos::WithoutInitializing,
                                "stl_pseudo_norms" ),
            npts );

        auto tri_view = _triangles;
        auto fn_view = _face_normals;
        auto en_view = _edge_normals;
        auto vn_view = _vertex_normals;

        _tri_bvh.query(
            exec,
            ArborX::Experimental::attach_indices(
                ArborX::Experimental::make_nearest( qpts, 1 ) ),
            impl::TriNearestCallback{ tri_view, fn_view, en_view, vn_view,
                                      dist_out, signs, closest_pts,
                                      pseudo_norms } );

        // Fallback to multi-ray parity sign determination for non-watertight
        // meshes when requested.
        if ( !_is_watertight && _ray_sign_fallback )
        {
            Kokkos::View<ArborX::Experimental::Ray<Scalar>*, MemorySpace> rays(
                Kokkos::view_alloc( Kokkos::WithoutInitializing,
                                    "stl_parity_rays" ),
                3 * npts );
            Kokkos::View<int*, MemorySpace> hit_counts( "stl_ray_hits",
                                                        3 * npts );
            Kokkos::parallel_for(
                "stl_build_parity_rays",
                Kokkos::RangePolicy<execution_space>( exec, 0, npts ),
                KOKKOS_LAMBDA( const int q ) {
                    const ArborX::Point<3, Scalar> o = qpts( q );
                    rays( 3 * q + 0 ) = ArborX::Experimental::Ray<Scalar>(
                        o,
                        { Scalar( 1.0 ), Scalar( 0.137 ), Scalar( 0.293 ) } );
                    rays( 3 * q + 1 ) = ArborX::Experimental::Ray<Scalar>(
                        o,
                        { Scalar( 0.271 ), Scalar( 1.0 ), Scalar( 0.191 ) } );
                    rays( 3 * q + 2 ) = ArborX::Experimental::Ray<Scalar>(
                        o,
                        { Scalar( 0.163 ), Scalar( 0.317 ), Scalar( 1.0 ) } );
                } );

            _tri_bvh.query(
                exec,
                ArborX::Experimental::attach_indices(
                    ArborX::Experimental::make_intersects( rays ) ),
                impl::RayHitCountCallback{ hit_counts } );

            Kokkos::parallel_for(
                "stl_ray_parity_vote",
                Kokkos::RangePolicy<execution_space>( exec, 0, npts ),
                KOKKOS_LAMBDA( const int q ) {
                    const int odd0 = hit_counts( 3 * q + 0 ) & 1;
                    const int odd1 = hit_counts( 3 * q + 1 ) & 1;
                    const int odd2 = hit_counts( 3 * q + 2 ) & 1;
                    signs( q ) = ( odd0 + odd1 + odd2 >= 2 ) ? -1 : 1;
                } );
        }

        const Scalar inv_sgn = _invert ? Scalar( -1.0 ) : Scalar( 1.0 );
        const Scalar zero_tol = Scalar( 1.0e-13 ) * _diag_scale;

        Kokkos::parallel_for(
            "stl_finalize_sdf",
            Kokkos::RangePolicy<execution_space>( exec, 0, npts ),
            KOKKOS_LAMBDA( const int q ) {
                const Scalar sgn = static_cast<Scalar>( signs( q ) ) * inv_sgn;
                const Scalar dist = dist_out( q );
                phi( q ) = sgn * dist;

                Scalar nx, ny, nz;
                if ( dist > zero_tol )
                {
                    const Scalar inv_d = Scalar( 1.0 ) / dist;
                    nx = sgn * ( qpts( q )[0] - closest_pts( q, 0 ) ) * inv_d;
                    ny = sgn * ( qpts( q )[1] - closest_pts( q, 1 ) ) * inv_d;
                    nz = sgn * ( qpts( q )[2] - closest_pts( q, 2 ) ) * inv_d;
                }
                else
                {
                    nx = inv_sgn * pseudo_norms( q, 0 );
                    ny = inv_sgn * pseudo_norms( q, 1 );
                    nz = inv_sgn * pseudo_norms( q, 2 );
                }
                normals( q, 0 ) = nx;
                normals( q, 1 ) = ny;
                normals( q, 2 ) = nz;
            } );
    }

    //-----------------------------------------------------------------------//
    //! Dimension-generic SDF evaluation (in 2D slices the 3D STL at slice_z).
    template <std::size_t NSD, class PointsView, class PhiView,
              class NormalsView>
    void evaluateSignedDistance( const PointsView& points, const PhiView& phi,
                                 const NormalsView& normals ) const
    {
        #if HELIOSK_DIM == 3
            evaluateSignedDistance3D( points, phi, normals );
        #else
            const int npts = static_cast<int>( points.extent( 0 ) );
            if ( npts == 0 || _num_triangles == 0 )
                return;

            execution_space exec{};
            Kokkos::View<Scalar* [3], MemorySpace> pts3(
                Kokkos::view_alloc( Kokkos::WithoutInitializing,
                                    "stl_slice_pts3" ),
                npts );
            Kokkos::View<Scalar* [3], MemorySpace> norms3(
                Kokkos::view_alloc( Kokkos::WithoutInitializing,
                                    "stl_slice_norms3" ),
                npts );
            const Scalar z0 = _slice_z;
            Kokkos::parallel_for(
                "stl_lift_2d_points",
                Kokkos::RangePolicy<execution_space>( exec, 0, npts ),
                KOKKOS_LAMBDA( const int q ) {
                    pts3( q, 0 ) = points( q, 0 );
                    pts3( q, 1 ) = points( q, 1 );
                    pts3( q, 2 ) = z0;
                } );

            evaluateSignedDistance3D( pts3, phi, norms3 );

            Kokkos::parallel_for(
                "stl_project_2d_normals",
                Kokkos::RangePolicy<execution_space>( exec, 0, npts ),
                KOKKOS_LAMBDA( const int q ) {
                    const Scalar nx = norms3( q, 0 );
                    const Scalar ny = norms3( q, 1 );
                    const Scalar mag = Kokkos::sqrt( nx * nx + ny * ny );
                    if ( mag > Scalar( 1.0e-14 ) )
                    {
                        normals( q, 0 ) = nx / mag;
                        normals( q, 1 ) = ny / mag;
                    }
                    else
                    {
                        normals( q, 0 ) = Scalar( 1.0 );
                        normals( q, 1 ) = Scalar( 0.0 );
                    }
                } );
        #endif
    }

    //-----------------------------------------------------------------------//
    //! Mark 1 in hits(q) for each query box intersecting any STL triangle.
    template <std::size_t NSD, class BoxesView, class HitsView>
    void intersectsBoxes( const BoxesView& boxes_min_max,
                          const HitsView& hits ) const
    {
        const int nboxes = static_cast<int>( boxes_min_max.extent( 0 ) );
        if ( nboxes == 0 || _num_triangles == 0 )
            return;

        execution_space exec{};
        Kokkos::View<ArborX::Box<3, Scalar>*, MemorySpace> qboxes(
            Kokkos::view_alloc( Kokkos::WithoutInitializing,
                                "stl_query_boxes" ),
            nboxes );
        const Scalar z0 = _slice_z;
        const Scalar slab_eps = Scalar( 1.0e-10 ) * _diag_scale;

        Kokkos::parallel_for(
            "stl_pack_query_boxes",
            Kokkos::RangePolicy<execution_space>( exec, 0, nboxes ),
            KOKKOS_LAMBDA( const int q ) {
                #if HELIOSK_DIM == 3
                    qboxes( q ) = ArborX::Box<3, Scalar>{
                        { boxes_min_max( q, 0 ), boxes_min_max( q, 1 ),
                          boxes_min_max( q, 2 ) },
                        { boxes_min_max( q, 3 ), boxes_min_max( q, 4 ),
                          boxes_min_max( q, 5 ) } };
                #else
                    qboxes( q ) = ArborX::Box<3, Scalar>{
                        { boxes_min_max( q, 0 ), boxes_min_max( q, 1 ),
                          z0 - slab_eps },
                        { boxes_min_max( q, 2 ), boxes_min_max( q, 3 ),
                          z0 + slab_eps } };
                #endif
            } );

        auto tri_view = _triangles;
        _box_bvh.query(
            exec,
            ArborX::Experimental::attach_indices(
                ArborX::Experimental::make_intersects( qboxes ) ),
            impl::BoxTriIntersectCallback{ tri_view, hits } );
    }

  private:
    void initializeFromMesh( const WeldedTriangleMesh& mesh )
    {
        _num_triangles = mesh.num_triangles;
        _num_unique_vertices = mesh.num_unique_vertices;
        _is_watertight = mesh.is_watertight;
        _bounds_min = mesh.bounds_min;
        _bounds_max = mesh.bounds_max;

        const Scalar dx = _bounds_max[0] - _bounds_min[0];
        const Scalar dy = _bounds_max[1] - _bounds_min[1];
        const Scalar dz = _bounds_max[2] - _bounds_min[2];
        _diag_scale = std::max( Scalar( 1.0e-12 ),
                                std::sqrt( dx * dx + dy * dy + dz * dz ) );

        if ( _num_triangles == 0 )
            return;

        _triangles = Kokkos::View<ArborX::Triangle<3, Scalar>*, MemorySpace>(
            "stl_triangles", _num_triangles );
        _face_normals = Kokkos::View<Scalar* [3], MemorySpace>(
            "stl_face_normals", _num_triangles );
        _edge_normals = Kokkos::View<Scalar* [3][3], MemorySpace>(
            "stl_edge_normals", _num_triangles );
        _vertex_normals = Kokkos::View<Scalar* [3][3], MemorySpace>(
            "stl_vertex_normals", _num_triangles );

        auto h_tri = Kokkos::create_mirror_view( _triangles );
        auto h_fn = Kokkos::create_mirror_view( _face_normals );
        auto h_en = Kokkos::create_mirror_view( _edge_normals );
        auto h_vn = Kokkos::create_mirror_view( _vertex_normals );

        Kokkos::View<tri_prim_type*, MemorySpace> tri_prims( "stl_tri_prims",
                                                             _num_triangles );
        Kokkos::View<box_prim_type*, MemorySpace> box_prims( "stl_box_prims",
                                                             _num_triangles );
        auto h_tri_prims = Kokkos::create_mirror_view( tri_prims );
        auto h_box_prims = Kokkos::create_mirror_view( box_prims );

        for ( int t = 0; t < _num_triangles; ++t )
        {
            const Scalar* v = &mesh.vertices[9 * t];
            const ArborX::Point<3, Scalar> a{ v[0], v[1], v[2] };
            const ArborX::Point<3, Scalar> b{ v[3], v[4], v[5] };
            const ArborX::Point<3, Scalar> c{ v[6], v[7], v[8] };
            const ArborX::Triangle<3, Scalar> tri{ a, b, c };
            h_tri( t ) = tri;
            h_tri_prims( t ) = tri_prim_type{ tri, t };

            ArborX::Point<3, Scalar> bmin{ std::min( { v[0], v[3], v[6] } ),
                                           std::min( { v[1], v[4], v[7] } ),
                                           std::min( { v[2], v[5], v[8] } ) };
            ArborX::Point<3, Scalar> bmax{ std::max( { v[0], v[3], v[6] } ),
                                           std::max( { v[1], v[4], v[7] } ),
                                           std::max( { v[2], v[5], v[8] } ) };
            h_box_prims( t ) =
                box_prim_type{ ArborX::Box<3, Scalar>{ bmin, bmax }, t };

            for ( int d = 0; d < 3; ++d )
                h_fn( t, d ) = mesh.face_normals[3 * t + d];

            for ( int k = 0; k < 3; ++k )
                for ( int d = 0; d < 3; ++d )
                {
                    h_en( t, k, d ) = mesh.edge_normals[9 * t + 3 * k + d];
                    h_vn( t, k, d ) = mesh.vertex_normals[9 * t + 3 * k + d];
                }
        }

        Kokkos::deep_copy( _triangles, h_tri );
        Kokkos::deep_copy( _face_normals, h_fn );
        Kokkos::deep_copy( _edge_normals, h_en );
        Kokkos::deep_copy( _vertex_normals, h_vn );
        Kokkos::deep_copy( tri_prims, h_tri_prims );
        Kokkos::deep_copy( box_prims, h_box_prims );

        execution_space exec{};
        _tri_bvh = tri_bvh_type( exec, tri_prims );
        _box_bvh = box_bvh_type( exec, box_prims );
    }

    int _num_triangles = 0;
    int _num_unique_vertices = 0;
    bool _is_watertight = false;
    bool _invert = false;
    Scalar _slice_z = Scalar( 0.0 );
    bool _ray_sign_fallback = true;
    Scalar _diag_scale = Scalar( 1.0 );
    std::array<Scalar, 3> _bounds_min{};
    std::array<Scalar, 3> _bounds_max{};

    Kokkos::View<ArborX::Triangle<3, Scalar>*, MemorySpace> _triangles;
    Kokkos::View<Scalar* [3], MemorySpace> _face_normals;
    Kokkos::View<Scalar* [3][3], MemorySpace> _edge_normals;
    Kokkos::View<Scalar* [3][3], MemorySpace> _vertex_normals;
    tri_bvh_type _tri_bvh;
    box_bvh_type _box_bvh;
};

} // namespace ibm
} // namespace heliosk

#endif // end HELIOSK_IBM_STL_SURFACE_HPP

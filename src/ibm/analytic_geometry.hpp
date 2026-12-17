#ifndef HELIOSK_IBM_ANALYTIC_GEOMETRY_HPP
#define HELIOSK_IBM_ANALYTIC_GEOMETRY_HPP

#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

#include <Kokkos_Core.hpp>

#include "ibm/bounding_volume_hierarchy.hpp"
#include "ibm/ibm_config.hpp"
#include "types.hpp"

namespace heliosk
{
namespace ibm
{

//---------------------------------------------------------------------------//
/*!
  \file analytic_geometry.hpp
  \brief Device queries for particle clouds and analytic immersed boundaries.
*/

//---------------------------------------------------------------------------//
//! Bounded N-spheres indexed by their axis-aligned bounds.
template <std::size_t NumDim,
          class MemorySpace = Kokkos::DefaultExecutionSpace::memory_space>
class ParticleCloud
{
  public:
    static constexpr std::size_t num_space_dim = NumDim;
    static constexpr int dim_int = static_cast<int>( NumDim );
    using memory_space = MemorySpace;
    using execution_space = typename MemorySpace::execution_space;
    using bvh_type = impl::BoundingVolumeHierarchy<dim_int, MemorySpace>;
    using box_type = typename bvh_type::box_type;
    using point_type = typename bvh_type::point_type;

    struct Sphere
    {
        point_type center;
        Scalar radius;

        KOKKOS_INLINE_FUNCTION Scalar
        centerDistance( const point_type& p ) const
        {
            Scalar sum = 0;
            for ( int d = 0; d < dim_int; ++d )
            {
                const Scalar dx = p[d] - center[d];
                sum += dx * dx;
            }
            return Kokkos::sqrt( sum );
        }

        KOKKOS_INLINE_FUNCTION bool cuts( const box_type& box ) const
        {
            // A box entirely inside the solid does not touch its surface.
            const Scalar r2 = radius * radius;
            if ( box.distanceSquared( center ) > r2 )
                return false;
            Scalar far2 = 0;
            for ( int d = 0; d < dim_int; ++d )
            {
                const Scalar dx =
                    Kokkos::max( Kokkos::abs( center[d] - box.low[d] ),
                                 Kokkos::abs( center[d] - box.high[d] ) );
                far2 += dx * dx;
            }
            return far2 >= r2;
        }
    };

    ParticleCloud() = default;

    explicit ParticleCloud( const std::vector<SphereConfig>& particles )
    {
        buildFromConfigs( particles );
    }

    int numParticles() const noexcept { return _spheres.extent_int( 0 ); }
    bool empty() const noexcept { return numParticles() == 0; }

    void buildFromConfigs( const std::vector<SphereConfig>& particles )
    {
        _spheres = Kokkos::View<Sphere*, MemorySpace>( "ibm_particles",
                                                       particles.size() );
        auto host = Kokkos::create_mirror_view( _spheres );
        std::vector<box_type> bounds( particles.size() );
        for ( std::size_t i = 0; i < particles.size(); ++i )
        {
            const auto& s = particles[i];
            host( i ).radius = s.radius;
            for ( int d = 0; d < dim_int; ++d )
            {
                host( i ).center[d] = s.center[d];
                bounds[i].low[d] = s.center[d] - s.radius;
                bounds[i].high[d] = s.center[d] + s.radius;
            }
        }
        Kokkos::deep_copy( _spheres, host );
        _tree.build( bounds );
    }

    //-----------------------------------------------------------------------//
    //! Evaluate exact minimum signed distance and outward unit normal.
    template <class PointsView, class PhiView, class NormalsView>
    void evaluateSignedDistance( const PointsView& points, const PhiView& phi,
                                 const NormalsView& normals ) const
    {
        if ( empty() || points.extent( 0 ) == 0 )
            return;
        const auto tree = _tree;
        const auto spheres = _spheres;
        Kokkos::parallel_for(
            "ibm_particle_distance",
            Kokkos::RangePolicy<execution_space>( 0, points.extent( 0 ) ),
            KOKKOS_LAMBDA( const int q ) {
                point_type p{};
                for ( int d = 0; d < dim_int; ++d )
                    p[d] = points( q, d );
                Scalar best;
                const int i = tree.nearest(
                    p,
                    [&]( int j )
                    {
                        const auto& s = spheres( j );
                        return s.centerDistance( p ) - s.radius;
                    },
                    best );
                phi( q ) = best;
                const auto& sphere = spheres( i );
                const Scalar dist = sphere.centerDistance( p );
                for ( int d = 0; d < dim_int; ++d )
                    normals( q, d ) = dist > Scalar( 1.0e-14 )
                                          ? ( p[d] - sphere.center[d] ) / dist
                                          : Scalar( d == 0 );
            } );
    }

    //-----------------------------------------------------------------------//
    //! Preserve existing scene hits and mark boxes touching a particle surface.
    template <class BoxesView, class HitsView>
    void intersectsBoxes( const BoxesView& boxes_min_max,
                          const HitsView& hits ) const
    {
        if ( empty() || boxes_min_max.extent( 0 ) == 0 )
            return;
        const auto tree = _tree;
        const auto spheres = _spheres;
        Kokkos::parallel_for(
            "ibm_particle_intersections",
            Kokkos::RangePolicy<execution_space>( 0,
                                                  boxes_min_max.extent( 0 ) ),
            KOKKOS_LAMBDA( const int q ) {
                box_type box{};
                for ( int d = 0; d < dim_int; ++d )
                {
                    box.low[d] = boxes_min_max( q, d );
                    box.high[d] = boxes_min_max( q, dim_int + d );
                }
                if ( tree.visit( [&]( const box_type& bounds )
                                 { return box.intersects( bounds ); },
                                 [&]( int i )
                                 { return spheres( i ).cuts( box ); } ) )
                    hits( q ) = 1;
            } );
    }

  private:
    Kokkos::View<Sphere*, MemorySpace> _spheres;
    bvh_type _tree;
};

//---------------------------------------------------------------------------//
//! Device-resident analytical boxes, cylinders, and inverted sphere cavities.
template <std::size_t NumDim,
          class MemorySpace = Kokkos::DefaultExecutionSpace::memory_space>
class AnalyticShapes
{
  public:
    static constexpr std::size_t num_space_dim = NumDim;
    static constexpr int dim_int = static_cast<int>( NumDim );
    using memory_space = MemorySpace;
    using execution_space = typename MemorySpace::execution_space;

    struct DeviceBox
    {
        Scalar center[dim_int]{};
        Scalar half_ext[dim_int]{};
        int invert = 0;
    };

    struct DeviceCylinder
    {
        Scalar center[3]{};
        int axis = 2;
        Scalar radius = Scalar( 0.0 );
        Scalar half_height = Scalar( 0.0 );
        int invert = 0;
    };

    struct DeviceInvertedSphere
    {
        Scalar center[dim_int]{};
        Scalar radius = Scalar( 0.0 );
    };

    AnalyticShapes() = default;

    AnalyticShapes( const std::vector<BoxConfig>& boxes,
                    const std::vector<CylinderConfig>& cylinders,
                    const std::vector<SphereConfig>& inverted_spheres )
    {
        build( boxes, cylinders, inverted_spheres );
    }

    bool empty() const noexcept
    {
        return _num_boxes == 0 && _num_cylinders == 0 &&
               _num_inverted_spheres == 0;
    }

    void build( const std::vector<BoxConfig>& boxes,
                const std::vector<CylinderConfig>& cylinders,
                const std::vector<SphereConfig>& inverted_spheres )
    {
        _num_boxes = static_cast<int>( boxes.size() );
        _num_cylinders = static_cast<int>( cylinders.size() );
        _num_inverted_spheres = static_cast<int>( inverted_spheres.size() );

        if ( _num_boxes > 0 )
        {
            _boxes = Kokkos::View<DeviceBox*, MemorySpace>( "ibm_boxes",
                                                            _num_boxes );
            auto h = Kokkos::create_mirror_view( _boxes );
            for ( int b = 0; b < _num_boxes; ++b )
            {
                for ( int d = 0; d < dim_int; ++d )
                {
                    h( b ).center[d] =
                        Scalar( 0.5 ) * ( boxes[b].low[d] + boxes[b].high[d] );
                    h( b ).half_ext[d] =
                        Scalar( 0.5 ) * ( boxes[b].high[d] - boxes[b].low[d] );
                }
                h( b ).invert = boxes[b].invert ? 1 : 0;
            }
            Kokkos::deep_copy( _boxes, h );
        }
        else
        {
            _boxes = Kokkos::View<DeviceBox*, MemorySpace>{};
        }

        if ( _num_cylinders > 0 )
        {
            _cylinders = Kokkos::View<DeviceCylinder*, MemorySpace>(
                "ibm_cylinders", _num_cylinders );
            auto h = Kokkos::create_mirror_view( _cylinders );
            for ( int c = 0; c < _num_cylinders; ++c )
            {
                for ( int d = 0; d < 3; ++d )
                    h( c ).center[d] = cylinders[c].center[d];
                h( c ).axis = std::clamp( cylinders[c].axis, 0, 2 );
                h( c ).radius = cylinders[c].radius;
                h( c ).half_height = cylinders[c].half_height;
                h( c ).invert = cylinders[c].invert ? 1 : 0;
            }
            Kokkos::deep_copy( _cylinders, h );
        }
        else
        {
            _cylinders = Kokkos::View<DeviceCylinder*, MemorySpace>{};
        }

        if ( _num_inverted_spheres > 0 )
        {
            _inverted_spheres =
                Kokkos::View<DeviceInvertedSphere*, MemorySpace>(
                    "ibm_inv_spheres", _num_inverted_spheres );
            auto h = Kokkos::create_mirror_view( _inverted_spheres );
            for ( int s = 0; s < _num_inverted_spheres; ++s )
            {
                for ( int d = 0; d < dim_int; ++d )
                    h( s ).center[d] = inverted_spheres[s].center[d];
                h( s ).radius = inverted_spheres[s].radius;
            }
            Kokkos::deep_copy( _inverted_spheres, h );
        }
        else
        {
            _inverted_spheres =
                Kokkos::View<DeviceInvertedSphere*, MemorySpace>{};
        }
    }

    //-----------------------------------------------------------------------//
    template <class PointsView, class PhiView, class NormalsView>
    void evaluateSignedDistance( const PointsView& points, const PhiView& phi,
                                 const NormalsView& normals ) const
    {
        const int npts = static_cast<int>( points.extent( 0 ) );
        if ( npts == 0 || empty() )
            return;

        auto boxes_v = _boxes;
        auto cyls_v = _cylinders;
        auto invs_v = _inverted_spheres;
        const int nbox = _num_boxes;
        const int ncyl = _num_cylinders;
        const int ninv = _num_inverted_spheres;

        execution_space exec{};
        Kokkos::parallel_for(
            "analytic_shapes_sdf",
            Kokkos::RangePolicy<execution_space>( exec, 0, npts ),
            KOKKOS_LAMBDA( const int q ) {
                Scalar best_phi = Scalar( 1.0e30 );
                Scalar best_n[dim_int]{};
                best_n[0] = Scalar( 1.0 );

                // Boxes.
                for ( int b = 0; b < nbox; ++b )
                {
                    const auto& bx = boxes_v( b );
                    Scalar dx[dim_int]{};
                    Scalar qv[dim_int]{};
                    Scalar out2 = Scalar( 0.0 );
                    Scalar max_q = Scalar( -1.0e30 );
                    int max_axis = 0;
                    for ( int d = 0; d < dim_int; ++d )
                    {
                        dx[d] = points( q, d ) - bx.center[d];
                        qv[d] = Kokkos::fabs( dx[d] ) - bx.half_ext[d];
                        const Scalar p = Kokkos::fmax( qv[d], Scalar( 0.0 ) );
                        out2 += p * p;
                        if ( qv[d] > max_q )
                        {
                            max_q = qv[d];
                            max_axis = d;
                        }
                    }
                    const Scalar d_out = Kokkos::sqrt( out2 );
                    const Scalar d_in = Kokkos::fmin( max_q, Scalar( 0.0 ) );
                    Scalar sd = d_out + d_in;
                    Scalar nloc[dim_int]{};
                    if ( d_out > Scalar( 1.0e-14 ) )
                    {
                        const Scalar inv_d = Scalar( 1.0 ) / d_out;
                        for ( int d = 0; d < dim_int; ++d )
                        {
                            const Scalar s = ( dx[d] >= Scalar( 0.0 ) )
                                                 ? Scalar( 1.0 )
                                                 : Scalar( -1.0 );
                            nloc[d] = s * Kokkos::fmax( qv[d], Scalar( 0.0 ) ) *
                                      inv_d;
                        }
                    }
                    else
                    {
                        nloc[max_axis] = ( dx[max_axis] >= Scalar( 0.0 ) )
                                             ? Scalar( 1.0 )
                                             : Scalar( -1.0 );
                    }
                    if ( bx.invert )
                    {
                        sd = -sd;
                        for ( int d = 0; d < dim_int; ++d )
                            nloc[d] = -nloc[d];
                    }
                    if ( sd < best_phi )
                    {
                        best_phi = sd;
                        for ( int d = 0; d < dim_int; ++d )
                            best_n[d] = nloc[d];
                    }
                }

                // Cylinders.
                for ( int c = 0; c < ncyl; ++c )
                {
                    const auto& cy = cyls_v( c );
                    Scalar p3[3]{ points( q, 0 ), points( q, 1 ),
                                  ( dim_int == 3 ) ? points( q, 2 )
                                                   : Scalar( 0.0 ) };
                    const int ax = cy.axis;
                    const int d1 = ( ax + 1 ) % 3;
                    const int d2 = ( ax + 2 ) % 3;
                    const Scalar dx1 = p3[d1] - cy.center[d1];
                    const Scalar dx2 = p3[d2] - cy.center[d2];
                    const Scalar r_len = Kokkos::sqrt( dx1 * dx1 + dx2 * dx2 );
                    const Scalar dr = r_len - cy.radius;
                    const Scalar dxa = p3[ax] - cy.center[ax];

                    Scalar rhat1 = Scalar( 1.0 );
                    Scalar rhat2 = Scalar( 0.0 );
                    if ( r_len > Scalar( 1.0e-14 ) )
                    {
                        rhat1 = dx1 / r_len;
                        rhat2 = dx2 / r_len;
                    }

                    Scalar sd = dr;
                    Scalar n3[3]{};
                    if ( cy.half_height <= Scalar( 0.0 ) )
                    {
                        n3[d1] = rhat1;
                        n3[d2] = rhat2;
                        n3[ax] = Scalar( 0.0 );
                    }
                    else
                    {
                        const Scalar da = Kokkos::fabs( dxa ) - cy.half_height;
                        const Scalar pr = Kokkos::fmax( dr, Scalar( 0.0 ) );
                        const Scalar pa = Kokkos::fmax( da, Scalar( 0.0 ) );
                        const Scalar d_out = Kokkos::sqrt( pr * pr + pa * pa );
                        const Scalar d_in = Kokkos::fmin(
                            Kokkos::fmax( dr, da ), Scalar( 0.0 ) );
                        sd = d_out + d_in;
                        const Scalar sax = ( dxa >= Scalar( 0.0 ) )
                                               ? Scalar( 1.0 )
                                               : Scalar( -1.0 );
                        if ( d_out > Scalar( 1.0e-14 ) )
                        {
                            const Scalar inv_d = Scalar( 1.0 ) / d_out;
                            n3[d1] = pr * rhat1 * inv_d;
                            n3[d2] = pr * rhat2 * inv_d;
                            n3[ax] = pa * sax * inv_d;
                        }
                        else if ( dr >= da )
                        {
                            n3[d1] = rhat1;
                            n3[d2] = rhat2;
                            n3[ax] = Scalar( 0.0 );
                        }
                        else
                        {
                            n3[d1] = Scalar( 0.0 );
                            n3[d2] = Scalar( 0.0 );
                            n3[ax] = sax;
                        }
                    }

                    if ( cy.invert )
                    {
                        sd = -sd;
                        n3[0] = -n3[0];
                        n3[1] = -n3[1];
                        n3[2] = -n3[2];
                    }
                    if ( sd < best_phi )
                    {
                        best_phi = sd;
                        if constexpr ( dim_int == 3 )
                        {
                            best_n[0] = n3[0];
                            best_n[1] = n3[1];
                            best_n[2] = n3[2];
                        }
                        else
                        {
                            const Scalar m =
                                Kokkos::sqrt( n3[0] * n3[0] + n3[1] * n3[1] );
                            if ( m > Scalar( 1.0e-14 ) )
                            {
                                best_n[0] = n3[0] / m;
                                best_n[1] = n3[1] / m;
                            }
                            else
                            {
                                best_n[0] = Scalar( 1.0 );
                                best_n[1] = Scalar( 0.0 );
                            }
                        }
                    }
                }

                // Inverted cavity spheres.
                for ( int s = 0; s < ninv; ++s )
                {
                    const auto& sp = invs_v( s );
                    Scalar dx[dim_int]{};
                    Scalar d2 = Scalar( 0.0 );
                    for ( int d = 0; d < dim_int; ++d )
                    {
                        dx[d] = points( q, d ) - sp.center[d];
                        d2 += dx[d] * dx[d];
                    }
                    const Scalar dist = Kokkos::sqrt( d2 );
                    const Scalar sd = sp.radius - dist;
                    if ( sd < best_phi )
                    {
                        best_phi = sd;
                        if ( dist > Scalar( 1.0e-14 ) )
                        {
                            const Scalar inv_d = Scalar( 1.0 ) / dist;
                            for ( int d = 0; d < dim_int; ++d )
                                best_n[d] = -dx[d] * inv_d;
                        }
                        else
                        {
                            best_n[0] = Scalar( -1.0 );
                            for ( int d = 1; d < dim_int; ++d )
                                best_n[d] = Scalar( 0.0 );
                        }
                    }
                }

                phi( q ) = best_phi;
                for ( int d = 0; d < dim_int; ++d )
                    normals( q, d ) = best_n[d];
            } );
    }

    //-----------------------------------------------------------------------//
    //! Mark 1 in hits(q) if any analytical shape boundary can intersect box q.
    template <class BoxesView, class HitsView>
    void intersectsBoxes( const BoxesView& boxes_min_max,
                          const HitsView& hits ) const
    {
        const int nboxes = static_cast<int>( boxes_min_max.extent( 0 ) );
        if ( nboxes == 0 || empty() )
            return;

        // Evaluate SDF at query box centers and apply the rigorous 1-Lipschitz
        // bound |phi(c)| <= half_diag.
        Kokkos::View<Scalar* [dim_int], MemorySpace> centers(
            Kokkos::view_alloc( Kokkos::WithoutInitializing,
                                "analytic_box_centers" ),
            nboxes );
        Kokkos::View<Scalar*, MemorySpace> phi_c(
            Kokkos::view_alloc( Kokkos::WithoutInitializing,
                                "analytic_box_phi" ),
            nboxes );
        Kokkos::View<Scalar* [dim_int], MemorySpace> norms_c(
            Kokkos::view_alloc( Kokkos::WithoutInitializing,
                                "analytic_box_norms" ),
            nboxes );

        execution_space exec{};
        Kokkos::parallel_for(
            "analytic_pack_centers",
            Kokkos::RangePolicy<execution_space>( exec, 0, nboxes ),
            KOKKOS_LAMBDA( const int q ) {
                for ( int d = 0; d < dim_int; ++d )
                {
                    centers( q, d ) =
                        Scalar( 0.5 ) * ( boxes_min_max( q, d ) +
                                          boxes_min_max( q, dim_int + d ) );
                }
            } );

        evaluateSignedDistance( centers, phi_c, norms_c );

        Kokkos::parallel_for(
            "analytic_check_lipschitz",
            Kokkos::RangePolicy<execution_space>( exec, 0, nboxes ),
            KOKKOS_LAMBDA( const int q ) {
                Scalar h2 = Scalar( 0.0 );
                for ( int d = 0; d < dim_int; ++d )
                {
                    const Scalar hd =
                        Scalar( 0.5 ) * ( boxes_min_max( q, dim_int + d ) -
                                          boxes_min_max( q, d ) );
                    h2 += hd * hd;
                }
                const Scalar r_diag = Kokkos::sqrt( h2 );
                if ( Kokkos::fabs( phi_c( q ) ) <= r_diag )
                    hits( q ) = 1;
            } );
    }

  private:
    int _num_boxes = 0;
    int _num_cylinders = 0;
    int _num_inverted_spheres = 0;
    Kokkos::View<DeviceBox*, MemorySpace> _boxes;
    Kokkos::View<DeviceCylinder*, MemorySpace> _cylinders;
    Kokkos::View<DeviceInvertedSphere*, MemorySpace> _inverted_spheres;
};

} // namespace ibm
} // namespace heliosk

#endif // end HELIOSK_IBM_ANALYTIC_GEOMETRY_HPP

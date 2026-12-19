//---------------------------------------------------------------------------//
/*!
  \file solid_geometry.hpp
  \brief Composite geometry container combining STL surfaces, particle clouds,
  and analytical primitives under a unified signed distance interface.
*/
#ifndef HELIOSK_IBM_SOLID_GEOMETRY_HPP
#define HELIOSK_IBM_SOLID_GEOMETRY_HPP

#include <memory>
#include <vector>

#include <Kokkos_Core.hpp>

#include "ibm/analytic_geometry.hpp"
#include "ibm/ibm_config.hpp"
#include "ibm/stl_surface.hpp"
#include "math/precision.hpp"

namespace heliosk
{
namespace ibm
{
template <std::size_t NumDim,
          class MemorySpace = Kokkos::DefaultExecutionSpace::memory_space>
class SolidGeometry
{
  public:
    static constexpr std::size_t num_space_dim = NumDim;
    static constexpr int dim_int = static_cast<int>( NumDim );
    using FieldMemory = MemorySpace;
    using ExecutionSpace = typename MemorySpace::execution_space;

    SolidGeometry() = default;

    //! Construct and finalize all device acceleration trees from IbmConfig.
    static SolidGeometry fromConfig( const IbmConfig& cfg )
    {
        SolidGeometry scene;
        for ( const auto& stl_cfg : cfg.stl_surfaces )
            scene.addStlSurface( stl_cfg );
        for ( const auto& sp : cfg.spheres )
            scene.addSphere( sp );
        for ( const auto& bx : cfg.boxes )
            scene.addBox( bx );
        for ( const auto& cy : cfg.cylinders )
            scene.addCylinder( cy );
        scene.build();
        return scene;
    }

    void addStlSurface( const StlSurfaceConfig& cfg )
    {
        _stl_surfaces.emplace_back( cfg );
    }

    void addStlSurface( const WeldedTriangleMesh& mesh,
                        const bool invert = false,
                        const Scalar slice_z = Scalar( 0.0 ),
                        const bool ray_sign_fallback = true )
    {
        _stl_surfaces.emplace_back( mesh, invert, slice_z, ray_sign_fallback );
    }

    void addSphere( const SphereConfig& cfg )
    {
        if ( cfg.invert )
            _inverted_spheres.push_back( cfg );
        else
            _particles.push_back( cfg );
        _analytic_dirty = true;
    }

    void addBox( const BoxConfig& cfg )
    {
        _boxes.push_back( cfg );
        _analytic_dirty = true;
    }

    void addCylinder( const CylinderConfig& cfg )
    {
        _cylinders.push_back( cfg );
        _analytic_dirty = true;
    }

    void build()
    {
        if ( _analytic_dirty )
        {
            _particle_cloud.buildFromConfigs( _particles );
            _analytic_shapes.build( _boxes, _cylinders, _inverted_spheres );
            _analytic_dirty = false;
        }
    }

    bool empty() const noexcept
    {
        return _stl_surfaces.empty() && _particles.empty() && _boxes.empty() &&
               _cylinders.empty() && _inverted_spheres.empty();
    }

    int numStlSurfaces() const noexcept
    {
        return static_cast<int>( _stl_surfaces.size() );
    }
    int numParticles() const noexcept
    {
        return static_cast<int>( _particles.size() );
    }

    //-----------------------------------------------------------------------//
    //! Evaluate minimum signed distance and outward unit normal over all
    //! scene bodies on device.
    template <class PointsView, class PhiView, class NormalsView>
    void evaluateSignedDistance( const PointsView& points, const PhiView& phi,
                                 const NormalsView& normals ) const
    {
        const int npts = static_cast<int>( points.extent( 0 ) );
        if ( npts == 0 )
            return;

        ExecutionSpace exec{};
        Kokkos::parallel_for(
            "scene_init_sdf",
            Kokkos::RangePolicy<ExecutionSpace>( exec, 0, npts ),
            KOKKOS_LAMBDA( const int q ) {
                phi( q ) = Scalar( 1.0e30 );
                normals( q, 0 ) = Scalar( 1.0 );
                for ( int d = 1; d < dim_int; ++d )
                    normals( q, d ) = Scalar( 0.0 );
            } );

        if ( empty() )
            return;

        Kokkos::View<Scalar*, MemorySpace> surface_distance(
            Kokkos::view_alloc( Kokkos::WithoutInitializing, "scene_tmp_phi" ),
            npts );
        Kokkos::View<Scalar* [dim_int], MemorySpace> surface_normals(
            Kokkos::view_alloc( Kokkos::WithoutInitializing,
                                "scene_tmp_norms" ),
            npts );

        auto mergeCandidate = [&]()
        {
            Kokkos::parallel_for(
                "scene_merge_sdf",
                Kokkos::RangePolicy<ExecutionSpace>( exec, 0, npts ),
                KOKKOS_LAMBDA( const int q ) {
                    if ( surface_distance( q ) < phi( q ) )
                    {
                        phi( q ) = surface_distance( q );
                        for ( int d = 0; d < dim_int; ++d )
                            normals( q, d ) = surface_normals( q, d );
                    }
                } );
        };

        if ( !_particle_cloud.empty() )
        {
            _particle_cloud.evaluateSignedDistance( points, surface_distance,
                                                    surface_normals );
            mergeCandidate();
        }
        if ( !_analytic_shapes.empty() )
        {
            _analytic_shapes.evaluateSignedDistance( points, surface_distance,
                                                     surface_normals );
            mergeCandidate();
        }
        for ( const auto& stl : _stl_surfaces )
        {
            stl.template evaluateSignedDistance<NumDim>(
                points, surface_distance, surface_normals );
            mergeCandidate();
        }
    }

    //-----------------------------------------------------------------------//
    //! Mark 1 in hits(q) for boxes intersecting any scene solid boundary.
    template <class BoxesView, class HitsView>
    void intersectsBoxes( const BoxesView& boxes_min_max,
                          const HitsView& hits ) const
    {
        const int nboxes = static_cast<int>( boxes_min_max.extent( 0 ) );
        if ( nboxes == 0 )
            return;

        Kokkos::deep_copy( hits, 0 );
        if ( empty() )
            return;

        if ( !_particle_cloud.empty() )
            _particle_cloud.intersectsBoxes( boxes_min_max, hits );
        if ( !_analytic_shapes.empty() )
            _analytic_shapes.intersectsBoxes( boxes_min_max, hits );
        for ( const auto& stl : _stl_surfaces )
            stl.template intersectsBoxes<NumDim>( boxes_min_max, hits );
    }

  private:
    std::vector<StlSurface<MemorySpace>> _stl_surfaces;
    std::vector<SphereConfig> _particles;
    std::vector<SphereConfig> _inverted_spheres;
    std::vector<BoxConfig> _boxes;
    std::vector<CylinderConfig> _cylinders;
    ParticleCloud<NumDim, MemorySpace> _particle_cloud;
    AnalyticShapes<NumDim, MemorySpace> _analytic_shapes;
    bool _analytic_dirty = false;
};

} // namespace ibm
} // namespace heliosk

#endif // end HELIOSK_IBM_SOLID_GEOMETRY_HPP

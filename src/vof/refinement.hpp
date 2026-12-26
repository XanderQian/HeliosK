//---------------------------------------------------------------------------//
/*!
  \file refinement.hpp
  \brief Interface band marking and conservative parent-to-child geometry.
*/
#ifndef HELIOSK_VOF_REFINEMENT_HPP
#define HELIOSK_VOF_REFINEMENT_HPP

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <utility>
#include <vector>

#include "vof/initial_condition.hpp"
#include "vof/plic.hpp"
#include "vof/sheet_geometry.hpp"

namespace heliosk
{
namespace vof
{

//---------------------------------------------------------------------------//
/*!
  \brief Split the parent liquid polyhedron and preserve its velocity.
  Cabana averages C and momentum on restriction. Pure parents use the
  existing limited linear momentum interpolation.
*/
struct PhaseTransfer
{
    PhaseProperties properties;

    KOKKOS_INLINE_FUNCTION bool operator()( const Scalar* u ) const
    {
        return u[0] >= 0 && u[0] <= 1;
    }

    template <class OldView>
    KOKKOS_INLINE_FUNCTION bool prolong( const OldView& q, int b, const int* p,
                                         const Scalar* sign, Scalar* out ) const
    {
        const Scalar c = q( b, p[0], p[1], p[2], 0 );
        if ( c == 0 || c == 1 )
            return false;
        Vector lo, hi;
        for ( int d = 0; d < 3; ++d )
        {
            lo[d] = sign[d] > 0 ? 0 : -0.5;
            hi[d] = sign[d] < 0 ? 0 : 0.5;
        }
        out[0] = fraction( reconstruct( q, b, p[0], p[1], p[2] ), lo, hi );
        const Scalar ratio =
            properties.density( out[0] ) / properties.density( c );
        for ( int m = 1; m < 4; ++m )
            out[m] = ratio * q( b, p[0], p[1], p[2], m );
        return true;
    }
};

//---------------------------------------------------------------------------//
//! Pre-refine the entire sphere or finite filament before quadrature.
inline void refineInitial( Mesh& mesh, const InitialCondition& initial,
                           int padding, const GeometryConfig& geometry = {} )
{
    using Flag = Cabana::Grid::RefineFlag;
    const auto n = mesh.blockCells();
    const int level =
        geometry.enabled ? geometry.interface_level : mesh.maxLevel();
    const Scalar band = padding * mesh.cellSize( level, 0 );
    for ( int pass = 0; pass < level; ++pass )
    {
        const auto& grid = *mesh.globalGrid();
        std::vector<Flag> flags( mesh.numLocalBlocks(), Flag::Keep );
        for ( int b = 0; b < mesh.numLocalBlocks(); ++b )
        {
            const auto& block = grid.localLeaf( b );
            const auto low = grid.blockLowCorner( block );
            Scalar distance2 = 0;
            for ( int d = 0; d < 3; ++d )
            {
                if ( d == 0 && initial.waves > 0 )
                    continue;
                const Scalar half =
                    0.5 * n[d] * grid.cellSize( block.level, d );
                Scalar delta = std::abs( low[d] + half - initial.center[d] );
                if ( grid.isPeriodic( d ) )
                    delta = std::min( delta,
                                      grid.globalMesh().extent( d ) - delta );
                const Scalar distance =
                    std::max( 0., delta - half - band -
                                      ( d == 0 ? 0.5 * initial.length : 0 ) );
                distance2 += distance * distance;
            }
            const Scalar radius = initial.radius * ( 1 + initial.modulation );
            if ( distance2 <= radius * radius )
                flags[b] = Flag::Refine;
        }
        if ( !mesh.adapt( flags, 0 ) )
            break;
    }
}

//---------------------------------------------------------------------------//
/*!
  \brief Highest requested level on each leaf of a fixed AMR topology.

  The replicated Cabana tree lets each rank descend from the intersecting
  roots of its own physical boxes. Only the target levels are communicated.
  Construct a new set of targets after each successful mesh adaptation.
*/
class RefinementTargets
{
    using Index = std::array<std::int64_t, 3>;

  public:
    explicit RefinementTargets( const Mesh& mesh )
        : _grid( mesh.globalGrid() )
        , _target( mesh.numGlobalBlocks(), -1 )
    {
    }

    //-----------------------------------------------------------------------//
    /*!
      \brief Mark all leaves intersecting a closed physical box, including
      shared faces, edges, corners and periodic images.
      \param low Lower corner, possibly outside the fundamental domain.
      \param high Upper corner in the same unwrapped coordinates.
      \param target_level Requested depth, capped by the mesh maximum.
    */
    void mark( const std::array<Scalar, 3>& low,
               const std::array<Scalar, 3>& high, int target_level )
    {
        if ( target_level < 0 )
            return;
        const int max_level = _grid->maxLevel();
        const auto target =
            static_cast<signed char>( std::min( target_level, max_level ) );
        const auto& domain = _grid->globalMesh();
        const auto& roots = _grid->shape().root_blocks;
        Index first, last, width;
        for ( int d = 0; d < 3; ++d )
        {
            if ( !( low[d] <= high[d] ) || !std::isfinite( low[d] ) ||
                 !std::isfinite( high[d] ) )
                return;
            const std::int64_t n = _grid->numBlocks( max_level, d );
            width[d] = n / roots[d];
            const Scalar length = domain.extent( d );
            const Scalar tol =
                8 * std::numeric_limits<Scalar>::epsilon() *
                std::max( { length, std::abs( domain.lowCorner( d ) ),
                            std::abs( domain.highCorner( d ) ) } );
            Scalar a = low[d] - domain.lowCorner( d );
            Scalar b = high[d] - domain.lowCorner( d );
            if ( _grid->isPeriodic( d ) )
            {
                const Scalar span = high[d] - low[d];
                if ( span >= length )
                {
                    first[d] = 0;
                    last[d] = n - 1;
                    continue;
                }
                a = std::fmod( a, length );
                if ( a < 0 )
                    a += length;
                b = a + span;
            }
            else
            {
                if ( b < -tol || a > length + tol )
                    return;
                a = std::max( Scalar( 0 ), a );
                b = std::min( length, b );
            }
            // Work in finest-block units. At an integer coordinate a
            // closed interval intersects both adjacent blocks.
            first[d] = static_cast<std::int64_t>(
                           std::ceil( ( a - tol ) * n / length ) ) -
                       1;
            last[d] = static_cast<std::int64_t>(
                std::floor( ( b + tol ) * n / length ) );
            if ( _grid->isPeriodic( d ) )
            {
                const auto count = std::min( n, last[d] - first[d] + 1 );
                first[d] = ( first[d] % n + n ) % n;
                last[d] = first[d] + count - 1;
            }
            else
            {
                first[d] = std::max<std::int64_t>( 0, first[d] );
                last[d] = std::min( n - 1, last[d] );
            }
        }

        const auto& shape = _grid->shape();
        auto descend = [&]( auto&& self, const Mesh::BlockId& block,
                            const Index& corner, const Index& size ) -> void
        {
            const int gid = _grid->findLeafGid( block );
            if ( gid >= 0 )
            {
                _target[gid] = std::max( _target[gid], target );
                return;
            }
            Index child_size;
            for ( int d = 0; d < 3; ++d )
                child_size[d] = size[d] / shape.refine_ratio[d];
            for ( int c = 0; c < shape.numChildren(); ++c )
            {
                const auto child = _grid->childId( block, c );
                Index start;
                bool intersects = true;
                for ( int d = 0; d < 3; ++d )
                {
                    const auto offset = child.coord[d] % shape.refine_ratio[d];
                    start[d] = corner[d] + offset * child_size[d];
                    if ( start[d] > last[d] ||
                         start[d] + child_size[d] <= first[d] )
                        intersects = false;
                }
                if ( intersects )
                    self( self, child, start, child_size );
            }
        };
        // Wrap only the tree lookup. The local intersection tests retain
        // unwrapped integer coordinates across periodic seams.
        for ( auto i = first[0] / width[0]; i <= last[0] / width[0]; ++i )
            for ( auto j = first[1] / width[1]; j <= last[1] / width[1]; ++j )
                for ( auto k = first[2] / width[2]; k <= last[2] / width[2];
                      ++k )
                {
                    const Index index{ i, j, k };
                    Mesh::BlockId root{};
                    Index corner;
                    for ( int d = 0; d < 3; ++d )
                    {
                        root.coord[d] =
                            static_cast<std::uint32_t>( index[d] % roots[d] );
                        corner[d] = index[d] * width[d];
                    }
                    descend( descend, root, corner, width );
                }
    }

    //-----------------------------------------------------------------------//
    //! Reduce requests from all ranks and return only the owned leaf flags.
    std::vector<Cabana::Grid::RefineFlag> flags() const
    {
        using Flag = Cabana::Grid::RefineFlag;
        const int n = _grid->numLocalLeaves();
        std::vector<signed char> local;
        if ( _grid->commSize() > 1 )
        {
            const auto& offsets = _grid->rankOffsets();
            std::vector<int> counts( _grid->commSize() );
            for ( int r = 0; r < _grid->commSize(); ++r )
                counts[r] = offsets[r + 1] - offsets[r];
            local.resize( n );
            MPI_Reduce_scatter( _target.data(), local.data(), counts.data(),
                                MPI_SIGNED_CHAR, MPI_MAX, _grid->comm() );
        }
        const auto& target = _grid->commSize() == 1 ? _target : local;
        std::vector<Flag> result( n, Flag::Derefine );
        for ( int b = 0; b < n; ++b )
        {
            const int level = _grid->localLeaf( b ).level;
            if ( target[b] >= level )
                result[b] = target[b] == level ? Flag::Keep : Flag::Refine;
        }
        return result;
    }

  private:
    std::shared_ptr<const Mesh::GlobalGrid> _grid;
    std::vector<signed char> _target;
};

//---------------------------------------------------------------------------//
/*!
  \brief Pad each tight interface box for curvature and motion until the
  next regrid. Keep requests due to predicted thinning in physical space
  across intermediate changes to leaf indices and MPI ownership.
*/
inline std::vector<Cabana::Grid::RefineFlag>
interfaceFlags( const Mesh& mesh, MixtureState& state, int padding,
                const GeometryConfig& geometry = {},
                const Faces<1>* velocity = nullptr, Scalar horizon = 0,
                std::vector<SheetSection>* forecasts = nullptr )
{
    fillBoundary<1>( state, mesh, true );
    const auto q = state.view();
    const auto n = mesh.blockCells();
    const int g = mesh.haloWidth();
    const int base =
        geometry.enabled ? geometry.interface_level : mesh.maxLevel();
    const Scalar band = padding * mesh.cellSize( base, 0 );
    // Distances from opposite block faces give a zero identity for both
    // maxima. Only interface cells contribute, including face-aligned jumps.
    Kokkos::View<int* [6]> bounds( "vof_interface_bounds",
                                   mesh.numLocalBlocks() );
    Kokkos::parallel_for(
        "vof_interface_bounds", cellRange( mesh ),
        KOKKOS_LAMBDA( int b, int i, int j, int k ) {
            const Scalar c = q( b, i, j, k, 0 );
            if ( ( c == 0 || c == 1 ) && q( b, i + 1, j, k, 0 ) == c &&
                 q( b, i, j + 1, k, 0 ) == c && q( b, i, j, k + 1, 0 ) == c )
                return;
            const int p[3] = { i - g, j - g, k - g };
            for ( int d = 0; d < 3; ++d )
            {
                Kokkos::atomic_max( &bounds( b, 2 * d ), n[d] - p[d] );
                Kokkos::atomic_max( &bounds( b, 2 * d + 1 ), p[d] + 1 );
            }
        } );
    const auto boxes =
        Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(), bounds );
    const auto& grid = *mesh.globalGrid();
    RefinementTargets targets( mesh );
    for ( int b = 0; b < mesh.numLocalBlocks(); ++b )
    {
        if ( !boxes( b, 0 ) )
            continue;
        const auto& block = grid.localLeaf( b );
        const auto low = grid.blockLowCorner( block );
        std::array<Scalar, 3> lower, upper;
        for ( int d = 0; d < 3; ++d )
        {
            const Scalar h = grid.cellSize( block.level, d );
            lower[d] = low[d] + h * ( n[d] - boxes( b, 2 * d ) ) - band;
            upper[d] = low[d] + h * boxes( b, 2 * d + 1 ) + band;
        }
        targets.mark( lower, upper, base );
    }
    // Keep the interface floor even for weak or ambiguous signatures.
    // Extra levels follow the local thickness, including the layer interior.
    if ( geometry.enabled )
    {
        const auto mark = [&]( const SheetSection& section )
        {
            if ( section.target <= base )
                return;
            const Scalar margin = padding * mesh.cellSize( section.target, 0 );
            // A neck is detected near the strand centreline. Protect the
            // full cross-section, including the curved flanks on both sides.
            const bool cross_section =
                section.kind == GeometryKind::Neck ||
                ( ( geometry.pre_refine_thickness > 0 || geometry.predictive ||
                    geometry.rim_level >= 0 || geometry.ligament_level >= 0 ) &&
                  ( section.kind == GeometryKind::Rim ||
                    section.kind == GeometryKind::Ligament ) );
            const Scalar width = cross_section
                                     ? std::max( section.dx, section.thickness )
                                     : section.dx;
            auto lower = section.center, upper = section.center;
            for ( int d = 0; d < 3; ++d )
            {
                const Scalar half =
                    d == geometry.axis ? section.half_span : 0.5 * width;
                lower[d] -= half + margin;
                upper[d] += half + margin;
            }
            targets.mark( lower, upper, section.target );
        };
        if ( forecasts )
            for ( const auto& section : *forecasts )
                mark( section );
        for ( const auto& section :
              measureGeometry( mesh, state, geometry, velocity, horizon ) )
        {
            mark( section );
            if ( !forecasts || section.target <= base ||
                 section.predicted_thickness >= section.thickness )
                continue;
            // Only a supported transition can have a bulk label here.
            const int current = sheet::targetLevel(
                mesh, geometry, section.kind, section.thickness, section.level,
                section.kind == GeometryKind::Bulk );
            if ( section.target > current )
                forecasts->push_back( section );
        }
    }
    return targets.flags();
}

//---------------------------------------------------------------------------//
//! Rebuild only after a topology change. The old array retains its old grid.
inline bool regrid( Mesh& mesh, MixtureState& state, PhaseProperties properties,
                    int padding, const GeometryConfig& geometry = {},
                    const Faces<1>* velocity = nullptr, Scalar horizon = 0 )
{
    if ( mesh.maxLevel() == 0 )
        return false;
    using Flag = Cabana::Grid::RefineFlag;
    bool changed = false;
    std::vector<SheetSection> forecasts;
    // A single adapt changes a leaf by one level. Once the far field
    // has coarsened, complete the protected band with refinement only.
    for ( int pass = 0; pass < mesh.maxLevel(); ++pass )
    {
        const auto old_grid = mesh.localGrid();
        // Only the first pass has projected velocities on its current mesh.
        // Reapply its extra requests while resolving the new PLIC geometry.
        auto flags = interfaceFlags( mesh, state, padding, geometry,
                                     pass == 0 ? velocity : nullptr, horizon,
                                     &forecasts );
        if ( pass > 0 )
            std::replace( flags.begin(), flags.end(), Flag::Derefine,
                          Flag::Keep );
        if ( !mesh.adapt( flags, 0 ) )
            break;
        MixtureState next( "vof_state", mesh.localGrid() );
        Cabana::Grid::transferAdaptiveArrayOnRegrid(
            *old_grid, state.array(), *mesh.localGrid(), next.array(),
            PhaseTransfer{ properties } );
        state = std::move( next );
        changed = true;
    }
    return changed;
}

} // namespace vof
} // namespace heliosk
#endif // end HELIOSK_VOF_REFINEMENT_HPP

//---------------------------------------------------------------------------//
/*!
  \file sheet_geometry.hpp
  \brief Liquid layers, raised rims and slender strands on a projected octree.
*/
#ifndef HELIOSK_VOF_SHEET_GEOMETRY_HPP
#define HELIOSK_VOF_SHEET_GEOMETRY_HPP

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <stdexcept>
#include <type_traits>
#include <vector>

#include <mpi.h>

#include "physics/physical_constants.hpp"
#include "vof/mixture_fields.hpp"

namespace heliosk
{
namespace vof
{
//---------------------------------------------------------------------------//
struct GeometryConfig
{
    bool enabled = false;
    int axis = 2; //! Nominal sheet normal.
    int interface_level = 0;
    int film_cells = 6, rim_cells = 8, ligament_cells = 10;
    Scalar hysteresis = 1.2; //! Extra resolution required before coarsening.
    int neck_cells =
        0; //! Cells across a constriction, zero disables detection.
    int structure_level = -1; //! Shared ceiling and pre-refinement level.
    Scalar pre_refine_thickness = 0; //! Sheet trigger in metres, zero disables.
    //! A negative override inherits the shared ceiling or mesh limit for necks.
    int film_level = -1, rim_level = -1, ligament_level = -1, neck_level = -1;
    bool predictive = false; //! Anticipate thinning until the next regrid.
};

enum class GeometryKind
{
    Bulk,
    Film,
    Rim,
    Ligament,
    Neck = 4
};

//! One connected liquid interval over a square in the projection plane.
struct SheetSection
{
    std::array<Scalar, 3> center;
    Scalar dx, thickness, half_span; //! Projected pitch, liquid length and half
                                     //! the occupied span.
    GeometryKind kind;
    int level, target;
    Scalar predicted_thickness; //! Forecast used for this resolution request.
};

namespace sheet
{
//---------------------------------------------------------------------------//
//! Integer coordinates in units of a cell at the specified level.
using Index = std::int64_t;
using Column = std::array<Index, 3>;

//! Endpoints on the finest lattice remove tolerances at block joins.
struct Layer
{
    Index low, high;
    Scalar thickness;
    int level;   //! Coarsest occupied cell, independent of other layers.
    Scalar rate; //! Integral of normal strain over the liquid interval.
};

//! Occupied interval on a single block, before joining AMR neighbours.
struct BlockLayer
{
    int block, i, j, first, last;
    Scalar thickness, rate;
};

struct Segment
{
    Column column;
    Layer layer;
};

struct Profile
{
    std::vector<Layer> layers;
    bool split = false;
};

//---------------------------------------------------------------------------//
/*!
  \brief Exchange only occupied axial segments, or collect measured sections
  on rank zero for output. Record counts and offsets are in units of records.
*/
template <class Record>
std::vector<Record> gather( const Mesh& mesh, const std::vector<Record>& local,
                            bool replicate )
{
    static_assert( std::is_trivially_copyable_v<Record> );
    const auto grid = mesh.globalGrid();
    const int size = grid->commSize(), rank = grid->commRank();
    if ( size == 1 )
        return local;
    const auto n = static_cast<unsigned long long>( local.size() );
    std::vector<unsigned long long> sizes( size );
    MPI_Allgather( &n, 1, MPI_UNSIGNED_LONG_LONG, sizes.data(), 1,
                   MPI_UNSIGNED_LONG_LONG, grid->comm() );
    std::vector<int> counts( size ), offsets( size );
    int total = 0;
    for ( int r = 0; r < size; ++r )
    {
        if ( sizes[r] > static_cast<unsigned long long>(
                            std::numeric_limits<int>::max() - total ) )
            throw std::overflow_error( "Too many liquid sections" );
        offsets[r] = total;
        counts[r] = static_cast<int>( sizes[r] );
        total += counts[r];
    }
    std::vector<Record> result( replicate || rank == 0 ? total : 0 );
    MPI_Datatype type;
    MPI_Type_contiguous( sizeof( Record ), MPI_BYTE, &type );
    MPI_Type_commit( &type );
    if ( replicate )
        MPI_Allgatherv( local.data(), counts[rank], type, result.data(),
                        counts.data(), offsets.data(), type, grid->comm() );
    else
        MPI_Gatherv( local.data(), counts[rank], type, result.data(),
                     counts.data(), offsets.data(), type, 0, grid->comm() );
    MPI_Type_free( &type );
    return result;
}

//---------------------------------------------------------------------------//
/*!
  \brief Integrate C dz and its stretching rate on each liquid interval.

  For a layer transported with its in-plane velocity, incompressibility
  gives Dh/Dt approximately equal to the integral of C du_n/dn. Use the
  projected normal MAC speeds, so rigid translation gives zero strain.
  This local estimate neglects transverse shear across the layer.
*/
inline std::vector<Segment> segments( const Mesh& mesh,
                                      const MixtureState& state, int axis,
                                      const Faces<1>* velocity )
{
    const auto q = state.view();
    const auto normal = velocity ? faceViews( *velocity )[axis] : View{};
    const auto n = mesh.blockCells();
    const int u = ( axis + 1 ) % 3, v = ( axis + 2 ) % 3;
    const int g = mesh.haloWidth();
    const auto h = mesh.blockCellSizes();
    const int columns = mesh.numLocalBlocks() * n[u] * n[v];
    // Count connected intervals along each block column. The prefix sum
    // preserves column order and avoids transferring dry cells or ghosts.
    Kokkos::View<Index*> offsets(
        Kokkos::view_alloc( Kokkos::WithoutInitializing, "vof_layer_offsets" ),
        columns );
    Index count = 0;
    Kokkos::parallel_scan(
        "vof_count_layers", columns,
        KOKKOS_LAMBDA( int column, Index& offset, bool final_pass ) {
            if ( final_pass )
                offsets( column ) = offset;
            const int b = column / ( n[u] * n[v] );
            int p[3];
            p[u] = g + column / n[v] % n[u];
            p[v] = g + column % n[v];
            bool occupied = false;
            for ( int k = 0; k < n[axis]; ++k )
            {
                p[axis] = g + k;
                const bool wet = q( b, p[0], p[1], p[2], 0 ) > 1.e-12;
                offset += wet && !occupied;
                occupied = wet;
            }
        },
        count );
    Kokkos::View<BlockLayer*> layers(
        Kokkos::view_alloc( Kokkos::WithoutInitializing, "vof_block_layers" ),
        count );
    const bool predict = velocity != nullptr;
    Kokkos::parallel_for(
        "vof_integrate_layers", columns, KOKKOS_LAMBDA( int column ) {
            Index offset = offsets( column );
            if ( offset ==
                 ( column + 1 < columns ? offsets( column + 1 ) : count ) )
                return;
            const int b = column / ( n[u] * n[v] );
            const int i = column / n[v] % n[u], j = column % n[v];
            const Scalar dx = h( b, axis );
            int p[3];
            p[u] = g + i;
            p[v] = g + j;
            int first = -1;
            Scalar thickness = 0, rate = 0;
            for ( int k = 0; k <= n[axis]; ++k )
            {
                p[axis] = g + k;
                const Scalar c = k < n[axis] ? q( b, p[0], p[1], p[2], 0 ) : 0;
                if ( c > 1.e-12 )
                {
                    if ( first < 0 )
                        first = k;
                    thickness += c * dx;
                    if ( predict )
                    {
                        const Scalar lower = normal( b, p[0], p[1], p[2], 0 );
                        ++p[axis];
                        rate +=
                            c * ( normal( b, p[0], p[1], p[2], 0 ) - lower );
                    }
                }
                else if ( first >= 0 )
                {
                    layers( offset++ ) = { b, i, j, first, k, thickness, rate };
                    first = -1;
                    thickness = rate = 0;
                }
            }
        } );
    const auto intervals =
        Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(), layers );
    const auto& grid = *mesh.globalGrid();
    std::vector<Segment> local;
    local.reserve( count );
    for ( Index l = 0; l < count; ++l )
    {
        const auto& layer = intervals( l );
        const auto& block = grid.localLeaf( layer.block );
        const int level = block.level;
        const Index stride = Index( 1 ) << ( mesh.maxLevel() - level );
        const auto start = [&]( int d )
        { return Index( block.coord[d] ) * n[d]; };
        local.push_back(
            { { level, start( u ) + layer.i, start( v ) + layer.j },
              { ( start( axis ) + layer.first ) * stride,
                ( start( axis ) + layer.last ) * stride, layer.thickness, level,
                layer.rate } } );
    }
    if ( grid.commSize() == 1 )
        return local;
    return gather( mesh, local, true );
}

//---------------------------------------------------------------------------//
/*!
  \brief Resolve overlapping projections without rasterizing dry space.
  Split a coarse footprint only where a finer occupied column overlaps it.
  Copying the coarse thickness to four quarter areas preserves volume.
*/
inline std::map<Column, Profile> profiles( const Mesh& mesh,
                                           const MixtureState& state, int axis,
                                           Index period,
                                           const Faces<1>* velocity )
{
    std::map<Column, Profile> result;
    for ( const auto& segment : segments( mesh, state, axis, velocity ) )
    {
        auto key = segment.column;
        result[key].layers.push_back( segment.layer );
        while ( key[0] > 0 )
        {
            key = { key[0] - 1, key[1] / 2, key[2] / 2 };
            auto& ancestor = result[key];
            if ( ancestor.split )
                break;
            ancestor.split = true;
        }
    }
    // Level is the first key, so new children are visited after their parent.
    for ( auto& [key, profile] : result )
    {
        auto& layers = profile.layers;
        if ( layers.empty() )
            continue;
        if ( profile.split )
        {
            for ( int i = 0; i < 2; ++i )
                for ( int j = 0; j < 2; ++j )
                {
                    auto& child =
                        result[{ key[0] + 1, 2 * key[1] + i, 2 * key[2] + j }]
                            .layers;
                    child.insert( child.end(), layers.begin(), layers.end() );
                }
            layers.clear();
            continue;
        }
        std::ranges::sort( layers, {}, &Layer::low );
        std::size_t count = 0;
        for ( const auto layer : layers )
        {
            if ( count && layers[count - 1].high == layer.low )
            {
                layers[count - 1].high = layer.high;
                layers[count - 1].thickness += layer.thickness;
                layers[count - 1].rate += layer.rate;
                layers[count - 1].level =
                    std::min( layers[count - 1].level, layer.level );
            }
            else
                layers[count++] = layer;
        }
        layers.resize( count );
        if ( count > 1 && layers.front().low == 0 &&
             layers.back().high == period )
        {
            layers.front().low = layers.back().low - period;
            layers.front().thickness += layers.back().thickness;
            layers.front().rate += layers.back().rate;
            layers.front().level =
                std::min( layers.front().level, layers.back().level );
            layers.pop_back();
        }
    }
    return result;
}

//---------------------------------------------------------------------------//
/*!
  \brief Seek a ridge or strand along eight possible tangent directions.
  A film has broad support in every direction. An elongated ridge joins a
  thinner sheet on only one side. A strand has gas on both flanks. Require
  extended tangential support to exclude the silhouette of an isolated drop.
  A neck is a saddle, with a minimum along the strand and a maximum across
  it. Check both shoulders and the intervening liquid before accepting it.
*/
template <class Sample>
GeometryKind classify( Scalar h, Scalar dx, const Sample& sample,
                       bool detect_necks = false )
{
    // Clear both occupied columns of a strand centred on a grid face.
    // Relative support still detects a coherent subcell film.
    const Scalar length = std::max( h, 2 * dx );
    const Scalar dry = std::min( 0.05 * dx, 0.1 * h );
    bool film = true, rim = false, ligament = false;
    for ( int angle = 0; angle < 8; ++angle )
    {
        const Scalar a = angle * physics::pi / 8;
        const Scalar x = length * std::cos( a );
        const Scalar y = length * std::sin( a );
        const Scalar left = sample( -y, x ), right = sample( y, -x );
        const Scalar smaller = std::min( left, right );
        const Scalar larger = std::max( left, right );
        if ( smaller < 0.45 * h || larger > 2 * h )
            film = false;
        if ( smaller >= dry || smaller < 0 || larger > 0.85 * h )
            continue;
        const Scalar ahead = sample( 1.25 * x, 1.25 * y );
        const Scalar behind = sample( -1.25 * x, -1.25 * y );
        // A fractional trace between thicker columns also looks like an
        // axial minimum. Require two cells through the waist before
        // declaring a resolved saddle. Thin strands retain their own tag.
        if ( detect_necks && h >= 2 * dx && larger < dry &&
             std::min( ahead, behind ) >= 0.95 * h )
        {
            // A long gentle neck may rise only beyond one diameter.
            // Require a 15 percent rise on both sides at the same scale.
            const bool shoulders = std::min( ahead, behind ) >= 1.15 * h ||
                                   ( sample( 2 * x, 2 * y ) >= 1.15 * h &&
                                     sample( -2 * x, -2 * y ) >= 1.15 * h );
            if ( shoulders && sample( 0.625 * x, 0.625 * y ) >= 0.95 * h &&
                 sample( -0.625 * x, -0.625 * y ) >= 0.95 * h &&
                 sample( 0.25 * x, 0.25 * y ) >= 0.95 * h &&
                 sample( -0.25 * x, -0.25 * y ) >= 0.95 * h &&
                 sample( -0.25 * y, 0.25 * x ) <= 1.05 * h &&
                 sample( 0.25 * y, -0.25 * x ) <= 1.05 * h )
                return GeometryKind::Neck;
        }
        if ( std::min( ahead, behind ) < 0.45 * h ||
             std::max( ahead, behind ) > 2.5 * h )
            continue;
        if ( larger < dry )
        {
            if ( !detect_necks )
                return GeometryKind::Ligament;
            // An oblique tangent may have stronger axial support.
            ligament = true;
            continue;
        }
        const Scalar side = left > right ? 1 : -1;
        const Scalar inner = sample( -1.6 * side * y, 1.6 * side * x );
        if ( inner >= dry && inner < 0.9 * h )
            rim = true;
    }
    if ( ligament )
        return GeometryKind::Ligament;
    if ( rim )
        return GeometryKind::Rim;
    return film ? GeometryKind::Film : GeometryKind::Bulk;
}

//---------------------------------------------------------------------------//
/*!
  \brief Detect the transition from a stretched film to a growing rim.
  Both strict shape tests can fail on the slope. Require supporting liquid
  in three independent pairs of directions to reject isolated edge traces.
  This affects the resolution request only, never the measured shape label.
*/
template <class Sample>
bool spansSheet( Scalar h, Scalar dx, const Sample& sample )
{
    const Scalar r = std::max( 0.5 * h, 2 * dx );
    int pairs = 0;
    for ( int d = 0; d < 4; ++d )
    {
        const Scalar x = r * std::cos( d * physics::pi / 4 );
        const Scalar y = r * std::sin( d * physics::pi / 4 );
        if ( sample( x, y ) >= 0.25 * h && sample( -x, -y ) >= 0.25 * h )
            ++pairs;
    }
    return pairs >= 3;
}

//---------------------------------------------------------------------------//
/*!
  \brief Select the coarsest level satisfying the forecast thickness budget.
  A physical trigger still requests the shared level in advance. Explicit
  class limits cap that request and allow further refinement by cell count.
  On a supported slope between film and rim, apply the film budget when
  enabled, retaining the original trigger-only rule for legacy inputs.
*/
inline int targetLevel( const Mesh& mesh, const GeometryConfig& cfg,
                        GeometryKind kind, Scalar h, int level,
                        bool transition = false )
{
    int target = cfg.interface_level;
    if ( kind == GeometryKind::Bulk && !transition )
        return target;
    const int sheet_limit =
        cfg.structure_level < 0
            ? mesh.maxLevel()
            : std::min( cfg.structure_level, mesh.maxLevel() );
    int cells = cfg.film_cells, ceiling = cfg.film_level;
    if ( kind == GeometryKind::Rim )
    {
        cells = cfg.rim_cells;
        ceiling = cfg.rim_level;
    }
    else if ( kind == GeometryKind::Ligament )
    {
        cells = cfg.ligament_cells;
        ceiling = cfg.ligament_level;
    }
    else if ( kind == GeometryKind::Neck )
    {
        cells = cfg.neck_cells;
        ceiling = cfg.neck_level < 0 ? mesh.maxLevel() : cfg.neck_level;
    }
    const int limit =
        ceiling < 0 ? sheet_limit : std::min( ceiling, mesh.maxLevel() );
    const int trigger = std::min( sheet_limit, limit );
    // Trigger while the two free surfaces are still distinct. Hold the
    // sheet level through a change of shape from rim to strand to neck.
    const Scalar release = level >= trigger ? cfg.hysteresis : 1;
    if ( cfg.pre_refine_thickness > 0 &&
         h <= release * cfg.pre_refine_thickness )
        target = trigger;
    if ( kind == GeometryKind::Bulk && !cfg.predictive && cfg.film_level < 0 )
        return target;
    while ( target < limit )
    {
        const Scalar margin = target < level ? cfg.hysteresis : 1;
        if ( h >= margin * cells * mesh.cellSize( target, 0 ) )
            break;
        ++target;
    }
    return target;
}

} // namespace sheet

//---------------------------------------------------------------------------//
/*!
  \brief Measure connected liquid thickness along the nominal sheet normal.
  The sparse projection is shared. Each rank classifies a disjoint subset.
  Probe only layers overlapping the current axial span, using the closest
  midplane to distinguish separate sheets. Negative samples denote walls.
  \param velocity Normal MAC velocities on this same mesh, if available.
  \param horizon Time in seconds until the next scheduled adaptation.
*/
inline std::vector<SheetSection>
measureGeometry( const Mesh& mesh, const MixtureState& state,
                 const GeometryConfig& cfg, const Faces<1>* velocity = nullptr,
                 Scalar horizon = 0 )
{
    using sheet::Index;
    std::vector<SheetSection> sections;
    const auto grid = mesh.globalGrid();
    const auto& domain = grid->globalMesh();
    const int axis = cfg.axis, u = ( axis + 1 ) % 3, v = ( axis + 2 ) % 3;
    const Scalar finest = mesh.cellSize( mesh.maxLevel(), axis );
    const Index period = grid->isPeriodic( axis )
                             ? std::llround( domain.extent( axis ) / finest )
                             : 0;
    const bool predict = cfg.predictive && velocity && horizon > 0;
    const auto columns = sheet::profiles( mesh, state, axis, period,
                                          predict ? velocity : nullptr );
    const Scalar slope_limit =
        cfg.predictive || cfg.film_level >= 0
            ? std::max( cfg.pre_refine_thickness,
                        cfg.film_cells *
                            mesh.cellSize( cfg.interface_level, axis ) )
            : cfg.pre_refine_thickness;
    std::size_t index = 0;
    for ( const auto& [key, profile] : columns )
    {
        if ( profile.split || index++ % grid->commSize() !=
                                  static_cast<std::size_t>( grid->commRank() ) )
            continue;
        const int level = static_cast<int>( key[0] );
        const Scalar dx = mesh.cellSize( level, axis );
        const Scalar x = ( key[1] + 0.5 ) * dx, y = ( key[2] + 0.5 ) * dx;
        for ( const auto& layer : profile.layers )
        {
            const Scalar z = 0.5 * ( layer.low + layer.high );
            const auto sample = [&]( Scalar du, Scalar dv ) -> Scalar
            {
                Scalar a = x + du, b = y + dv;
                auto wrap = [&]( Scalar& p, int d )
                {
                    const Scalar length = domain.extent( d );
                    if ( p >= 0 && p < length )
                        return true;
                    if ( !grid->isPeriodic( d ) )
                        return false;
                    p -= length * std::floor( p / length );
                    return true;
                };
                if ( !wrap( a, u ) || !wrap( b, v ) )
                    return -1;
                for ( int l = 0; l <= mesh.maxLevel(); ++l )
                {
                    const Scalar h = mesh.cellSize( l, axis );
                    const auto it =
                        columns.find( { l, static_cast<Index>( a / h ),
                                        static_cast<Index>( b / h ) } );
                    if ( it == columns.end() )
                        return 0;
                    if ( it->second.split )
                        continue;
                    Scalar best = std::numeric_limits<Scalar>::max();
                    Scalar thickness = 0;
                    for ( const auto& other : it->second.layers )
                    {
                        Scalar distance = 0.5 * ( other.low + other.high ) - z;
                        if ( period )
                            distance = std::remainder( distance, period );
                        distance = std::abs( distance );
                        if ( distance < best &&
                             2 * distance < layer.high - layer.low +
                                                other.high - other.low )
                        {
                            best = distance;
                            thickness = other.thickness;
                        }
                    }
                    return thickness;
                }
                return 0;
            };
            const Scalar h = layer.thickness;
            // Never coarsen in anticipation of a future expansion. Combine
            // the signed strain across all blocks before clipping to thinning.
            const Scalar predicted =
                predict ? std::max( Scalar( 0 ),
                                    h + horizon * std::min( Scalar( 0 ),
                                                            layer.rate ) )
                        : h;
            const auto kind =
                sheet::classify( h, mesh.cellSize( layer.level, axis ), sample,
                                 cfg.neck_cells > 0 );
            const bool transition =
                kind == GeometryKind::Bulk && slope_limit > 0 &&
                predicted <= cfg.hysteresis * slope_limit &&
                sheet::spansSheet( h, mesh.cellSize( layer.level, axis ),
                                   sample );
            std::array<Scalar, 3> center;
            center[u] = domain.lowCorner( u ) + x;
            center[v] = domain.lowCorner( v ) + y;
            center[axis] =
                domain.lowCorner( axis ) + ( z < 0 ? z + period : z ) * finest;
            sections.push_back(
                { center, dx, h, 0.5 * ( layer.high - layer.low ) * finest,
                  kind, layer.level,
                  sheet::targetLevel( mesh, cfg, kind, predicted, layer.level,
                                      transition ),
                  predicted } );
        }
    }
    return sections;
}

} // namespace vof
} // namespace heliosk
#endif // end HELIOSK_VOF_SHEET_GEOMETRY_HPP

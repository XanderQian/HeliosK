//---------------------------------------------------------------------------//
/*!
  \file test_sheet_geometry.cpp
  \brief Distributed sheet thickness, rim and ligament recognition and AMR.
*/
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <vector>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "io/vof_output.hpp"
#include "vof/refinement.hpp"

namespace heliosk
{
namespace vof
{
namespace sheet_test
{
using Point = std::array<Scalar, 3>;
constexpr PhaseProperties properties{ 7000, 0.7, 0, 0, 0 };

//---------------------------------------------------------------------------//
inline GeometryConfig criteria()
{
    GeometryConfig cfg;
    cfg.enabled = true;
    cfg.axis = 2;
    cfg.interface_level = 0;
    cfg.film_cells = 6;
    cfg.rim_cells = 8;
    cfg.ligament_cells = 10;
    cfg.hysteresis = 1.2;
    return cfg;
}

//---------------------------------------------------------------------------//
//! Exact occupied fraction of a cell cut by two parallel planes.
inline Scalar slab( Scalar x, Scalar h, Scalar center, Scalar thickness )
{
    const Scalar lower = std::max( x - h / 2, center - thickness / 2 );
    const Scalar upper = std::min( x + h / 2, center + thickness / 2 );
    return std::max( Scalar( 0 ), upper - lower ) / h;
}

//---------------------------------------------------------------------------//
template <class F>
void cells( const Mesh& mesh, MixtureState& state, F&& visit )
{
    const auto q = Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(),
                                                        state.view() );
    const auto low = mesh.blockLowCorners<Kokkos::HostSpace>();
    const auto h = mesh.blockCellSizes<Kokkos::HostSpace>();
    const auto n = mesh.blockCells();
    const int g = mesh.haloWidth();
    for ( int b = 0; b < mesh.numLocalBlocks(); ++b )
    {
        const Scalar dx = h( b, 0 );
        for ( int i = g; i < g + n[0]; ++i )
            for ( int j = g; j < g + n[1]; ++j )
                for ( int k = g; k < g + n[2]; ++k )
                {
                    const Point x{ low( b, 0 ) + ( i - g + 0.5 ) * dx,
                                   low( b, 1 ) + ( j - g + 0.5 ) * dx,
                                   low( b, 2 ) + ( k - g + 0.5 ) * dx };
                    visit( x, dx, q( b, i, j, k, 0 ) );
                }
    }
    Kokkos::deep_copy( state.view(), q );
}

//---------------------------------------------------------------------------//
//! Sample a prescribed normal velocity at owned faces and both block ends.
template <class F>
void normalSpeed( const Mesh& mesh, Faces<1>& velocity, int axis, F&& speed )
{
    const auto w = Kokkos::create_mirror_view( faceViews( velocity )[axis] );
    const auto low = mesh.blockLowCorners<Kokkos::HostSpace>();
    const auto h = mesh.blockCellSizes<Kokkos::HostSpace>();
    const auto n = mesh.blockCells();
    const int g = mesh.haloWidth();
    for ( int b = 0; b < mesh.numLocalBlocks(); ++b )
        for ( int i = g; i < g + n[0] + ( axis == 0 ); ++i )
            for ( int j = g; j < g + n[1] + ( axis == 1 ); ++j )
                for ( int k = g; k < g + n[2] + ( axis == 2 ); ++k )
                {
                    const int p[3] = { i, j, k };
                    const Scalar x =
                        low( b, axis ) + ( p[axis] - g ) * h( b, axis );
                    w( b, i, j, k, 0 ) = speed( x );
                }
    Kokkos::deep_copy( faceViews( velocity )[axis], w );
}

//---------------------------------------------------------------------------//
inline Scalar liquidVolume( const Mesh& mesh, MixtureState& state )
{
    Scalar volume = 0;
    cells( mesh, state, [&]( const Point&, Scalar dx, Scalar c )
           { volume += c * dx * dx * dx; } );
    MPI_Allreduce( MPI_IN_PLACE, &volume, 1, MPI_DOUBLE, MPI_SUM,
                   mesh.globalGrid()->comm() );
    return volume;
}

//---------------------------------------------------------------------------//
//! Collect evidence before asserting so every rank enters the same collectives.
template <class Predicate>
int sectionCount( const std::vector<SheetSection>& sections, Predicate match )
{
    int count = static_cast<int>(
        std::count_if( sections.begin(), sections.end(), match ) );
    MPI_Allreduce( MPI_IN_PLACE, &count, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD );
    return count;
}

//---------------------------------------------------------------------------//
//! Optional snapshots for amr_figures.py. Adaptation leaves time fixed at zero.
inline void saveGeometry( const char* variable, const Mesh& mesh,
                          const MixtureState& state, const GeometryConfig& cfg,
                          int step )
{
    const auto grid = mesh.globalGrid();
    const char* path = std::getenv( variable );
    int save = path != nullptr;
    MPI_Bcast( &save, 1, MPI_INT, 0, grid->comm() );
    if ( !save )
        return;
    std::ofstream out;
    if ( grid->commRank() == 0 )
    {
        out.open( path, step > 1 ? std::ios::app : std::ios::trunc );
        out << std::setprecision( 17 );
        if ( step <= 1 )
            out << "step,time,x,y,z,dx,thickness,kind,level,target\n";
    }
    writeGeometry( out, mesh, state, cfg, step, 0 );
    if ( grid->commRank() == 0 )
    {
        out.close();
        save = out.good();
    }
    MPI_Bcast( &save, 1, MPI_INT, 0, grid->comm() );
    REQUIRE( save == 1 );
}
} // namespace sheet_test

//---------------------------------------------------------------------------//
TEST_CASE( "A thin sheet and its swollen outer rim have distinct AMR targets",
           "[vof][geometry][amr][mpi]" )
{
    using namespace sheet_test;
    Mesh mesh( MPI_COMM_WORLD, { 0, 0, 0 }, { 48, 48, 24 }, { 48, 48, 24 },
               { true, false, false }, 4, 2, { 8, 8, 8 } );
    MixtureState state( "sheet_with_rim", mesh.localGrid() );
    Kokkos::deep_copy( state.view(), 0. );
    // A circular rim runs along x. The flat part joins it on the low-y side.
    cells( mesh, state,
           []( const Point& x, Scalar dx, Scalar& c )
           {
               const Scalar y = x[1] - 32.5;
               const Scalar chord = 2 * std::sqrt( std::max( 0., 9 - y * y ) );
               c = slab( x[2], dx, 12, std::max( y < 0 ? 2.5 : 0., chord ) );
           } );
    const auto cfg = criteria();
    const auto sections = measureGeometry( mesh, state, cfg );
    const int film =
        sectionCount( sections,
                      []( const SheetSection& s )
                      {
                          return std::abs( s.center[1] - 16 ) < 2 &&
                                 s.kind == GeometryKind::Film && s.level == 0 &&
                                 s.target == 2 &&
                                 std::abs( s.thickness - 2.5 ) < 1.e-12;
                      } );
    const int rim =
        sectionCount( sections,
                      []( const SheetSection& s )
                      {
                          return std::abs( s.center[1] - 32.5 ) < 2 &&
                                 s.kind == GeometryKind::Rim &&
                                 s.thickness > 5 && s.target == 1;
                      } );
    REQUIRE( film > 0 );
    REQUIRE( rim > 0 );
}

//---------------------------------------------------------------------------//
TEST_CASE( "A periodic cylindrical ligament is distinct from a spherical drop",
           "[vof][geometry][amr][mpi]" )
{
    using namespace sheet_test;
    Mesh mesh( MPI_COMM_WORLD, { 0, 0, 0 }, { 48, 32, 32 }, { 48, 32, 32 },
               { true, false, false }, 4, 2, { 8, 8, 8 } );
    auto cfg = criteria();
    cfg.neck_cells = 16;
    MixtureState state( "cylinder_or_sphere", mesh.localGrid() );
    InitialCondition initial;
    initial.center = { 24, 16, 16 };
    initial.waves = 1;
    initial.radius = 3;
    initialize( state, mesh, properties, initial );
    const auto filament = measureGeometry( mesh, state, cfg );
    const int ligament = sectionCount(
        filament,
        []( const SheetSection& s )
        {
            return s.center[0] < 1 && std::abs( s.center[1] - 16 ) < 1 &&
                   s.kind == GeometryKind::Ligament && s.thickness > 5 &&
                   s.thickness <= 6 && s.target == 1;
        } );
    REQUIRE( ligament > 0 );
    auto neck = []( const SheetSection& s )
    { return s.kind == GeometryKind::Neck; };
    REQUIRE( sectionCount( filament, neck ) == 0 );

    // The two equally occupied columns straddle the y = 16 cell face.
    initial.radius = 0.8;
    initialize( state, mesh, properties, initial );
    const auto unresolved = measureGeometry( mesh, state, cfg );
    REQUIRE( sectionCount( unresolved,
                           []( const SheetSection& s )
                           {
                               return s.kind == GeometryKind::Ligament &&
                                      s.target == 2;
                           } ) == 2 * 48 );

    initial.waves = 0;
    initial.radius = 8;
    initialize( state, mesh, properties, initial );
    const auto sphere = measureGeometry( mesh, state, cfg );
    REQUIRE( sectionCount( sphere, neck ) == 0 );
    auto core = []( const SheetSection& s )
    {
        return std::abs( s.center[0] - 24 ) < 2 &&
               std::abs( s.center[1] - 16 ) < 2;
    };
    REQUIRE( sectionCount( sphere, core ) > 0 );
    REQUIRE( sectionCount( sphere,
                           [&]( const SheetSection& s )
                           {
                               return core( s ) &&
                                      ( s.kind != GeometryKind::Bulk ||
                                        s.target != cfg.interface_level );
                           } ) == 0 );
}

//---------------------------------------------------------------------------//
TEST_CASE( "Only a ligament neck reaches levels four and five",
           "[vof][geometry][amr][mpi][neck]" )
{
    using namespace sheet_test;
    constexpr Scalar um = 1.e-6;
    Mesh mesh( MPI_COMM_WORLD, { -16.5 * um, -4 * um, -4 * um },
               { 15.5 * um, 4 * um, 4 * um }, { 64, 16, 16 },
               { true, false, false }, 4, 5, { 8, 8, 8 } );
    MixtureState state( "ligament_neck", mesh.localGrid() );
    Kokkos::deep_copy( state.view(), 0. );
    // A one-micron waist joins two square shoulders of side three microns.
    // The aligned root cell faces preserve this width under phase transfer.
    cells( mesh, state,
           []( const Point& x, Scalar, Scalar& c )
           {
               const Scalar half =
                   std::abs( x[0] ) < 0.5 * um ? 0.5 * um : 1.5 * um;
               c = std::abs( x[1] ) < half && std::abs( x[2] ) < half ? 1 : 0;
           } );
    const Scalar volume = liquidVolume( mesh, state );
    REQUIRE( volume == Catch::Approx( 280 * um * um * um ).epsilon( 1.e-12 ) );
    auto cfg = criteria();
    cfg.structure_level = 1;
    const auto ordinary = measureGeometry( mesh, state, cfg );
    REQUIRE( sectionCount(
                 ordinary, []( const SheetSection& s )
                 { return s.kind == GeometryKind::Neck || s.target > 1; } ) ==
             0 );

    for ( int target : { 4, 5 } )
    {
        CAPTURE( target );
        cfg.neck_cells = target == 4 ? 24 : 48;
        REQUIRE( regrid( mesh, state, properties, 1, cfg ) );
        const auto grid = mesh.globalGrid();
        REQUIRE( grid->checkBalanceInvariant() );
        REQUIRE( liquidVolume( mesh, state ) ==
                 Catch::Approx( volume ).epsilon( 1.e-11 ) );
        const auto sections = measureGeometry( mesh, state, cfg );
        const int refined = sectionCount(
            sections,
            [&]( const SheetSection& s )
            {
                return s.kind == GeometryKind::Neck && s.level == target &&
                       s.target == target &&
                       std::abs( s.thickness - um ) < 1.e-12 * um &&
                       std::abs( s.center[0] ) < 0.25 * um &&
                       std::abs( s.center[1] ) < 0.25 * um;
            } );
        REQUIRE( refined > 0 );
        REQUIRE( sectionCount( sections,
                               []( const SheetSection& s )
                               {
                                   return s.kind != GeometryKind::Neck &&
                                          s.target > 1;
                               } ) == 0 );

        // Check actual leaves, including gas outside the projected liquid.
        int deepest = 0;
        Scalar reach = 0;
        for ( int gid = 0; gid < grid->numGlobalLeaves(); ++gid )
        {
            const auto& block = grid->globalLeaf( gid );
            deepest = std::max( deepest, block.level );
            if ( block.level != target )
                continue;
            const auto low = grid->blockLowCorner( block );
            for ( int d = 0; d < 3; ++d )
            {
                const Scalar half =
                    0.5 * mesh.blockCells()[d] * grid->cellSize( target, d );
                reach = std::max( reach, std::abs( low[d] + half ) );
            }
        }
        REQUIRE( deepest == target );
        REQUIRE( reach < 2 * um );
        saveGeometry( "HELIOSK_NECK_CSV", mesh, state, cfg, target - 3 );
    }
    // Both axial shoulders are present, but a subcell trace between them
    // cannot certify a physical neck or trigger the highest levels.
    const auto trace = []( Scalar x, Scalar y )
    {
        return std::abs( y ) > 0.5 ? 0. : std::abs( x ) > 1.5 ? 3. : 0.25;
    };
    REQUIRE( sheet::classify( 0.25, 1, trace, true ) != GeometryKind::Neck );
}

//---------------------------------------------------------------------------//
TEST_CASE( "Separate sheets preserve their volumes across a coarse-fine "
           "transition along the projection axis",
           "[vof][geometry][amr][mpi]" )
{
    using namespace sheet_test;
    Mesh mesh( MPI_COMM_WORLD, { 0, 0, 0 }, { 24, 32, 24 }, { 24, 32, 24 },
               { true, false, true }, 4, 1, { 8, 8, 8 } );
    using Flag = Cabana::Grid::RefineFlag;
    std::vector<Flag> flags( mesh.numLocalBlocks(), Flag::Keep );
    for ( int b = 0; b < mesh.numLocalBlocks(); ++b )
    {
        const auto& block = mesh.globalGrid()->localLeaf( b );
        if ( block.coord[0] == 1 && block.coord[1] == 0 )
            flags[b] = Flag::Refine;
    }
    REQUIRE( mesh.adapt( flags, 0 ) );
    MixtureState state( "separate_sheets", mesh.localGrid() );
    Kokkos::deep_copy( state.view(), 0. );
    // One layer crosses y = 8 where the normal cell size doubles. A wide
    // gas gap separates it from the second layer on the same projections.
    cells( mesh, state, []( const Point& x, Scalar dx, Scalar& c )
           { c = slab( x[1], dx, 8, 2.5 ) + slab( x[1], dx, 24, 3.5 ); } );
    auto cfg = criteria();
    cfg.axis = 1;
    const auto sections = measureGeometry( mesh, state, cfg );
    const int broken_layers =
        sectionCount( sections,
                      []( const SheetSection& s )
                      {
                          const Scalar expected = s.center[1] < 16 ? 2.5 : 3.5;
                          return std::abs( s.thickness - expected ) > 1.e-12;
                      } );
    REQUIRE( broken_layers == 0 );
    // A coarse sheet overlaid by a finer footprint keeps its own spacing
    // for the resolution test. Its contribution to area uses that footprint.
    REQUIRE( sectionCount( sections,
                           []( const SheetSection& s )
                           {
                               return s.center[1] > 16 && s.dx == 0.5 &&
                                      s.level == 0;
                           } ) == 16 * 48 );
    Scalar volume[2]{};
    for ( const auto& s : sections )
        volume[s.center[1] < 16 ? 0 : 1] += s.dx * s.dx * s.thickness;
    MPI_Allreduce( MPI_IN_PLACE, volume, 2, MPI_DOUBLE, MPI_SUM,
                   MPI_COMM_WORLD );
    REQUIRE( volume[0] == Catch::Approx( 24 * 24 * 2.5 ).epsilon( 1.e-12 ) );
    REQUIRE( volume[1] == Catch::Approx( 24 * 24 * 3.5 ).epsilon( 1.e-12 ) );
    REQUIRE( volume[0] + volume[1] ==
             Catch::Approx( liquidVolume( mesh, state ) ).epsilon( 1.e-12 ) );

    // Compression in the first layer and expansion in the second must
    // never cancel one another across a gas gap in the same column.
    Faces<1> velocity( mesh.localGrid() );
    normalSpeed( mesh, velocity, cfg.axis,
                 []( Scalar y ) { return std::abs( y - 16 ) - 8; } );
    cfg.predictive = true;
    const auto prediction = measureGeometry( mesh, state, cfg, &velocity, 0.5 );
    REQUIRE( sectionCount( prediction,
                           []( const SheetSection& s )
                           {
                               const Scalar expected =
                                   s.center[1] < 16 ? 1.25 : 3.5;
                               return std::abs( s.predicted_thickness -
                                                expected ) > 1.e-12;
                           } ) == 0 );
}

//---------------------------------------------------------------------------//
TEST_CASE(
    "A disk with a toroidal rim and attached strands selects three levels",
    "[vof][geometry][amr][mpi][rim]" )
{
    using namespace sheet_test;
    constexpr Scalar um = 1.e-6;
    Mesh mesh( MPI_COMM_WORLD, { -80 * um, -56 * um, -8 * um },
               { 80 * um, 56 * um, 8 * um }, { 160, 112, 16 },
               { false, false, false }, 4, 2, { 8, 8, 8 } );
    MixtureState state( "disk", mesh.localGrid() );
    Kokkos::deep_copy( state.view(), 0. );
    // Prescribe the three shapes only once. Every new child must come
    // from geometric transfer of the original coarse-grid liquid.
    cells( mesh, state,
           []( const Point& x, Scalar dx, Scalar& c )
           {
               const Scalar r = std::hypot( x[0], x[1] ) / um;
               const Scalar y = x[1] / um;
               const Scalar d = r - 38;
               Scalar h =
                   std::max( r < 38 ? 4.5 : 0.,
                             2 * std::sqrt( std::max( 0., 16 - d * d ) ) );
               if ( std::abs( x[0] ) < 72 * um )
                   h = std::max(
                       h, 2 * std::sqrt( std::max( 0., 1.96 - y * y ) ) );
               c = slab( x[2], dx, 0, h * um );
           } );
    auto cfg = criteria();
    cfg.film_cells = 4;
    cfg.rim_cells = 10;
    const Scalar volume = liquidVolume( mesh, state );
    REQUIRE( regrid( mesh, state, properties, 6, cfg ) );
    REQUIRE( mesh.globalGrid()->checkBalanceInvariant() );
    REQUIRE( liquidVolume( mesh, state ) ==
             Catch::Approx( volume ).epsilon( 1.e-11 ) );
    const auto sections = measureGeometry( mesh, state, cfg );
    CHECK( sectionCount( sections,
                         []( const SheetSection& s )
                         {
                             return s.kind == GeometryKind::Film &&
                                    s.level == 0 &&
                                    std::hypot( s.center[0], s.center[1] ) <
                                        6 * um;
                         } ) > 0 );
    CHECK( sectionCount( sections,
                         []( const SheetSection& s )
                         {
                             return s.kind == GeometryKind::Rim &&
                                    s.level == 1 &&
                                    std::abs( s.center[1] ) > 36 * um;
                         } ) > 0 );
    CHECK( sectionCount( sections,
                         []( const SheetSection& s )
                         {
                             return s.kind == GeometryKind::Ligament &&
                                    s.level == 2 &&
                                    std::abs( s.center[0] ) > 50 * um;
                         } ) > 0 );

    saveGeometry( "HELIOSK_RIM_CSV", mesh, state, cfg, 0 );
}

//---------------------------------------------------------------------------//
TEST_CASE( "A subcell film crossing the normal periodic seam is a single layer",
           "[vof][geometry][amr][mpi]" )
{
    using namespace sheet_test;
    Mesh mesh( MPI_COMM_WORLD, { 0, 0, 0 }, { 16, 16, 16 }, { 16, 16, 16 },
               { true, true, true }, 4, 2, { 8, 8, 8 } );
    MixtureState state( "periodic_film", mesh.localGrid() );
    Kokkos::deep_copy( state.view(), 0. );
    cells( mesh, state, []( const Point& x, Scalar dx, Scalar& c )
           { c = slab( std::remainder( x[0], 16. ), dx, 0, 0.04 ); } );
    auto cfg = criteria();
    cfg.axis = 0;
    const auto sections = measureGeometry( mesh, state, cfg );
    REQUIRE( sectionCount( sections,
                           []( const SheetSection& s )
                           {
                               return s.kind == GeometryKind::Film &&
                                      s.target == 2 &&
                                      std::abs( s.thickness - 0.04 ) < 1.e-12;
                           } ) == 16 * 16 );

    Faces<1> velocity( mesh.localGrid() );
    normalSpeed( mesh, velocity, cfg.axis,
                 []( Scalar x ) { return -0.5 * std::remainder( x, 16. ); } );
    cfg.predictive = true;
    const auto prediction = measureGeometry( mesh, state, cfg, &velocity, 1 );
    REQUIRE( sectionCount( prediction,
                           []( const SheetSection& s )
                           {
                               return std::abs( s.predicted_thickness - 0.02 ) <
                                      1.e-12;
                           } ) == 16 * 16 );
}

//---------------------------------------------------------------------------//
TEST_CASE( "Thin sheet protection precedes a rim or ligament and reserves L5",
           "[vof][geometry][amr][mpi][sheet_trigger]" )
{
    using namespace sheet_test;
    Mesh mesh( MPI_COMM_WORLD, { 0, 0, 0 }, { 16, 16, 16 }, { 16, 16, 16 },
               { true, true, false }, 4, 5, { 8, 8, 8 } );
    auto cfg = criteria();
    cfg.structure_level = 4;
    cfg.neck_cells = 10;
    cfg.film_cells = 3;
    const auto film = GeometryKind::Film;
    REQUIRE( sheet::targetLevel( mesh, cfg, film, 2, 0 ) == 1 );
    cfg.pre_refine_thickness = 2;
    REQUIRE( sheet::targetLevel( mesh, cfg, film, 2, 0 ) == 4 );
    REQUIRE( sheet::targetLevel( mesh, cfg, film, 2.2, 4 ) == 4 );
    REQUIRE( sheet::targetLevel( mesh, cfg, film, 2.5, 4 ) == 1 );
    REQUIRE( sheet::targetLevel( mesh, cfg, GeometryKind::Rim, 2, 0 ) == 4 );
    REQUIRE( sheet::targetLevel( mesh, cfg, GeometryKind::Ligament, 2, 0 ) ==
             4 );
    REQUIRE( sheet::targetLevel( mesh, cfg, GeometryKind::Neck, .4, 4 ) == 5 );
    REQUIRE( sheet::targetLevel( mesh, cfg, GeometryKind::Bulk, 1, 0 ) == 0 );
    REQUIRE( sheet::targetLevel( mesh, cfg, GeometryKind::Bulk, 1, 0, true ) ==
             4 );
    REQUIRE( sheet::spansSheet( 2, 1, []( Scalar x, Scalar )
                                { return x > 0 ? 3. : 1.; } ) );
    REQUIRE_FALSE( sheet::spansSheet( 2, 1, []( Scalar x, Scalar )
                                      { return x > 0 ? 3. : 0.; } ) );
}

//---------------------------------------------------------------------------//
TEST_CASE( "Film, rim, ligament and neck have independent refinement limits",
           "[vof][geometry][amr][mpi][predictive]" )
{
    using namespace sheet_test;
    Mesh mesh( MPI_COMM_WORLD, { 0, 0, 0 }, { 256, 256, 256 }, { 16, 16, 16 },
               { true, true, false }, 4, 7, { 8, 8, 8 } );
    auto cfg = criteria();
    cfg.interface_level = 3;
    cfg.structure_level = 4;
    cfg.pre_refine_thickness = 16;
    cfg.neck_cells = 12;
    const auto film = GeometryKind::Film;
    const auto rim = GeometryKind::Rim;
    const auto strand = GeometryKind::Ligament;
    const auto neck = GeometryKind::Neck;
    const auto bulk = GeometryKind::Bulk;
    // Without overrides, inherited ceilings retain the original rule.
    REQUIRE( sheet::targetLevel( mesh, cfg, film, 1.7, 4 ) == 4 );
    REQUIRE( sheet::targetLevel( mesh, cfg, rim, 1.7, 4 ) == 4 );
    REQUIRE( sheet::targetLevel( mesh, cfg, strand, 1.7, 4 ) == 4 );
    REQUIRE( sheet::targetLevel( mesh, cfg, neck, 1.7, 4 ) == 7 );
    cfg.film_level = 6;
    cfg.rim_level = 5;
    cfg.ligament_level = 6;
    cfg.neck_level = 7;
    REQUIRE( sheet::targetLevel( mesh, cfg, film, 16, 3 ) == 4 );
    REQUIRE( sheet::targetLevel( mesh, cfg, film, 3.2, 4 ) == 5 );
    REQUIRE( sheet::targetLevel( mesh, cfg, film, 3.2, 6 ) == 6 );
    REQUIRE( sheet::targetLevel( mesh, cfg, film, 1.7, 4 ) == 6 );
    REQUIRE( sheet::targetLevel( mesh, cfg, rim, 1.7, 4 ) == 5 );
    REQUIRE( sheet::targetLevel( mesh, cfg, strand, 1.7, 4 ) == 6 );
    REQUIRE( sheet::targetLevel( mesh, cfg, neck, 1.7, 4 ) == 7 );
    REQUIRE( sheet::targetLevel( mesh, cfg, bulk, 1.7, 4, true ) == 6 );
    REQUIRE( sheet::targetLevel( mesh, cfg, bulk, 1.7, 4 ) == 3 );
    cfg.rim_level = 3;
    cfg.neck_level = 6;
    REQUIRE( sheet::targetLevel( mesh, cfg, rim, 1, 4 ) == 3 );
    REQUIRE( sheet::targetLevel( mesh, cfg, neck, 1, 4 ) == 6 );
}

//---------------------------------------------------------------------------//
TEST_CASE( "A thinning sheet receives its forecast before either surface moves",
           "[vof][geometry][amr][mpi][predictive]" )
{
    using namespace sheet_test;
    Mesh mesh( MPI_COMM_WORLD, { 0, 0, 0 }, { 16, 16, 16 }, { 16, 16, 16 },
               { true, true, false }, 4, 2, { 8, 8, 8 } );
    auto cfg = criteria();
    cfg.structure_level = 1;
    cfg.film_level = 2;
    cfg.film_cells = 4;
    cfg.predictive = true;
    MixtureState state( "thinning_film", mesh.localGrid() );
    Kokkos::deep_copy( state.view(), 0. );
    cells( mesh, state, []( const Point& p, Scalar dx, Scalar& c )
           { c = slab( p[2], dx, 8, 4.5 ); } );
    const Scalar volume = liquidVolume( mesh, state );
    Faces<1> velocity( mesh.localGrid() );
    normalSpeed( mesh, velocity, cfg.axis, []( Scalar ) { return 12.; } );
    REQUIRE_FALSE( regrid( mesh, state, properties, 1, cfg, &velocity, 1 ) );
    normalSpeed( mesh, velocity, cfg.axis,
                 []( Scalar z ) { return 12 - 0.75 * ( z - 8 ); } );
    REQUIRE_FALSE( regrid( mesh, state, properties, 1, cfg, &velocity, 0 ) );
    cfg.predictive = false;
    REQUIRE_FALSE( regrid( mesh, state, properties, 1, cfg, &velocity, 1 ) );
    cfg.predictive = true;
    const auto sections = measureGeometry( mesh, state, cfg, &velocity, 1 );
    REQUIRE( sectionCount( sections,
                           []( const SheetSection& s )
                           {
                               return s.kind == GeometryKind::Film &&
                                      s.target == 2 && s.thickness == 4.5 &&
                                      s.predicted_thickness == 1.125;
                           } ) == 16 * 16 );

    // With opposite strains the two signed half-layer rates cancel.
    normalSpeed( mesh, velocity, cfg.axis,
                 []( Scalar z ) { return 0.75 * std::abs( z - 8 ); } );
    REQUIRE_FALSE( regrid( mesh, state, properties, 1, cfg, &velocity, 1 ) );
    normalSpeed( mesh, velocity, cfg.axis,
                 []( Scalar z ) { return -0.75 * ( z - 8 ); } );
    // Refining twice requires carrying the forecast across the first
    // repartition. The remapped thickness alone would not request L2.
    REQUIRE( regrid( mesh, state, properties, 1, cfg, &velocity, 1 ) );
    REQUIRE( mesh.globalGrid()->checkBalanceInvariant() );
    REQUIRE( liquidVolume( mesh, state ) ==
             Catch::Approx( volume ).epsilon( 1.e-12 ) );
    const auto refined = measureGeometry( mesh, state, cfg );
    REQUIRE( sectionCount( refined,
                           []( const SheetSection& s )
                           {
                               return s.level == 2 && s.target == 1 &&
                                      s.predicted_thickness == s.thickness;
                           } ) == 64 * 64 );
}

//---------------------------------------------------------------------------//
TEST_CASE( "A localized L5 waist reaches L7 without raising the entire strand",
           "[vof][geometry][amr][mpi][predictive][neck]" )
{
    using namespace sheet_test;
    Mesh mesh( MPI_COMM_WORLD, { -8, -8, -8 }, { 8, 8, 8 }, { 16, 16, 16 },
               { false, false, false }, 4, 7, { 8, 8, 8 } );
    auto cfg = criteria();
    cfg.interface_level = 5;
    InitialCondition region;
    region.center = { 0, 0, 0 };
    region.radius = 0.5;
    refineInitial( mesh, region, 0, cfg );
    MixtureState state( "localized_neck", mesh.localGrid() );
    Kokkos::deep_copy( state.view(), 0. );
    cells( mesh, state,
           []( const Point& p, Scalar, Scalar& c )
           {
               const Scalar half =
                   std::abs( p[0] ) < 1. / 32 ? 1. / 32 : 3. / 32;
               c = std::abs( p[0] ) < 0.375 && std::abs( p[1] ) < half &&
                           std::abs( p[2] ) < half
                       ? 1
                       : 0;
           } );
    const Scalar volume = liquidVolume( mesh, state );
    cfg.interface_level = 3;
    cfg.structure_level = 4;
    cfg.film_level = 6;
    cfg.rim_level = 5;
    cfg.ligament_level = 6;
    cfg.neck_level = 7;
    cfg.ligament_cells = 6;
    cfg.neck_cells = 8;
    cfg.predictive = true;
    const auto coarse = measureGeometry( mesh, state, cfg );
    REQUIRE( sectionCount( coarse,
                           []( const SheetSection& s )
                           {
                               return s.kind == GeometryKind::Neck &&
                                      s.level == 5 && s.target == 7;
                           } ) > 0 );
    REQUIRE( regrid( mesh, state, properties, 1, cfg ) );
    REQUIRE( mesh.globalGrid()->checkBalanceInvariant() );
    REQUIRE( liquidVolume( mesh, state ) ==
             Catch::Approx( volume ).epsilon( 1.e-12 ) );
    const auto refined = measureGeometry( mesh, state, cfg );
    REQUIRE( sectionCount( refined,
                           []( const SheetSection& s )
                           {
                               return s.kind == GeometryKind::Neck &&
                                      s.level == 7 && s.target == 7;
                           } ) > 0 );
    REQUIRE( sectionCount(
                 refined, []( const SheetSection& s )
                 { return std::abs( s.center[0] ) > 0.3 && s.level < 7; } ) >
             0 );
}

//---------------------------------------------------------------------------//
TEST_CASE(
    "The sheet trigger protects an intact film with conservative transfer",
    "[vof][geometry][amr][mpi][sheet_trigger]" )
{
    using namespace sheet_test;
    Mesh mesh( MPI_COMM_WORLD, { 0, 0, 0 }, { 16, 16, 16 }, { 16, 16, 16 },
               { true, true, false }, 4, 2, { 8, 8, 8 } );
    auto cfg = criteria();
    cfg.film_cells = 3;
    cfg.pre_refine_thickness = 4;
    MixtureState state( "intact_film", mesh.localGrid() );
    Kokkos::deep_copy( state.view(), 0. );
    cells( mesh, state, []( const Point& p, Scalar dx, Scalar& c )
           { c = slab( p[2], dx, 8, 3.75 ); } );
    const Scalar volume = liquidVolume( mesh, state );
    REQUIRE( regrid( mesh, state, properties, 1, cfg ) );
    REQUIRE( mesh.globalGrid()->checkBalanceInvariant() );
    REQUIRE( liquidVolume( mesh, state ) ==
             Catch::Approx( volume ).epsilon( 1.e-12 ) );
    const auto layers = measureGeometry( mesh, state, cfg );
    REQUIRE( sectionCount(
                 layers, []( const SheetSection& s )
                 { return s.level == 2 && s.kind == GeometryKind::Film; } ) ==
             64 * 64 );
}

//---------------------------------------------------------------------------//
TEST_CASE( "Geometry AMR follows a moving sheet and releases obsolete levels",
           "[vof][geometry][amr][mpi]" )
{
    using namespace sheet_test;
    Mesh mesh( MPI_COMM_WORLD, { 0, 0, 0 }, { 24, 24, 48 }, { 24, 24, 48 },
               { true, true, false }, 4, 1, { 8, 8, 8 } );
    MixtureState state( "moving_sheet", mesh.localGrid() );
    const auto cfg = criteria();
    const int roots = mesh.numGlobalBlocks();
    // Prescribe a fresh exact sheet at each position. The subsequent
    // refinement and restriction use the solver's actual phase transfer.
    auto place = [&]( Scalar z, Scalar thickness )
    {
        Kokkos::deep_copy( state.view(), 0. );
        cells( mesh, state, [&]( const Point& x, Scalar dx, Scalar& c )
               { c = slab( x[2], dx, z, thickness ); } );
    };
    auto move = [&]( Scalar z, Scalar thickness )
    {
        place( z, thickness );
        REQUIRE( regrid( mesh, state, properties, 2, cfg ) );
        REQUIRE( mesh.globalGrid()->checkBalanceInvariant() );
        REQUIRE( liquidVolume( mesh, state ) ==
                 Catch::Approx( 24 * 24 * thickness ).epsilon( 1.e-12 ) );
    };
    const Mesh::BlockId lower{ 0, { 1, 1, 1 } };
    const Mesh::BlockId upper{ 0, { 1, 1, 4 } };
    move( 12, 2.5 );
    REQUIRE( mesh.globalGrid()->findLeafGid( lower ) < 0 );
    REQUIRE( mesh.globalGrid()->findLeafGid( upper ) >= 0 );
    move( 36, 2.5 );
    REQUIRE( mesh.globalGrid()->findLeafGid( lower ) >= 0 );
    REQUIRE( mesh.globalGrid()->findLeafGid( upper ) < 0 );

    // At 6.5 coarse cells the nominal budget is met, but the 20 percent
    // coarsening margin still protects the already refined sheet.
    place( 36, 6.5 );
    const auto sections = measureGeometry( mesh, state, cfg );
    const int retained =
        sectionCount( sections,
                      []( const SheetSection& s )
                      {
                          return s.kind == GeometryKind::Film && s.level == 1 &&
                                 s.target == 1;
                      } );
    REQUIRE( retained > 0 );
    move( 36, 8 );
    REQUIRE( mesh.numGlobalBlocks() == roots );

    // Default geometry settings must leave legacy interface AMR active.
    GeometryConfig disabled;
    REQUIRE_FALSE( disabled.enabled );
    REQUIRE( regrid( mesh, state, properties, 2, disabled ) );
    REQUIRE( mesh.numGlobalBlocks() > roots );
}

} // namespace vof
} // namespace heliosk

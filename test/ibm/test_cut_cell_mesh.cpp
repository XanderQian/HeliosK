#include <algorithm>
#include <array>
#include <functional>

#include <Cabana_Grid.hpp>
#include <catch2/catch_test_macros.hpp>

#include "../mesh/conserved_integral.hpp"
#include "ibm/cut_cell_mesh.hpp"
#include "ibm/ghost_extrapolation.hpp"
#include "ibm/solid_geometry.hpp"
#include "mesh/mesh.hpp"
#include "solver/compressible_scheme.hpp"

using heliosk::Dim;
using heliosk::ReconstructorType;
using heliosk::Scalar;
using heliosk::ibm::BlockClass;
using heliosk::ibm::BoxConfig;
using heliosk::ibm::CutCellMesh;
using heliosk::ibm::SolidGeometry;
using heliosk::ibm::SphereConfig;
using heliosk::mesh::Mesh;

TEST_CASE( "CutCellMesh classifies blocks, locks AMR max_level, and packs "
           "exact ghost layer depth",
           "[ibm]" )
{
    std::array<Scalar, Dim> low{}, high{};
    high.fill( Scalar( 1.0 ) );
    std::array<int, Dim> ncells{}, block_hint{};
    ncells.fill( 24 );
    block_hint.fill( 8 );
    std::array<bool, Dim> periodic{};
    periodic.fill( false );
    std::array<bool, Dim> refine_dim{};
    refine_dim.fill( true );

    const int ng = ReconstructorType::requiredNumGhost();
    const int max_level = 2;

    Mesh<Scalar, Dim> mesh( MPI_COMM_WORLD, low, high, ncells, periodic, ng,
                            max_level, block_hint, refine_dim );

    SolidGeometry<Dim> scene;
    SphereConfig sp;
    sp.center.fill( Scalar( 0.5 ) );
    sp.radius = Scalar( 0.18 );
    scene.addSphere( sp );

    BoxConfig bx;
    bx.low.fill( Scalar( 0.72 ) );
    bx.high.fill( Scalar( 0.85 ) );
    scene.addBox( bx );
    scene.build();

    // Refine all blocks touching embedded geometry to max_level.
    for ( int pass = 0; pass < max_level; ++pass )
    {
        std::vector<Cabana::Grid::RefineFlag> flags(
            mesh.numLocalBlocks(), Cabana::Grid::RefineFlag::Keep );
        CutCellMesh<Scalar, Dim>::evaluateGeometryRefinementFlags( mesh, scene,
                                                                   ng, flags );
        if ( !mesh.adapt( flags, 1 ) )
            break;
    }

    CutCellMesh<Scalar, Dim> cut_mesh;
    cut_mesh.rebuild( mesh, scene, ng );

    REQUIRE( cut_mesh.isActive() );
    REQUIRE( cut_mesh.numSolidGhost() == ng );
    REQUIRE( cut_mesh.numPureFluidBlocks() + cut_mesh.numPureSolidBlocks() +
                 cut_mesh.numCutBlocks() ==
             cut_mesh.numLocalBlocks() );

    // Every intersecting block on finest level must be at max_level and must
    // refuse derefinement.
    std::vector<Cabana::Grid::RefineFlag> post_flags(
        mesh.numLocalBlocks(), Cabana::Grid::RefineFlag::Derefine );
    CutCellMesh<Scalar, Dim>::evaluateGeometryRefinementFlags( mesh, scene, ng,
                                                               post_flags );
    auto h_cls = Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(),
                                                      cut_mesh.blockClasses() );
    const auto& ggrid = *mesh.globalGrid();
    if ( ggrid.commSize() > 1 )
    {
        CHECK( cut_mesh.solidGhostDonors( 2 ) == nullptr );
        CHECK( cut_mesh.solidGhostDonors( ng + 1 ) == nullptr );
    }
    int global_cut = 0;
    int local_cut = cut_mesh.numCutBlocks();
    MPI_Allreduce( &local_cut, &global_cut, 1, MPI_INT, MPI_SUM,
                   MPI_COMM_WORLD );
    REQUIRE( global_cut > 0 );

    for ( int b = 0; b < mesh.numLocalBlocks(); ++b )
    {
        if ( post_flags[b] != Cabana::Grid::RefineFlag::Derefine )
            REQUIRE( ggrid.localLeaf( b ).level == max_level );
        if ( h_cls( b ) == static_cast<int>( BlockClass::CutBlock ) )
            REQUIRE( ggrid.localLeaf( b ).level == max_level );
    }

    // Check total ghost layers match offsets monotonically across all ranks.
    const auto& offsets = cut_mesh.solidGhostLayerOffsets();
    REQUIRE( static_cast<int>( offsets.size() ) == ng + 1 );
    for ( int l = 1; l <= ng; ++l )
        REQUIRE( offsets[l] >= offsets[l - 1] );
    int global_ghost = 0;
    int local_ghost = cut_mesh.totalSolidGhostCells();
    MPI_Allreduce( &local_ghost, &global_ghost, 1, MPI_INT, MPI_SUM,
                   MPI_COMM_WORLD );
    REQUIRE( global_ghost > 0 );
}

namespace ibm_test
{
// Run the same extrapolation kernels with the original per-layer exchange.
struct ExtrapolationMesh : CutCellMesh<Scalar, Dim>
{
    bool full_exchange = false;
    const SolidGhostDonors* solidGhostDonors( int layer ) const
    {
        return full_exchange ? nullptr : CutCellMesh::solidGhostDonors( layer );
    }
};
} // namespace ibm_test

TEST_CASE( "Sparse solid ghost donors match full layer exchanges",
           "[ibm][amr][extrapolation]" )
{
    using heliosk::ConservedField;
    using heliosk::ModelType;
    using heliosk::ibm::ExtrapolationOrder;
    using heliosk::mesh::component;
    using C = ModelType::ConservedIndex;
    constexpr int ng = 4;
    std::array<Scalar, Dim> high;
    std::array<int, Dim> cells, block;
    high.fill( 1 );
    cells.fill( 32 );
    block.fill( 8 );
    Mesh<Scalar, Dim> mesh( MPI_COMM_SELF, {}, high, cells, {}, ng, 1, block );
    SolidGeometry<Dim> scene;
    SphereConfig sphere;
    sphere.center.fill( 0.5 );
    sphere.radius = 0.24;
    scene.addSphere( sphere );
    scene.build();
    ibm_test::ExtrapolationMesh solid;
    solid.rebuild( mesh, scene, ng );
    REQUIRE( solid.solidGhostDonors( 2 ) != nullptr );
    REQUIRE( solid.solidGhostDonors( 2 )->extent( 0 ) > 0 );
    REQUIRE( solid.solidGhostDonors( ng + 1 ) != nullptr );
    REQUIRE( solid.solidGhostDonors( ng + 1 )->extent( 0 ) > 0 );

    ConservedField sparse( "sparse", mesh.localGrid() );
    ConservedField full( "full", mesh.localGrid() );
    const auto own =
        sparse.indexSpace( Cabana::Grid::Own(), Cabana::Grid::Local() );
    auto initial = Kokkos::create_mirror( sparse.view() );
    Kokkos::deep_copy( initial, Scalar( 0 ) );
    for ( int b = 0; b < mesh.numLocalBlocks(); ++b )
        for ( int i = own.min( 1 ); i < own.max( 1 ); ++i )
            for ( int j = own.min( 2 ); j < own.max( 2 ); ++j )
                for ( int k = heliosk::test::firstK( own );
                      k < heliosk::test::pastLastK( own ); ++k )
                {
                    component( initial, b, i, j, k, C::rho ) =
                        1 + 0.003 * ( b + i + 2 * j + 3 * k );
                    component( initial, b, i, j, k, C::rhou ) =
                        0.01 * ( b + i );
                    component( initial, b, i, j, k, C::E ) = 4 + 0.01 * j;
                }

    const heliosk::EOSParams params{ 1.4 };
    for ( const auto order :
          { ExtrapolationOrder::Constant, ExtrapolationOrder::Linear } )
    {
        for ( auto* state : { &sparse, &full } )
        {
            Kokkos::deep_copy( state->view(), initial );
            state->fillGhosts();
            solid.full_exchange = state == &full;
            int exchanges = 0;
            const std::function<void( ConservedField& )> exchange =
                [&]( ConservedField& u )
            {
                ++exchanges;
                u.fillGhosts();
            };
            heliosk::ibm::extrapolateSolidGhosts<ModelType>(
                *state, solid, params, order, exchange );
            CHECK( exchanges == ( solid.full_exchange ? ng : 0 ) );
        }
        const auto a = Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(),
                                                            sparse.view() );
        const auto b = Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(),
                                                            full.view() );
        // Include the full halo, even corners and cells outside the wall
        // stencil.
        REQUIRE( a.span_is_contiguous() );
        CHECK( std::equal( a.data(), a.data() + a.size(), b.data() ) );
    }

    // A solid crossing a physical face requires the original boundary fill.
    solid.full_exchange = false;
    sphere.center[0] = 0;
    SolidGeometry<Dim> wall;
    wall.addSphere( sphere );
    wall.build();
    solid.rebuild( mesh, wall, ng );
    CHECK( solid.solidGhostDonors( 2 ) == nullptr );
    CHECK( solid.solidGhostDonors( ng + 1 ) == nullptr );

    // The fourth mirrored boundary donor can change even when the two-cell
    // inter-layer stencil is entirely in the domain.
    SphereConfig near_face = sphere;
    near_face.center[0] = 0.25;
    near_face.radius = 0.168;
    SolidGeometry<Dim> near_wall;
    near_wall.addSphere( near_face );
    near_wall.build();
    solid.rebuild( mesh, near_wall, ng );
    CHECK( solid.solidGhostDonors( 2 ) != nullptr );
    CHECK( solid.solidGhostDonors( ng + 1 ) == nullptr );

    auto thin_cells = cells;
    auto thin_block = block;
    thin_cells.back() = thin_block.back() = 3;
    std::array<bool, Dim> periodic{};
    periodic.back() = true;
    Mesh<Scalar, Dim> thin( MPI_COMM_SELF, {}, high, thin_cells, periodic, ng,
                            0, thin_block );
    solid.rebuild( thin, scene, ng );
    CHECK( solid.solidGhostDonors( ng + 1 ) == nullptr );

    // Split the original sphere across a coarse/fine interface.
    using Flag = Cabana::Grid::RefineFlag;
    std::vector<Flag> flags( mesh.numLocalBlocks(), Flag::Keep );
    for ( int b = 0; b < mesh.numLocalBlocks(); ++b )
        if ( mesh.globalGrid()->localLeaf( b ).coord[0] >= 2 )
            flags[b] = Flag::Refine;
    REQUIRE( mesh.adapt( flags, 0 ) );
    solid.rebuild( mesh, scene, ng );
    CHECK( solid.solidGhostDonors( 2 ) == nullptr );
    CHECK( solid.solidGhostDonors( ng + 1 ) == nullptr );

    // A donor six fine cells from the coarse block contributes to the
    // restricted halo even though the ordinary halo is only four cells.
    near_face.center[0] = 0.75;
    near_face.radius = 0.16;
    SolidGeometry<Dim> near_coarse;
    near_coarse.addSphere( near_face );
    near_coarse.build();
    solid.rebuild( mesh, near_coarse, ng );
    CHECK( solid.solidGhostDonors( 2 ) != nullptr );
    CHECK( solid.solidGhostDonors( ng + 1 ) == nullptr );
}

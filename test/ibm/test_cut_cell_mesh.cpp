#include <array>

#include <Cabana_Grid.hpp>
#include <catch2/catch_test_macros.hpp>

#include "ibm/cut_cell_mesh.hpp"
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

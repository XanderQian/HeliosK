#include <array>
#include <stdexcept>
#include <vector>

#include <Cabana_Grid.hpp>
#include <catch2/catch_test_macros.hpp>

#include "types.hpp"

using Cabana::Grid::AdaptiveBlockId;
using Cabana::Grid::AdaptiveMesh;
using Cabana::Grid::createAdaptiveGlobalGrid;
using Cabana::Grid::createAdaptiveGlobalMesh;
using Cabana::Grid::RefineFlag;
using Cabana::Grid::resolveAdaptiveBlockShape;
using heliosk::Dim;
using heliosk::Scalar;

TEST_CASE(
    "resolveAdaptiveBlockShape handles full-dimensional and quasi-1D grids",
    "[amr][octree]" )
{
    std::array<int, Dim> ncells{};
    ncells.fill( 64 );

    const auto full_shape = resolveAdaptiveBlockShape<Dim>( ncells, 3, 2 );
    for ( std::size_t d = 0; d < Dim; ++d )
    {
        REQUIRE( full_shape.block_cells[d] == 16 );
        REQUIRE( full_shape.root_blocks[d] == 4 );
        REQUIRE( full_shape.refine_ratio[d] == 2 );
    }

    // Quasi-1D 128 x 1 [x 1]: transverse axes automatically stay unrefined.
    std::array<int, Dim> q1d{};
    q1d.fill( 1 );
    q1d[0] = 128;
    const auto q1d_shape = resolveAdaptiveBlockShape<Dim>( q1d, 3, 2 );
    REQUIRE( q1d_shape.block_cells[0] == 16 );
    REQUIRE( q1d_shape.root_blocks[0] == 8 );
    REQUIRE( q1d_shape.refine_ratio[0] == 2 );
    for ( std::size_t d = 1; d < Dim; ++d )
    {
        REQUIRE( q1d_shape.block_cells[d] == 1 );
        REQUIRE( q1d_shape.root_blocks[d] == 1 );
        REQUIRE( q1d_shape.refine_ratio[d] == 1 );
    }

    // Odd or too-narrow explicit block_cells on a refinable axis must throw.
    std::array<int, Dim> bad_hint{};
    bad_hint.fill( 4 ); // 4 / 2 = 2 < halo_width = 3
    REQUIRE_THROWS_AS( resolveAdaptiveBlockShape<Dim>( ncells, 3, 2, bad_hint ),
                       std::runtime_error );
}

TEST_CASE( "GlobalGrid<AdaptiveMesh> enforces 2:1 balance across faces, edges, "
           "and corners and coarsens siblings safely",
           "[amr][octree]" )
{
    std::array<Scalar, Dim> low{}, high{};
    high.fill( Scalar( 1.0 ) );
    std::array<int, Dim> ncells{}, block_hint{};
    ncells.fill( 32 );
    block_hint.fill( 8 );
    if constexpr ( Dim == 3 )
    {
        ncells[2] = 1;
        block_hint[2] = 1;
    }
    std::array<bool, Dim> periodic{};
    periodic.fill( true );

    const auto shape =
        resolveAdaptiveBlockShape<Dim>( ncells, 3, 3, block_hint );
    auto gmesh = createAdaptiveGlobalMesh( low, high, shape, 3 );
    auto ggrid = createAdaptiveGlobalGrid( MPI_COMM_WORLD, gmesh, periodic );

    REQUIRE( ggrid->numGlobalLeaves() == 16 );
    REQUIRE( ggrid->checkBalanceInvariant() );

    // Refine only the origin block repeatedly up to level 3 with safety_zone=0
    // to force steep jumps that 2:1 balance must cascade cleanly.
    for ( int pass = 0; pass < 3; ++pass )
    {
        std::vector<RefineFlag> local_flags( ggrid->numLocalLeaves(),
                                             RefineFlag::Keep );
        for ( int lid = 0; lid < ggrid->numLocalLeaves(); ++lid )
        {
            const auto& blk = ggrid->localLeaf( lid );
            bool is_origin = true;
            for ( std::size_t d = 0; d < Dim; ++d )
            {
                if ( blk.coord[d] != 0 )
                    is_origin = false;
            }
            if ( is_origin )
                local_flags[lid] = RefineFlag::Refine;
        }
        REQUIRE( ggrid->adapt( local_flags, 0 ) );
        REQUIRE( ggrid->checkBalanceInvariant() );
    }

    const int peak_leaves = ggrid->numGlobalLeaves();
    REQUIRE( peak_leaves > 16 );

    // Verify Morton contiguity of finest origin siblings.
    AdaptiveBlockId<Dim> origin_parent{};
    origin_parent.level = 2;
    const int c0_gid = ggrid->findLeafGid( ggrid->childId( origin_parent, 0 ) );
    REQUIRE( c0_gid >= 0 );
    for ( int c = 0; c < shape.numChildren(); ++c )
    {
        REQUIRE( ggrid->globalLeaf( c0_gid + c ) ==
                 ggrid->childId( origin_parent, c ) );
    }

    // Request Derefine everywhere repeatedly until the tree returns to the
    // 16-block root grid, maintaining 2:1 balance after every coarsening pass.
    for ( int pass = 0; pass < 4; ++pass )
    {
        std::vector<RefineFlag> local_flags( ggrid->numLocalLeaves(),
                                             RefineFlag::Derefine );
        ggrid->adapt( local_flags, 0 );
        REQUIRE( ggrid->checkBalanceInvariant() );
    }
    REQUIRE( ggrid->numGlobalLeaves() == 16 );
}

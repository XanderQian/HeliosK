#include <array>
#include <stdexcept>
#include <utility>
#include <vector>

#include <Cabana_Grid.hpp>
#include <catch2/catch_test_macros.hpp>

#include "math/precision.hpp"
#include "mesh/mesh.hpp"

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

TEST_CASE(
    "Checkpoint leaves retain global ids and rebuild distributed geometry",
    "[amr][octree][restart]" )
{
    using Mesh = heliosk::mesh::Mesh<Scalar, Dim>;
    std::array<Scalar, Dim> low{}, high{};
    high.fill( 1 );
    std::array<int, Dim> cells{}, blocks{};
    cells.fill( 16 );
    blocks.fill( 8 );
    std::array<bool, Dim> periodic{};
    periodic[0] = true;

    // Build each copy on one rank and recover it on the full communicator.
    Mesh source( MPI_COMM_SELF, low, high, cells, periodic, 3, 2, blocks );
    for ( int pass = 0; pass < 2; ++pass )
    {
        std::vector<RefineFlag> flags( source.numLocalBlocks(),
                                       RefineFlag::Keep );
        flags.front() = RefineFlag::Refine;
        REQUIRE( source.adapt( flags, 0 ) );
    }
    std::vector<AdaptiveBlockId<Dim>> leaves;
    for ( int g = 0; g < source.numGlobalBlocks(); ++g )
        leaves.push_back( source.globalGrid()->globalLeaf( g ) );

    Mesh mesh( MPI_COMM_WORLD, low, high, cells, periodic, 3, 2, blocks );
    auto roots = mesh.localGrid();
    mesh.restoreLeaves( leaves );
    const auto grid = mesh.globalGrid();
    REQUIRE( grid->numGlobalLeaves() == source.numGlobalBlocks() );
    REQUIRE( roots->globalGrid().numGlobalLeaves() == ( 1 << Dim ) );
    REQUIRE( grid->checkBalanceInvariant() );
    std::vector<RefineFlag> keep( mesh.numLocalBlocks(), RefineFlag::Keep );
    REQUIRE_FALSE( mesh.adapt( keep, 0 ) );
    const auto levels = mesh.blockLevels<Kokkos::HostSpace>();
    const auto corners = mesh.blockLowCorners<Kokkos::HostSpace>();
    const auto widths = mesh.blockCellSizes<Kokkos::HostSpace>();
    const auto masks = mesh.physicalBoundaryMasks<Kokkos::HostSpace>();
    REQUIRE( levels.extent_int( 0 ) == grid->numLocalLeaves() );
    for ( int b = 0; b < mesh.numLocalBlocks(); ++b )
    {
        const int g = grid->localBeginGid() + b;
        const auto& blk = leaves[g];
        REQUIRE( grid->localLeaf( b ) == blk );
        REQUIRE( grid->findLeafGid( blk ) == g );
        REQUIRE( grid->ownerRank( g ) == grid->commRank() );
        REQUIRE( grid->globalToLocal( g ) == b );
        REQUIRE( levels( b ) == blk.level );
        for ( std::size_t d = 0; d < Dim; ++d )
        {
            REQUIRE( corners( b, d ) ==
                     source.globalGrid()->blockLowCorner( blk )[d] );
            REQUIRE( widths( b, d ) == source.cellSize( blk.level, d ) );
            for ( int s = 0; s < 2; ++s )
                REQUIRE( masks( b, 2 * d + s ) ==
                         source.globalGrid()->isPhysicalBoundary( blk, d, s ) );
        }
    }
}

TEST_CASE(
    "Checkpoint forests must tile the domain and respect periodic balance",
    "[amr][octree][restart]" )
{
    std::array<Scalar, Dim> low{}, high{};
    high.fill( 1 );
    std::array<int, Dim> cells{}, blocks{};
    cells.fill( 1 );
    blocks.fill( 1 );
    cells[0] = 24;
    blocks[0] = 8;
    std::array<bool, Dim> periodic{};
    periodic[0] = true;
    heliosk::mesh::Mesh<Scalar, Dim> mesh( MPI_COMM_WORLD, low, high, cells,
                                           periodic, 3, 2, blocks );
    using Forest = std::vector<AdaptiveBlockId<Dim>>;
    const Forest valid{
        { 1, { 0 } }, { 1, { 1 } }, { 0, { 1 } }, { 0, { 2 } } };
    mesh.restoreLeaves( valid );
    const auto original = mesh.localGrid();
    auto reject = [&]( const Forest& leaves )
    {
        REQUIRE_THROWS_AS( mesh.restoreLeaves( leaves ), std::runtime_error );
        REQUIRE( mesh.localGrid() == original );
    };
    reject( {} );
    reject( { { 0, { 0 } }, { 0, { 1 } } } );
    for ( const auto& bad : Forest{ { -1, { 0 } },
                                    { 3, { 0 } },
                                    { 1, { 6 } },
                                    { 1, { 0, 1 } },
                                    { 1, { 1 } } } )
    {
        auto corrupt = valid;
        corrupt.front() = bad;
        reject( corrupt );
    }
    auto reversed = valid;
    std::swap( reversed[0], reversed[1] );
    reject( reversed );
    // Correct total volume but the first root overlaps its children.
    reject( { { 0, { 0 } }, { 1, { 0 } }, { 1, { 1 } }, { 0, { 2 } } } );
    // Only the periodic join from x = 0 to x = 1 violates 2:1 here.
    reject( { { 2, { 0 } },
              { 2, { 1 } },
              { 1, { 1 } },
              { 0, { 1 } },
              { 0, { 2 } } } );
}

namespace hilbert
{
template <std::size_t D>
void checkForest()
{
    std::array<int, D> cells{}, blocks{};
    std::array<double, D> low{}, high{};
    std::array<bool, D> periodic{};
    high.fill( 1 );
    cells.fill( 32 );
    blocks.fill( 8 );
    auto shape = resolveAdaptiveBlockShape<D>( cells, 4, 2, blocks );
    REQUIRE( shape.order == Cabana::Grid::AdaptiveBlockOrder::Morton );
    shape.order = Cabana::Grid::AdaptiveBlockOrder::Hilbert;
    auto mesh = createAdaptiveGlobalMesh( low, high, shape, 2 );
    auto grid = createAdaptiveGlobalGrid( MPI_COMM_WORLD, mesh, periodic );
    for ( int g = 1; g < grid->numGlobalLeaves(); ++g )
    {
        int distance = 0;
        for ( std::size_t d = 0; d < D; ++d )
            distance += std::abs(
                static_cast<int>( grid->globalLeaf( g - 1 ).coord[d] ) -
                static_cast<int>( grid->globalLeaf( g ).coord[d] ) );
        REQUIRE( distance == 1 );
    }
    std::vector<RefineFlag> flags( grid->numLocalLeaves(), RefineFlag::Keep );
    if ( grid->localBeginGid() == 0 && !flags.empty() )
        flags[0] = RefineFlag::Refine;
    REQUIRE( grid->adapt( flags, 0 ) );
    REQUIRE( grid->checkBalanceInvariant() );
    std::vector<AdaptiveBlockId<D>> leaves;
    for ( int g = 0; g < grid->numGlobalLeaves(); ++g )
    {
        const auto id = grid->globalLeaf( g );
        REQUIRE( grid->findLeafGid( id ) == g );
        leaves.push_back( id );
    }
    using Grid = Cabana::Grid::GlobalGrid<AdaptiveMesh<double, D>>;
    Grid restored( MPI_COMM_WORLD, mesh, periodic, leaves );
    REQUIRE( restored.rankOffsets() == grid->rankOffsets() );
    for ( int g = 0; g < grid->numGlobalLeaves(); ++g )
        REQUIRE( restored.globalLeaf( g ) == grid->globalLeaf( g ) );
    std::swap( leaves.front(), leaves.back() );
    REQUIRE_THROWS_AS( Grid( MPI_COMM_WORLD, mesh, periodic, leaves ),
                       std::runtime_error );
    flags.assign( grid->numLocalLeaves(), RefineFlag::Derefine );
    REQUIRE( grid->adapt( flags, 0 ) );
    REQUIRE( grid->numGlobalLeaves() == ( 1 << ( 2 * D ) ) );
}
} // namespace hilbert

TEST_CASE(
    "Hilbert block order is continuous and survives adaptation and restart",
    "[amr][hilbert]" )
{
    hilbert::checkForest<2>();
    hilbert::checkForest<3>();
}

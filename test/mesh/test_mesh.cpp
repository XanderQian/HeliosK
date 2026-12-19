#include <catch2/catch_test_macros.hpp>

#include "math/precision.hpp"
#include "mesh/mesh.hpp"

using heliosk::Dim;
using heliosk::mesh::Mesh;

TEST_CASE( "Mesh builds multi-block decomposition with correct halo geometry",
           "[mesh]" )
{
    std::array<double, Dim> low{};
    std::array<double, Dim> high;
    high.fill( 1.0 );
    std::array<int, Dim> ncells;
    ncells.fill( 16 );
    std::array<bool, Dim> periodic;
    periodic.fill( true );
    std::array<int, Dim> block_hint;
    block_hint.fill( 8 );

    Mesh<double, Dim> mesh( MPI_COMM_WORLD, low, high, ncells, periodic, 2, 0,
                            block_hint );

    REQUIRE( mesh.haloWidth() == 2 );
    REQUIRE( mesh.localGrid() != nullptr );
    REQUIRE( mesh.numGlobalBlocks() == ( Dim == 3 ? 8 : 4 ) );

    int global_sum_blocks = 0;
    const int local_blocks = mesh.numLocalBlocks();
    MPI_Allreduce( &local_blocks, &global_sum_blocks, 1, MPI_INT, MPI_SUM,
                   MPI_COMM_WORLD );
    REQUIRE( global_sum_blocks == mesh.numGlobalBlocks() );

    // Owned local cell space starts at the halo width on spatial axes 1..Dim.
    auto space = mesh.localGrid()->indexSpace(
        Cabana::Grid::Own(), Cabana::Grid::Cell(), Cabana::Grid::Local() );
    REQUIRE( space.min( 0 ) == 0 );
    REQUIRE( space.max( 0 ) == local_blocks );
    for ( std::size_t d = 1; d <= Dim; ++d )
    {
        REQUIRE( space.min( d ) == 2 );
        REQUIRE( space.extent( d ) == 8 );
    }

    // Ghosted space covers owned plus two layers on each side.
    auto ghosted = mesh.localGrid()->indexSpace(
        Cabana::Grid::Ghost(), Cabana::Grid::Cell(), Cabana::Grid::Local() );
    REQUIRE( ghosted.min( 0 ) == 0 );
    REQUIRE( ghosted.max( 0 ) == local_blocks );
    for ( std::size_t d = 1; d <= Dim; ++d )
    {
        REQUIRE( ghosted.min( d ) == 0 );
        REQUIRE( ghosted.extent( d ) == space.extent( d ) + 4 );
    }
}

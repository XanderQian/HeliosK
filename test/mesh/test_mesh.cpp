#include <catch2/catch_test_macros.hpp>

#include "mesh/mesh.hpp"

using heliosk::mesh::Mesh;

TEST_CASE( "Mesh builds decomposition with correct halo geometry", "[mesh]" )
{
    std::array<double, 3> low = { 0.0, 0.0, 0.0 };
    std::array<double, 3> high = { 1.0, 1.0, 1.0 };
    std::array<int, 3> ncells = { 8, 8, 8 };
    std::array<bool, 3> periodic = { true, true, true };

    Mesh<double, 3> mesh( MPI_COMM_WORLD, low, high, ncells, periodic, 2 );

    REQUIRE( mesh.haloWidth() == 2 );
    REQUIRE( mesh.localGrid() != nullptr );

    // Owned local cell space starts at the halo width in each direction.
    auto space = mesh.localGrid()->indexSpace(
        Cabana::Grid::Own(), Cabana::Grid::Cell(), Cabana::Grid::Local() );
    for ( std::size_t d = 0; d < 3; ++d )
    {
        REQUIRE( space.min( d ) == 2 );
        REQUIRE( space.extent( d ) > 0 );
    }

    // Ghosted space covers owned plus two layers on each side.
    auto ghosted = mesh.localGrid()->indexSpace(
        Cabana::Grid::Ghost(), Cabana::Grid::Cell(), Cabana::Grid::Local() );
    for ( std::size_t d = 0; d < 3; ++d )
    {
        REQUIRE( ghosted.min( d ) == 0 );
        REQUIRE( ghosted.extent( d ) == space.extent( d ) + 4 );
    }
}

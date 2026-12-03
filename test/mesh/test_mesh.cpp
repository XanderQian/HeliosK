#include <catch2/catch_test_macros.hpp>

#include "mesh/mesh.hpp"
#include "types.hpp"

using heliosk::Dim;
using heliosk::mesh::Mesh;

TEST_CASE( "Mesh builds decomposition with correct halo geometry", "[mesh]" )
{
    std::array<double, Dim> low{};
    std::array<double, Dim> high;
    high.fill( 1.0 );
    std::array<int, Dim> ncells;
    ncells.fill( 8 );
    std::array<bool, Dim> periodic;
    periodic.fill( true );

    Mesh<double, Dim> mesh( MPI_COMM_WORLD, low, high, ncells, periodic, 2 );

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

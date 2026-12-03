#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "../test_index.hpp"
#include "field/field.hpp"
#include "mesh/mesh.hpp"
using heliosk::Dim;
using heliosk::test::at3;
using heliosk::test::kmax3;
using heliosk::test::kmin3;

using heliosk::field::Field;
using heliosk::mesh::Mesh;

TEST_CASE( "Field storage and constant-field halo exchange", "[field]" )
{
    std::array<double, Dim> low{};
    std::array<double, Dim> high;
    high.fill( 1.0 );
    std::array<int, Dim> ncells;
    ncells.fill( 8 );
    std::array<bool, Dim> periodic;
    periodic.fill( true );

    Mesh<double, Dim> mesh( MPI_COMM_WORLD, low, high, ncells, periodic, 2 );
    Field<double, Dim, 5> U( "conserved", mesh.localGrid() );

    auto layout = U.layout();
    REQUIRE( layout->dofsPerEntity() == 5 );

    auto space = U.indexSpace( Cabana::Grid::Own(), Cabana::Grid::Local() );
    REQUIRE( space.extent( Dim ) == 5 );

    // Fill owned data with a constant through a host mirror kernel.
    auto view = U.view();
    auto own = layout->indexSpace( Cabana::Grid::Own(), Cabana::Grid::Local() );
    {
        auto host = Kokkos::create_mirror_view( view );
        for ( long i = own.min( 0 ); i < own.max( 0 ); ++i )
            for ( long j = own.min( 1 ); j < own.max( 1 ); ++j )
                for ( long k = kmin3( own ); k < kmax3( own ); ++k )
                    for ( int c = 0; c < 5; ++c )
                        at3( host, i, j, k, c ) = 3.25;
        Kokkos::deep_copy( view, host );
    }
    Kokkos::fence();

    // Constant field: after exchange every ghost must carry the same value,
    // on any rank count, without knowing neighbor details.
    U.fillGhosts();
    Kokkos::fence();

    auto ghosted =
        layout->indexSpace( Cabana::Grid::Ghost(), Cabana::Grid::Local() );
    auto host =
        Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(), view );
    int bad = 0;
    for ( long i = ghosted.min( 0 ); i < ghosted.max( 0 ); ++i )
        for ( long j = ghosted.min( 1 ); j < ghosted.max( 1 ); ++j )
            for ( long k = kmin3( ghosted ); k < kmax3( ghosted ); ++k )
                for ( long c = 0; c < 5; ++c )
                    if ( at3( host, i, j, k, c ) != Catch::Approx( 3.25 ) )
                        ++bad;
    REQUIRE( bad == 0 );
}

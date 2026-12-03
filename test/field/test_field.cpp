#include <catch2/catch_test_macros.hpp>
#include <catch2/catch_approx.hpp>

#include "field/field.hpp"
#include "mesh/mesh.hpp"

using heliosk::field::Field;
using heliosk::mesh::Mesh;

TEST_CASE( "Field storage and constant-field halo exchange", "[field]" )
{
    std::array<double, 3> low = { 0.0, 0.0, 0.0 };
    std::array<double, 3> high = { 1.0, 1.0, 1.0 };
    std::array<int, 3> ncells = { 8, 8, 8 };
    std::array<bool, 3> periodic = { true, true, true };

    Mesh<double, 3> mesh( MPI_COMM_WORLD, low, high, ncells, periodic, 2 );
    Field<double, 3, 5> U( "conserved", mesh.localGrid() );

    auto layout = U.layout();
    REQUIRE( layout->dofsPerEntity() == 5 );

    auto space = U.indexSpace( Cabana::Grid::Own(), Cabana::Grid::Local() );
    REQUIRE( space.extent( 3 ) == 5 );

    // Fill owned data with a constant through a host mirror kernel.
    auto view = U.view();
    auto own = layout->indexSpace( Cabana::Grid::Own(), Cabana::Grid::Local() );
    Kokkos::parallel_for(
        "fill", Cabana::Grid::createExecutionPolicy(
                    own, Kokkos::DefaultExecutionSpace() ),
        KOKKOS_LAMBDA( const int i, const int j, const int k, const int c ) {
            view( i, j, k, c ) = 3.25;
        } );
    Kokkos::fence();

    // Constant field: after exchange every ghost must carry the same value,
    // on any rank count, without knowing neighbor details.
    U.fillGhosts();
    Kokkos::fence();

    auto ghosted =
        layout->indexSpace( Cabana::Grid::Ghost(), Cabana::Grid::Local() );
    auto host = Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(), view );
    int bad = 0;
    for ( long i = ghosted.min( 0 ); i < ghosted.max( 0 ); ++i )
        for ( long j = ghosted.min( 1 ); j < ghosted.max( 1 ); ++j )
            for ( long k = ghosted.min( 2 ); k < ghosted.max( 2 ); ++k )
                for ( long c = 0; c < 5; ++c )
                    if ( host( i, j, k, c ) != Catch::Approx( 3.25 ) )
                        ++bad;
    REQUIRE( bad == 0 );
}

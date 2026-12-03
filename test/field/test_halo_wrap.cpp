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

namespace
{

// Positive modulo: wrap the global cell index g into [0, n).
long wrapGlobal( const long g, const long n )
{
    long r = g % n;
    if ( r < 0 )
        r += n;
    return r;
}

} // end anonymous namespace

// Degenerate periodic directions (fewer global cells than the halo width)
// living on a single rank must be filled exactly: every ghost layer is the
// periodic image of an owned cell. The exchanged indices wrap modulo the
// owned extent, so the correct value at any local index is a pure function
// of the global cell coordinates, independent of the MPI rank count.
TEST_CASE( "Halo fills degenerate periodic dimensions exactly",
           "[field][halo_wrap]" )
{
    constexpr int hw = 3;
    std::array<double, Dim> low{};
    std::array<double, Dim> high;
    high.fill( 1.0 );
    std::array<int, Dim> ncells;
    ncells.fill( 8 );
    std::array<bool, Dim> periodic;
    periodic.fill( true );

    Mesh<double, Dim> mesh( MPI_COMM_WORLD, low, high, ncells, periodic, hw );
    Field<double, Dim, 1> f( "u", mesh.localGrid() );

    auto global_grid = mesh.globalGrid();
    std::array<long, 3> n = { ncells[0], ncells[1], ncells[2] };
    std::array<long, 3> offset = { global_grid->globalOffset( 0 ),
                                   global_grid->globalOffset( 1 ),
                                   global_grid->globalOffset( 2 ) };

    // Encode the global cell coordinates of each owned cell:
    // value = 1 + gi + 10*gj + 100*gk, unique per global cell.
    auto view = f.view();
    auto own =
        f.layout()->indexSpace( Cabana::Grid::Own(), Cabana::Grid::Local() );
    Kokkos::parallel_for(
        "fill",
        Cabana::Grid::createExecutionPolicy( own,
                                             Kokkos::DefaultExecutionSpace() ),
        KOKKOS_LAMBDA( const int i, const int j, const int k, const int c ) {
            (void)c;
            long g0 = i - hw + offset[0];
            long g1 = j - hw + offset[1];
            long g2 = k - hw + offset[2];
            view( i, j, k, 0 ) = 1.0 + g0 + 10.0 * g1 + 100.0 * g2;
        } );
    Kokkos::fence();

    f.fillGhosts();
    Kokkos::fence();

    // Every cell of the ghosted box, owned or ghost, must hold the value of
    // its global periodic image.
    auto ghosted =
        f.layout()->indexSpace( Cabana::Grid::Ghost(), Cabana::Grid::Local() );
    auto host =
        Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(), view );
    int bad = 0;
    for ( long i = ghosted.min( 0 ); i < ghosted.max( 0 ); ++i )
        for ( long j = ghosted.min( 1 ); j < ghosted.max( 1 ); ++j )
            for ( long k = kmin3( ghosted ); k < kmax3( ghosted ); ++k )
            {
                long g0 =
                    wrapGlobal( i - hw + global_grid->globalOffset( 0 ), n[0] );
                long g1 =
                    wrapGlobal( j - hw + global_grid->globalOffset( 1 ), n[1] );
                long g2 =
                    wrapGlobal( k - hw + global_grid->globalOffset( 2 ), n[2] );
                double expect = 1.0 + g0 + 10.0 * g1 + 100.0 * g2;
                if ( host( i, j, k, 0 ) != Catch::Approx( expect ) )
                    ++bad;
            }
    REQUIRE( bad == 0 );
}

// A dimension decomposed over multiple ranks cannot source ghost data
// deeper than the neighbor block is wide. Constructing a halo whose width
// exceeds the narrowest per-rank block must fail loudly instead of
// silently exchanging stale memory.
TEST_CASE( "Halo construction rejects decomposed dimensions narrower than "
           "the halo width",
           "[field][halo_wrap]" )
{
    constexpr int hw = 3;
    std::array<double, Dim> low{};
    std::array<double, Dim> high;
    high.fill( 1.0 );
    std::array<int, Dim> ncells;
    ncells.fill( 8 );
    std::array<bool, Dim> periodic;
    periodic.fill( true );

    // Pin x and z so every rank lands in the y direction: with two or more
    // ranks each block is a single cell wide in y, narrower than hw = 3.
    Cabana::Grid::DimBlockPartitioner<3> partitioner( 0, 2 );
    Mesh<double, Dim> mesh( MPI_COMM_WORLD, low, high, ncells, periodic, hw,
                          partitioner );
    Field<double, Dim, 1> f( "u", mesh.localGrid() );

    int size = 1;
    MPI_Comm_size( MPI_COMM_WORLD, &size );
    if ( size > 1 )
    {
        REQUIRE_THROWS_AS( f.fillGhosts(), std::runtime_error );
    }
    else
    {
        // A single rank owns the whole periodic direction: the modulo wrap
        // makes any width exact, so construction must succeed.
        REQUIRE_NOTHROW( f.fillGhosts() );
    }
}

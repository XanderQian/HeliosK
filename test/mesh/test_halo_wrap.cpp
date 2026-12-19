#include <stdexcept>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "../mesh/conserved_integral.hpp"
#include "mesh/field.hpp"
#include "mesh/mesh.hpp"
using heliosk::Dim;
using heliosk::mesh::component;
using heliosk::test::firstK;
using heliosk::test::pastLastK;

using heliosk::mesh::Field;
using heliosk::mesh::Mesh;

namespace periodic_halo
{

// Positive modulo: wrap the global cell index g into [0, n).
long wrapGlobal( const long g, const long n )
{
    long r = g % n;
    if ( r < 0 )
        r += n;
    return r;
}

} // namespace periodic_halo

using namespace periodic_halo;

// Degenerate periodic directions (fewer global cells than the halo width)
// living on a single block along that axis must be filled exactly: every ghost
// layer is the periodic image of an owned cell via modulo index wrapping.
TEST_CASE( "Halo fills degenerate periodic dimensions exactly",
           "[field][halo_wrap]" )
{
    constexpr int hw = 3;
    std::array<double, Dim> low{};
    std::array<double, Dim> high;
    high.fill( 1.0 );
    std::array<int, Dim> ncells;
    ncells.fill( 1 );
    ncells[0] = 8;
    ncells[1] = 2;
    std::array<bool, Dim> periodic;
    periodic.fill( true );
    std::array<int, Dim> block_hint;
    block_hint.fill( 1 );
    block_hint[0] = 4;
    block_hint[1] = 2;

    Mesh<double, Dim> mesh( MPI_COMM_WORLD, low, high, ncells, periodic, hw, 0,
                            block_hint );
    Field<double, Dim, 1> f( "u", mesh.localGrid() );

    const auto& ggrid = *mesh.globalGrid();
    const auto& bc = mesh.blockCells();
    std::array<long, 3> n = { ncells[0], ncells[1],
                              ( Dim == 3 ) ? ncells[2] : 1L };

    // Encode the global cell coordinates of each owned cell:
    // value = 1 + gi + 10*gj + 100*gk, unique per global cell.
    auto view = f.view();
    auto own =
        f.layout()->indexSpace( Cabana::Grid::Own(), Cabana::Grid::Local() );
    {
        auto h_init = Kokkos::create_mirror_view( view );
        for ( long b = own.min( 0 ); b < own.max( 0 ); ++b )
        {
            const auto& blk = ggrid.localLeaf( static_cast<int>( b ) );
            const long ox = static_cast<long>( blk.coord[0] ) * bc[0];
            const long oy = static_cast<long>( blk.coord[1] ) * bc[1];
            const long oz =
                ( Dim == 3 ) ? static_cast<long>( blk.coord[2] ) * bc[2] : 0L;
            for ( long i = own.min( 1 ); i < own.max( 1 ); ++i )
                for ( long j = own.min( 2 ); j < own.max( 2 ); ++j )
                    for ( long k = firstK( own ); k < pastLastK( own ); ++k )
                    {
                        const long g0 = ( i - hw ) + ox;
                        const long g1 = ( j - hw ) + oy;
                        const long g2 = ( Dim == 3 ) ? ( ( k - hw ) + oz ) : 0L;
                        component( h_init, b, i, j, k, 0 ) =
                            1.0 + g0 + 10.0 * g1 + 100.0 * g2;
                    }
        }
        Kokkos::deep_copy( view, h_init );
    }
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
    for ( long b = ghosted.min( 0 ); b < ghosted.max( 0 ); ++b )
    {
        const auto& blk = ggrid.localLeaf( static_cast<int>( b ) );
        const long ox = static_cast<long>( blk.coord[0] ) * bc[0];
        const long oy = static_cast<long>( blk.coord[1] ) * bc[1];
        const long oz =
            ( Dim == 3 ) ? static_cast<long>( blk.coord[2] ) * bc[2] : 0L;
        for ( long i = ghosted.min( 1 ); i < ghosted.max( 1 ); ++i )
            for ( long j = ghosted.min( 2 ); j < ghosted.max( 2 ); ++j )
                for ( long k = firstK( ghosted ); k < pastLastK( ghosted );
                      ++k )
                {
                    const long g0 = wrapGlobal( ( i - hw ) + ox, n[0] );
                    const long g1 = wrapGlobal( ( j - hw ) + oy, n[1] );
                    const long g2 =
                        ( Dim == 3 ) ? wrapGlobal( ( k - hw ) + oz, n[2] ) : 0L;
                    const double expect = 1.0 + g0 + 10.0 * g1 + 100.0 * g2;
                    if ( component( host, b, i, j, k, 0 ) !=
                         Catch::Approx( expect ) )
                    {
                        ++bad;
                    }
                }
    }
    REQUIRE( bad == 0 );
}

// Splitting an axis into multiple blocks whose width is smaller than halo_width
// must fail loudly rather than silently corrupting neighbor stencils.
TEST_CASE( "Mesh rejects multi-block split on axis narrower than halo width",
           "[field][halo_wrap]" )
{
    constexpr int hw = 3;
    std::array<double, Dim> low{};
    std::array<double, Dim> high;
    high.fill( 1.0 );
    std::array<int, Dim> ncells;
    ncells.fill( 1 );
    ncells[0] = 8;
    ncells[1] = 2;
    std::array<bool, Dim> periodic;
    periodic.fill( true );
    std::array<int, Dim> block_hint;
    block_hint.fill( 1 );
    block_hint[0] = 8;

    REQUIRE_THROWS_AS( ( Mesh<double, Dim>( MPI_COMM_WORLD, low, high, ncells,
                                            periodic, hw, 0, block_hint ) ),
                       std::runtime_error );
}

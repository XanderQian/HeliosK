//---------------------------------------------------------------------------//
/*!
  \file test_refinement.cpp
  \brief Regrid across ranks and recover exact PLIC subcell volumes.
*/
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "vof/refinement.hpp"

namespace heliosk
{
namespace vof
{
namespace refinement_test
{
//---------------------------------------------------------------------------//
template <class F>
void cells( const Mesh& mesh, F fn )
{
    const auto low = mesh.blockLowCorners<Kokkos::HostSpace>();
    const auto h = mesh.blockCellSizes<Kokkos::HostSpace>();
    const auto n = mesh.blockCells();
    const int g = mesh.haloWidth();
    for ( int b = 0; b < mesh.numLocalBlocks(); ++b )
        for ( int i = g; i < g + n[0]; ++i )
            for ( int j = g; j < g + n[1]; ++j )
                for ( int k = g; k < g + n[2]; ++k )
                    fn( b, i, j, k, low( b, 0 ) + ( i - g ) * h( b, 0 ),
                        h( b, 0 ) );
}
} // namespace refinement_test

//---------------------------------------------------------------------------//
TEST_CASE( "Narrow VOF halos match the four-layer stencil at walls, "
           "periodic corners and coarse-fine interfaces",
           "[vof][amr][halo][mpi]" )
{
    using Flag = Cabana::Grid::RefineFlag;
    Mesh mesh( MPI_COMM_WORLD, { 0, 0, 0 }, { 1, 1, 1 }, { 16, 16, 16 },
               { true, false, false }, 4, 1, { 8, 8, 8 } );
    std::vector<Flag> flags( mesh.numLocalBlocks(), Flag::Keep );
    if ( !flags.empty() && mesh.globalGrid()->localBeginGid() == 0 )
        flags.front() = Flag::Refine;
    REQUIRE( mesh.adapt( flags, 0 ) );

    MixtureState full( "full", mesh.localGrid() );
    MixtureState narrow( "narrow", mesh.localGrid() );
    const auto initial = Kokkos::create_mirror( full.view() );
    constexpr Scalar untouched = -1.e10;
    Kokkos::deep_copy( initial, untouched );
    refinement_test::cells(
        mesh,
        [&]( int b, int i, int j, int k, Scalar x, Scalar dx )
        {
            initial( b, i, j, k, 0 ) = 0.2 + 0.4 * x + ( j + k ) * dx / 10;
            for ( int m = 1; m < 4; ++m )
                initial( b, i, j, k, m ) = m * ( i + 2 * j - 3 * k + x );
        } );
    const int g = mesh.haloWidth();
    for ( int width : { 1, 2 } )
    {
        Kokkos::deep_copy( full.view(), initial );
        Kokkos::deep_copy( narrow.view(), initial );
        if ( width == 1 )
        {
            fillBoundary( full, mesh, true );
            fillBoundary<1>( narrow, mesh, true );
        }
        else
        {
            const PhaseTransfer plic{ { 7000, 0.7, 0, 0, 0 } };
            fillBoundary( full, mesh, true, plic );
            fillBoundary<2>( narrow, mesh, true, plic );
        }
        const auto wide = Kokkos::create_mirror_view_and_copy(
            Kokkos::HostSpace(), full.view() );
        const auto thin = Kokkos::create_mirror_view_and_copy(
            Kokkos::HostSpace(), narrow.view() );
        const int size = mesh.blockCells()[0] + 2 * g;
        const int lo = g - width, hi = size - lo;
        int errors = 0;
        for ( int b = 0; b < mesh.numLocalBlocks(); ++b )
            for ( int i = 0; i < size; ++i )
                for ( int j = 0; j < size; ++j )
                    for ( int k = 0; k < size; ++k )
                    {
                        const bool active = i >= lo && i < hi && j >= lo &&
                                            j < hi && k >= lo && k < hi;
                        for ( int m = 0; m < 4; ++m )
                            errors +=
                                thin( b, i, j, k, m ) !=
                                ( active ? wide( b, i, j, k, m ) : untouched );
                    }
        MPI_Allreduce( MPI_IN_PLACE, &errors, 1, MPI_INT, MPI_SUM,
                       MPI_COMM_WORLD );
        CAPTURE( width );
        REQUIRE( errors == 0 );
    }
}

//---------------------------------------------------------------------------//
TEST_CASE( "Distributed target levels match direct closed-box tests on a "
           "periodic octree",
           "[vof][amr][mpi]" )
{
    using Flag = Cabana::Grid::RefineFlag;
    using Point = std::array<Scalar, 3>;
    Mesh mesh( MPI_COMM_WORLD, { -1, 0, 1 }, { 1, 2, 3 }, { 32, 32, 32 },
               { true, false, true }, 4, 2, { 8, 8, 8 } );

    // Nest the finest blocks at the intersection of two periodic seams.
    for ( int level = 0; level < 2; ++level )
    {
        std::vector<Flag> refine( mesh.numLocalBlocks(), Flag::Keep );
        for ( int b = 0; b < mesh.numLocalBlocks(); ++b )
        {
            const auto& block = mesh.globalGrid()->localLeaf( b );
            if ( !block.coord[0] && !block.coord[1] && !block.coord[2] )
                refine[b] = Flag::Refine;
        }
        REQUIRE( mesh.adapt( refine, 0 ) );
    }
    const auto grid = mesh.globalGrid();
    REQUIRE( grid->checkBalanceInvariant() );
    int levels = 0;
    for ( int gid = 0; gid < grid->numGlobalLeaves(); ++gid )
        levels |= 1 << grid->globalLeaf( gid ).level;
    REQUIRE( levels == 7 );

    struct Request
    {
        Point low, high;
        int level;
    };
    const std::vector<Request> boxes{
        { { -1.0625, 0., 0.9375 }, { -0.9375, 0.0625, 1.0625 }, 2 },
        { { 0.875, 0., 2.875 }, { 1.125, 0.125, 3.125 }, 1 },
        { { -0.875, 0.125, 1.125 }, { -0.875, 0.125, 1.125 }, 2 },
        { { 1., 2., 3. }, { 1., 2., 3. }, 1 },
        { { -0.5, 1., 1.5 }, { 0., 1., 2. }, 0 },
        { { -3.5, 0.5, 5.75 }, { 0.5, 0.75, 6.25 }, 1 },
        { { 3., -0.5, -1. }, { 3., 0., -1. }, 2 },
        { { -1., 2.125, 1. }, { 1., 3., 3. }, 2 } };

    // Compare each request separately, no requests, and all requests
    // together. Only one rank originates a particular physical box.
    auto compare = [&]( int first, int last )
    {
        RefinementTargets targets( mesh );
        for ( int m = first; m < last; ++m )
            if ( grid->commRank() == m % grid->commSize() )
                targets.mark( boxes[m].low, boxes[m].high, boxes[m].level );
        const auto flags = targets.flags();
        int errors = 0;
        for ( int b = 0; b < grid->numLocalLeaves(); ++b )
        {
            const auto& block = grid->localLeaf( b );
            const auto low = grid->blockLowCorner( block );
            int desired = -1;
            for ( int m = first; m < last; ++m )
            {
                bool hit = true;
                for ( int d = 0; d < 3; ++d )
                {
                    const Scalar half = 0.5 * mesh.blockCells()[d] *
                                        grid->cellSize( block.level, d );
                    const Scalar a = boxes[m].low[d], z = boxes[m].high[d];
                    Scalar delta = low[d] + half - 0.5 * ( a + z );
                    if ( grid->isPeriodic( d ) )
                        delta = std::remainder(
                            delta, grid->globalMesh().extent( d ) );
                    hit = hit && std::abs( delta ) <= half + 0.5 * ( z - a );
                }
                if ( hit )
                    desired = std::max( desired, boxes[m].level );
            }
            const auto expected = desired > block.level    ? Flag::Refine
                                  : desired == block.level ? Flag::Keep
                                                           : Flag::Derefine;
            errors += flags[b] != expected;
        }
        MPI_Allreduce( MPI_IN_PLACE, &errors, 1, MPI_INT, MPI_SUM,
                       grid->comm() );
        CAPTURE( first, last );
        REQUIRE( errors == 0 );
    };
    compare( 0, 0 );
    const int count = static_cast<int>( boxes.size() );
    for ( int m = 0; m < count; ++m )
        compare( m, m + 1 );
    compare( 0, count );
}

//---------------------------------------------------------------------------//
TEST_CASE(
    "Mixed parent is cut geometrically and averaged back under repartition",
    "[vof][amr][mpi]" )
{
    Mesh mesh( MPI_COMM_WORLD, { 0, 0, 0 }, { 1, 1, 1 }, { 16, 16, 16 },
               { false, false, false }, 4, 1, { 8, 8, 8 } );
    const PhaseProperties properties{ 7000, 0.7, 0, 0, 0 };
    MixtureState state( "planar", mesh.localGrid() );
    auto q = Kokkos::create_mirror_view( state.view() );
    auto exact = []( Scalar x, Scalar dx )
    { return std::clamp( ( 3.25 / 16 - x ) / dx, 0., 1. ); };
    refinement_test::cells(
        mesh,
        [&]( int b, int i, int j, int k, Scalar x, Scalar h )
        {
            const Scalar c = exact( x, h );
            q( b, i, j, k, 0 ) = c;
            for ( int m = 1; m < 4; ++m )
                q( b, i, j, k, m ) = properties.density( c ) * m;
        } );
    Kokkos::deep_copy( state.view(), q );
    using Flag = Cabana::Grid::RefineFlag;
    for ( int pass = 0; pass < 2; ++pass )
    {
        const auto grid = mesh.localGrid();
        fillBoundary( state, mesh, true );
        std::vector<Flag> flags( mesh.numLocalBlocks(),
                                 pass ? Flag::Derefine : Flag::Keep );
        if ( !pass && !flags.empty() &&
             mesh.globalGrid()->localBeginGid() == 0 )
            flags.front() = Flag::Refine;
        REQUIRE( mesh.adapt( flags, 0 ) );
        REQUIRE( mesh.numGlobalBlocks() == ( pass ? 8 : 15 ) );
        MixtureState next( "remapped", mesh.localGrid() );
        Cabana::Grid::transferAdaptiveArrayOnRegrid(
            *grid, state.array(), *mesh.localGrid(), next.array(),
            PhaseTransfer{ properties } );
        state = std::move( next );
        q = Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(),
                                                 state.view() );
        Scalar error = 0;
        refinement_test::cells(
            mesh,
            [&]( int b, int i, int j, int k, Scalar x, Scalar h )
            {
                const Scalar c = exact( x, h );
                error = std::max( error, std::abs( q( b, i, j, k, 0 ) - c ) );
                for ( int m = 1; m < 4; ++m )
                    error =
                        std::max( error, std::abs( q( b, i, j, k, m ) /
                                                       properties.density( c ) -
                                                   m ) );
            } );
        MPI_Allreduce( MPI_IN_PLACE, &error, 1, MPI_DOUBLE, MPI_MAX,
                       MPI_COMM_WORLD );
        REQUIRE( error < 1.e-12 );
    }
}

//---------------------------------------------------------------------------//
TEST_CASE( "Dynamic AMR protects the interface across a periodic seam",
           "[vof][amr][mpi]" )
{
    Mesh mesh( MPI_COMM_WORLD, { 0, 0, 0 }, { 1, 1, 1 }, { 32, 32, 32 },
               { true, false, false }, 4, 1, { 8, 8, 8 } );
    const PhaseProperties properties{ 7000, 0.7, 0, 0, 0 };
    InitialCondition drop;
    drop.radius = 0.065;
    drop.center = { 0.08, 0.5, 0.5 };
    drop.velocity = { 1, 0, 0 };
    MixtureState state( "sphere", mesh.localGrid() );
    initialize( state, mesh, properties, drop );
    REQUIRE( regrid( mesh, state, properties, 6 ) );
    REQUIRE( mesh.numGlobalBlocks() > 64 );
    REQUIRE( mesh.numGlobalBlocks() < 512 );
    const auto q = Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(),
                                                        state.view() );
    const auto level = mesh.blockLevels<Kokkos::HostSpace>();
    Scalar check[4] = {};
    refinement_test::cells(
        mesh,
        [&]( int b, int i, int j, int k, Scalar x, Scalar h )
        {
            const Scalar c = q( b, i, j, k, 0 );
            check[0] += c * h * h * h;
            check[1] +=
                std::abs( q( b, i, j, k, 1 ) / properties.density( c ) - 1 );
            check[2] += c > 0 && level( b ) == 0;
            check[3] += x > 0.95 && level( b ) == 1;
        } );
    MPI_Allreduce( MPI_IN_PLACE, check, 4, MPI_DOUBLE, MPI_SUM,
                   MPI_COMM_WORLD );
    REQUIRE( check[0] ==
             Catch::Approx( 4 * physics::pi * std::pow( drop.radius, 3 ) / 3 )
                 .epsilon( 1.e-10 ) );
    REQUIRE( check[1] < 1.e-10 );
    REQUIRE( check[2] == 0 );
    REQUIRE( check[3] > 0 );
}

} // namespace vof
} // namespace heliosk

//---------------------------------------------------------------------------//
/*!
  \file test_plot_frame.cpp
  \brief Check the geometry and ordering of merged AMR plot patches.
*/
#include "io/plot_frame.hpp"

#include <set>

#include <catch2/catch_test_macros.hpp>

namespace heliosk
{
namespace io
{
//---------------------------------------------------------------------------//
TEST_CASE( "Merged plot patches preserve x-fastest cell and IBM fields",
           "[io]" )
{
    PlotFrame frame;
    frame.names = { "rho", "volume_fraction" };
    frame.values.resize( 2 );
    PlotPatch block{};
    block.level = 2;
    block.cells.fill( 4 );
    block.cells[0] = 3;
    block.cells[1] = 2;
    block.spacing.fill( 0.125 );
    block.spacing[1] = 0.25;
    std::size_t count = 1;
    for ( int n : block.cells )
        count *= n;

    // Fill a 2 x 2 (x 2) box in reverse block order. The expected value
    // is the linear cell index in the full box, including all z planes.
    for ( int b = ( 1 << Dim ) - 1; b >= 0; --b )
    {
        block.offset = frame.cell_types.size();
        for ( std::size_t d = 0; d < Dim; ++d )
        {
            block.index[d] = 3 + ( ( b >> d ) & 1 );
            block.low[d] = -1.0 + ( block.index[d] - 3 ) * block.cells[d] *
                                      block.spacing[d];
        }
        frame.patches.push_back( block );
        for ( std::size_t n = 0; n < count; ++n )
        {
            int index = 0;
            int stride = 1;
            auto local = n;
            for ( std::size_t d = 0; d < Dim; ++d )
            {
                const int width = block.cells[d];
                const int i = static_cast<int>( local % width );
                index += stride * ( ( block.index[d] - 3 ) * width + i );
                stride *= 2 * width;
                local /= width;
            }
            frame.values[0].push_back( 1.0 + index );
            frame.values[1].push_back( ( index % 5 ) * 0.25 );
            frame.cell_types.push_back( index % 3 );
        }
    }

    frame.mergeBlocks();
    REQUIRE( frame.patches.size() == 1 );
    const auto& patch = frame.patches.front();
    CHECK( patch.offset == 0 );
    CHECK( patch.level == 2 );
    CHECK( patch.spacing == block.spacing );
    for ( std::size_t d = 0; d < Dim; ++d )
    {
        CHECK( patch.index[d] == 3 );
        CHECK( patch.low[d] == -1.0 );
        CHECK( patch.cells[d] == 2 * block.cells[d] );
    }
    const auto total = count * ( 1 << Dim );
    REQUIRE( frame.cell_types.size() == total );
    REQUIRE( frame.values[0].size() == total );
    REQUIRE( frame.values[1].size() == total );
    for ( std::size_t n = 0; n < total; ++n )
    {
        CHECK( frame.values[0][n] == 1.0 + n );
        CHECK( frame.values[1][n] == ( n % 5 ) * 0.25 );
        CHECK( frame.cell_types[n] == static_cast<int>( n % 3 ) );
    }
}

//---------------------------------------------------------------------------//
TEST_CASE( "Plot patches preserve gaps, partial faces and AMR levels", "[io]" )
{
    PlotFrame frame;
    frame.names = { "rho" };
    frame.values.resize( 1 );
    auto add = [&]( int x, int y, int level )
    {
        PlotPatch block{};
        block.index[0] = x;
        block.index[1] = y;
        block.cells.fill( 1 );
        block.level = level;
        block.spacing.fill( level ? 0.5 : 1.0 );
        for ( std::size_t d = 0; d < Dim; ++d )
            block.low[d] = block.index[d] * block.spacing[d];
        block.offset = frame.values[0].size();
        frame.patches.push_back( block );
        frame.values[0].push_back( 100 * level + 10 * y + x );
    };
    add( 3, 1, 0 );
    add( 0, 0, 0 );
    add( 5, 0, 1 );
    add( 1, 0, 0 );
    add( 3, 0, 0 );
    add( 0, 1, 0 );
    add( 6, 0, 0 );
    frame.mergeBlocks();

    REQUIRE( frame.patches.size() == 5 );
    REQUIRE( frame.values[0].size() == 7 );
    CHECK( frame.cell_types.empty() );
    std::set<int> remaining = { 0, 1, 3, 6, 10, 13, 105 };
    std::size_t offset = 0;
    for ( const auto& p : frame.patches )
    {
        CHECK( p.offset == offset );
        for ( int j = 0; j < p.cells[1]; ++j )
            for ( int i = 0; i < p.cells[0]; ++i )
            {
                const int id =
                    100 * p.level + 10 * ( p.index[1] + j ) + p.index[0] + i;
                REQUIRE( remaining.erase( id ) == 1 );
                CHECK( frame.values[0][offset++] == id );
            }
    }
    CHECK( remaining.empty() );
}

} // namespace io
} // namespace heliosk

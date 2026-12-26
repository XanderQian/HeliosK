//---------------------------------------------------------------------------//
/*!
  \file test_fragments.cpp
  \brief Face-connected liquid components across levels and ranks.
*/
#include <algorithm>
#include <array>
#include <cmath>
#include <sstream>
#include <string>
#include <vector>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "vof/fragments.hpp"

namespace fragment_test
{
using heliosk::Scalar;
using heliosk::vof::Mesh;
using heliosk::vof::MixtureState;
using heliosk::vof::PhaseProperties;

constexpr PhaseProperties properties{ 7000, 0.1, 0.002, 0.00001, 0.54 };

//! Read the twelve numeric columns of each fragment record.
inline std::vector<std::vector<Scalar>> rows( const std::string& csv )
{
    std::vector<std::vector<Scalar>> result;
    std::istringstream file( csv );
    std::string line;
    while ( std::getline( file, line ) )
    {
        if ( line.starts_with( "step," ) )
            continue;
        std::replace( line.begin(), line.end(), ',', ' ' );
        std::istringstream writeFlowDiagnostics( line );
        auto& row = result.emplace_back();
        Scalar value;
        while ( writeFlowDiagnostics >> value )
            row.push_back( value );
        REQUIRE( row.size() == 12 );
    }
    return result;
}

} // namespace fragment_test

//---------------------------------------------------------------------------//
TEST_CASE( "Liquid fragments join fine subfaces without diagonal connections",
           "[vof][fragments]" )
{
    using namespace fragment_test;
    Mesh mesh( MPI_COMM_WORLD, { 0, 0, 0 }, { 16, 16, 16 }, { 16, 16, 16 },
               { false, false, false }, 4, 1, { 8, 8, 8 } );
    using Flag = Cabana::Grid::RefineFlag;
    std::vector<Flag> flags( mesh.numLocalBlocks(), Flag::Keep );
    if ( mesh.globalGrid()->localBeginGid() == 0 && !flags.empty() )
        flags[0] = Flag::Refine;
    REQUIRE( mesh.adapt( flags, 0 ) );
    MixtureState state( "fragment state", mesh.localGrid() );
    const auto v = Kokkos::create_mirror_view( state.view() );
    Kokkos::deep_copy( v, 0. );
    const int g = mesh.haloWidth();
    for ( int b = 0; b < mesh.numLocalBlocks(); ++b )
    {
        const auto& block = mesh.globalGrid()->localLeaf( b );
        const auto low = mesh.globalGrid()->blockLowCorner( block );
        if ( low[0] == 4 && low[1] == 4 && low[2] == 4 )
        {
            // Four fine cells touch a single coarse face, 4 * (1/2)^3.
            for ( int j : { 4, 5 } )
                for ( int k : { 4, 5 } )
                {
                    v( b, g + 7, g + j, g + k, 0 ) = 1;
                    v( b, g + 7, g + j, g + k, 1 ) =
                        2 * properties.density( 1 );
                }
        }
        if ( low[0] == 8 && low[1] == 0 && low[2] == 0 )
        {
            v( b, g, g + 6, g + 6, 0 ) = 0.5;
            v( b, g, g + 6, g + 6, 1 ) = -4 * properties.density( 0.5 );
            v( b, g + 1, g + 6, g + 6, 0 ) = 0.49;
            v( b, g + 1, g + 7, g + 6, 0 ) = 0.75;
        }
    }
    Kokkos::deep_copy( state.view(), v );
    std::ostringstream output;
    writeFragments( output, state, mesh, properties, 0., 0 );
    if ( mesh.globalGrid()->commRank() != 0 )
    {
        REQUIRE( output.str().empty() );
        return;
    }
    REQUIRE( output.str().starts_with( "step,time,fragment,cells,volume," ) );
    const auto fragments = rows( output.str() );
    REQUIRE( fragments.size() == 2 );
    const auto& main = fragments[0];
    REQUIRE( main[2] == 1 );
    REQUIRE( main[3] == 5 );
    REQUIRE( main[4] == 1 );
    REQUIRE( main[5] ==
             Catch::Approx( std::cbrt( 3 / ( 4 * heliosk::physics::pi ) ) ) );
    REQUIRE( main[6] == Catch::Approx( 8.125 ) );
    REQUIRE( main[7] == Catch::Approx( 6.5 ) );
    REQUIRE( main[8] == Catch::Approx( 6.5 ) );
    REQUIRE( main[9] == Catch::Approx( -1 ) );
    REQUIRE( fragments[1][3] == 1 );
    REQUIRE( fragments[1][4] == 0.75 );
}

//---------------------------------------------------------------------------//
TEST_CASE( "Liquid fragments cross periodic seams and stop at slip walls",
           "[vof][fragments]" )
{
    using namespace fragment_test;
    std::array<std::ostringstream, 2> outputs;
    for ( bool periodic : { false, true } )
    {
        Mesh mesh( MPI_COMM_WORLD, { 0, 0, 0 }, { 16, 16, 16 }, { 16, 16, 16 },
                   { periodic, false, false }, 4, 0, { 8, 8, 8 } );
        MixtureState state( "periodic fragment", mesh.localGrid() );
        const auto v = Kokkos::create_mirror_view( state.view() );
        Kokkos::deep_copy( v, 0. );
        const int g = mesh.haloWidth();
        for ( int b = 0; b < mesh.numLocalBlocks(); ++b )
        {
            const auto& block = mesh.globalGrid()->localLeaf( b );
            if ( block.coord[1] || block.coord[2] )
                continue;
            const int x = block.coord[0] ? 7 : 0;
            v( b, g + x, g + 1, g + 1, 0 ) = x == 0 ? 0.5 : 1;
        }
        Kokkos::deep_copy( state.view(), v );
        writeFragments( outputs[periodic], state, mesh, properties, 1.25, 5 );
    }
    int rank;
    MPI_Comm_rank( MPI_COMM_WORLD, &rank );
    if ( rank == 0 )
        for ( bool periodic : { false, true } )
        {
            const auto& output = outputs[periodic];
            REQUIRE_FALSE( output.str().starts_with( "step," ) );
            const auto fragments = rows( output.str() );
            REQUIRE( fragments.size() == ( periodic ? 1 : 2 ) );
            REQUIRE( fragments[0][0] == 5 );
            REQUIRE( fragments[0][1] == 1.25 );
            REQUIRE( fragments[0][4] == ( periodic ? 1.5 : 1. ) );
            REQUIRE( fragments[0][6] ==
                     Catch::Approx( periodic ? 16 - 1. / 6 : 15.5 ) );
        }
}

//---------------------------------------------------------------------------//
TEST_CASE( "Liquid halos do not seed fragments on dry blocks",
           "[vof][fragments][mpi]" )
{
    using namespace fragment_test;
    Mesh mesh( MPI_COMM_WORLD, { 0, 0, 0 }, { 16, 16, 16 }, { 16, 16, 16 },
               { false, false, false }, 4, 0, { 8, 8, 8 } );
    MixtureState state( "liquid halos", mesh.localGrid() );
    Kokkos::deep_copy( state.view(), 1. );
    const auto v = state.view();
    Kokkos::parallel_for(
        "dry_vof_blocks", heliosk::vof::cellRange( mesh ),
        KOKKOS_LAMBDA( int b, int i, int j, int k ) {
            v( b, i, j, k, 0 ) = 0;
        } );
    std::ostringstream output;
    writeFragments( output, state, mesh, properties, 1., 1 );
    REQUIRE( output.str().empty() );
}

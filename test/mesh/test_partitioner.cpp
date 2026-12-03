#include <catch2/catch_test_macros.hpp>

#include <numeric>

#include "mesh/partitioner.hpp"

using heliosk::mesh::resolveRanksPerDimension;

namespace
{

int commSize()
{
    int size = 1;
    MPI_Comm_size( MPI_COMM_WORLD, &size );
    return size;
}

template <std::size_t NumDim>
int product( const std::array<int, NumDim>& ranks )
{
    return std::accumulate( ranks.begin(), ranks.end(), 1,
                            std::multiplies<int>() );
}

// The invariant every resolved decomposition must satisfy: any dimension
// split over multiple ranks leaves each rank at least halo_width cells.
template <std::size_t NumDim>
bool feasible( const std::array<int, NumDim>& ranks,
               const std::array<int, NumDim>& num_cells, const int halo_width )
{
    for ( std::size_t d = 0; d < NumDim; ++d )
        if ( ranks[d] > 1 && num_cells[d] / ranks[d] < halo_width )
            return false;
    return true;
}

} // end anonymous namespace

TEST_CASE( "resolveRanksPerDimension pins degenerate quasi-1d dimensions",
           "[mesh][partitioner]" )
{
    const int size = commSize();
    std::array<int, 3> ncells = { 128, 1, 1 };
    std::array<bool, 3> decompose = { true, true, true };

    auto ranks = resolveRanksPerDimension<3>( MPI_COMM_WORLD, ncells, 3,
                                              decompose );

    // Every rank must land in x: the degenerate dimensions cannot host
    // more than one rank no matter how many ranks are available.
    REQUIRE( product( ranks ) == size );
    REQUIRE( ranks[0] == size );
    REQUIRE( ranks[1] == 1 );
    REQUIRE( ranks[2] == 1 );
}

TEST_CASE( "resolveRanksPerDimension repins dimensions starved by "
           "redistribution",
           "[mesh][partitioner]" )
{
    const int size = commSize();
    std::array<int, 3> ncells = { 64, 4, 4 };
    std::array<bool, 3> decompose = { true, true, true };

    auto ranks = resolveRanksPerDimension<3>( MPI_COMM_WORLD, ncells, 3,
                                              decompose );

    // A balanced first guess such as (2,2,1) would leave two cells per
    // rank in y, below the halo width: resolution must iterate until
    // every decomposed dimension is wide enough.
    REQUIRE( product( ranks ) == size );
    REQUIRE( feasible( ranks, ncells, 3 ) );
}

TEST_CASE( "resolveRanksPerDimension respects user pinning", "[mesh][partitioner]" )
{
    const int size = commSize();
    std::array<int, 3> ncells = { 16, 16, 16 };
    std::array<bool, 3> decompose = { true, false, false };

    auto ranks = resolveRanksPerDimension<3>( MPI_COMM_WORLD, ncells, 3,
                                              decompose );

    REQUIRE( product( ranks ) == size );
    REQUIRE( ranks[0] == size );
    REQUIRE( ranks[1] == 1 );
    REQUIRE( ranks[2] == 1 );
}

TEST_CASE( "resolveRanksPerDimension throws when no placement is possible",
           "[mesh][partitioner]" )
{
    const int size = commSize();
    std::array<int, 3> ncells = { 2, 1, 1 };
    std::array<bool, 3> decompose = { true, true, true };

    if ( size > 1 )
    {
        // x is too narrow to split even in two, and the degenerate
        // dimensions cannot host ranks either: nothing can be placed.
        REQUIRE_THROWS_AS( resolveRanksPerDimension<3>( MPI_COMM_WORLD,
                                                        ncells, 3, decompose ),
                           std::runtime_error );
    }
    else
    {
        REQUIRE_NOTHROW( resolveRanksPerDimension<3>( MPI_COMM_WORLD, ncells,
                                                      3, decompose ) );
    }
}

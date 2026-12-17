#include <algorithm>
#include <cmath>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "../test_index.hpp"
#include "boundary/boundary_set.hpp"
#include "config.hpp"
#include "run/solver.hpp"

using heliosk::Dim;
using heliosk::EOSParams;
using heliosk::ModelType;
using heliosk::ReconstructorType;
using heliosk::Scalar;
using heliosk::boundary::BoundarySet;
using heliosk::boundary::Type;
using heliosk::mesh::Mesh;
using heliosk::run::Solver;
using heliosk::test::blockAt3;
using heliosk::test::kmaxBlock3;
using heliosk::test::kminBlock3;

TEST_CASE( "HyperbolicCFL matches analytical wave rate", "[run][cfl]" )
{
    constexpr EOSParams params{ 1.4 };
    std::array<Scalar, Dim> low{};
    std::array<Scalar, Dim> high;
    high.fill( 1.0 );
    std::array<int, Dim> ncells;
    ncells.fill( 10 );
    std::array<bool, Dim> periodic;
    periodic.fill( true );

    Mesh<Scalar, Dim> mesh( MPI_COMM_WORLD, low, high, ncells, periodic,
                            ReconstructorType::requiredNumGhost() );
    Solver solver( mesh, params );

    // rho = 1.4, p = 1.0 => c = 1.0; u = (1, 0[, 0]), dx = 0.1.
    // sigma = (|1|+1)/0.1 + (Dim-1)*(0+1)/0.1 = (Dim+1)*10.
    Scalar P[ModelType::PIdx::nprim]{};
    P[ModelType::PIdx::rho] = 1.4;
    P[ModelType::PIdx::u] = 1.0;
    P[ModelType::PIdx::p] = 1.0;
    Scalar C[ModelType::CIdx::ncons]{};
    ModelType::primToCons( P, C, params );
    Kokkos::Array<Scalar, ModelType::CIdx::ncons> c_init;
    for ( int m = 0; m < ModelType::CIdx::ncons; ++m )
        c_init[m] = C[m];

    auto own =
        solver.state().indexSpace( Cabana::Grid::Own(), Cabana::Grid::Local() );
    auto uv = solver.state().view();
    {
        auto host = Kokkos::create_mirror_view( uv );
        for ( long b = own.min( 0 ); b < own.max( 0 ); ++b )
            for ( long i = own.min( 1 ); i < own.max( 1 ); ++i )
                for ( long j = own.min( 2 ); j < own.max( 2 ); ++j )
                    for ( long k = kminBlock3( own ); k < kmaxBlock3( own );
                          ++k )
                        for ( int c = 0; c < ModelType::CIdx::ncons; ++c )
                            blockAt3( host, b, i, j, k, c ) = c_init[c];
        Kokkos::deep_copy( uv, host );
    }
    Kokkos::fence();

    const Scalar expected_dt =
        0.4 / ( static_cast<Scalar>( Dim + 1 ) * Scalar( 10.0 ) );
    REQUIRE( solver.computeDt( 0.4 ) == Catch::Approx( expected_dt ) );
}

TEST_CASE(
    "Closed reflective Sod tube conserves mass and energy and propagates shock",
    "[run][sod]" )
{
    constexpr EOSParams params{ 1.4 };
    std::array<Scalar, Dim> low{};
    std::array<Scalar, Dim> high;
    high.fill( 1.0 );
    std::array<int, Dim> ncells, block_hint;
    const int nc3[3] = { 32, 4, 4 };
    const int bh3[3] = { 8, 4, 4 };
    for ( std::size_t d = 0; d < Dim; ++d )
    {
        ncells[d] = nc3[d];
        block_hint[d] = bh3[d];
    }
    std::array<bool, Dim> periodic;
    const bool pd3[3] = { false, true, true };
    for ( std::size_t d = 0; d < Dim; ++d )
        periodic[d] = pd3[d];

    Mesh<Scalar, Dim> mesh( MPI_COMM_WORLD, low, high, ncells, periodic,
                            ReconstructorType::requiredNumGhost(), 0,
                            block_hint );

    BoundarySet<ModelType> bc;
    bc.setFace( 0, 0, Type::Symmetry );
    bc.setFace( 0, 1, Type::Symmetry );

    Solver solver( mesh, params, bc );

    auto own_cells = mesh.localGrid()->indexSpace(
        Cabana::Grid::Own(), Cabana::Grid::Cell(), Cabana::Grid::Local() );
    const auto& ggrid = *mesh.globalGrid();
    const int ng = mesh.haloWidth();

    auto uv = solver.state().view();
    {
        auto host = Kokkos::create_mirror_view( uv );
        for ( long b = own_cells.min( 0 ); b < own_cells.max( 0 ); ++b )
        {
            const auto& blk = ggrid.localLeaf( static_cast<int>( b ) );
            const auto x0 = ggrid.blockLowCorner( blk );
            const Scalar dx = ggrid.cellSize( blk.level, 0 );
            for ( long i = own_cells.min( 1 ); i < own_cells.max( 1 ); ++i )
                for ( long j = own_cells.min( 2 ); j < own_cells.max( 2 ); ++j )
                    for ( long k = kminBlock3( own_cells );
                          k < kmaxBlock3( own_cells ); ++k )
                    {
                        const Scalar x = x0[0] + ( ( i - ng ) + 0.5 ) * dx;
                        Scalar P[ModelType::PIdx::nprim]{};
                        if ( x < 0.5 )
                        {
                            P[ModelType::PIdx::rho] = 1.0;
                            P[ModelType::PIdx::p] = 1.0;
                        }
                        else
                        {
                            P[ModelType::PIdx::rho] = 0.125;
                            P[ModelType::PIdx::p] = 0.1;
                        }
                        Scalar C[ModelType::CIdx::ncons];
                        ModelType::primToCons( P, C, params );
                        for ( int m = 0; m < ModelType::CIdx::ncons; ++m )
                            blockAt3( host, b, i, j, k, m ) = C[m];
                    }
        }
        Kokkos::deep_copy( uv, host );
    }
    Kokkos::fence();

    const auto total0 = heliosk::test::conservedVolumeIntegral<ModelType>(
        solver.mesh(), solver.state() );

    solver.evolve( 0.1, 0.3 );

    REQUIRE( solver.time() == Catch::Approx( 0.1 ) );
    REQUIRE( solver.stepCount() > 0 );

    const auto total1 = heliosk::test::conservedVolumeIntegral<ModelType>(
        solver.mesh(), solver.state() );
    REQUIRE( total1[ModelType::CIdx::rho] ==
             Catch::Approx( total0[ModelType::CIdx::rho] ).epsilon( 1e-12 ) );
    REQUIRE( total1[ModelType::CIdx::E] ==
             Catch::Approx( total0[ModelType::CIdx::E] ).epsilon( 1e-12 ) );

    // Positivity and right-running shock compression past x = 0.55.
    auto h = Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(),
                                                  solver.state().view() );
    Scalar local_max_right_rho = 0.0;
    int non_positive = 0;
    for ( long b = own_cells.min( 0 ); b < own_cells.max( 0 ); ++b )
    {
        const auto& blk = ggrid.localLeaf( static_cast<int>( b ) );
        const auto x0 = ggrid.blockLowCorner( blk );
        const Scalar dx = ggrid.cellSize( blk.level, 0 );
        for ( long i = own_cells.min( 1 ); i < own_cells.max( 1 ); ++i )
            for ( long j = own_cells.min( 2 ); j < own_cells.max( 2 ); ++j )
                for ( long k = kminBlock3( own_cells );
                      k < kmaxBlock3( own_cells ); ++k )
                {
                    Scalar C[ModelType::CIdx::ncons], P[ModelType::PIdx::nprim];
                    for ( int m = 0; m < ModelType::CIdx::ncons; ++m )
                        C[m] = blockAt3( h, b, i, j, k, m );
                    ModelType::consToPrim( C, P, params );
                    if ( !( P[ModelType::PIdx::rho] > 0.0 &&
                            P[ModelType::PIdx::p] > 0.0 ) )
                        ++non_positive;
                    const Scalar x = x0[0] + ( ( i - ng ) + 0.5 ) * dx;
                    if ( x > 0.55 && x < 0.70 )
                        local_max_right_rho = std::max(
                            local_max_right_rho, P[ModelType::PIdx::rho] );
                }
    }

    int global_non_positive = 0;
    Scalar global_max_right_rho = 0.0;
    MPI_Allreduce( &non_positive, &global_non_positive, 1, MPI_INT, MPI_SUM,
                   MPI_COMM_WORLD );
    MPI_Allreduce( &local_max_right_rho, &global_max_right_rho, 1, MPI_DOUBLE,
                   MPI_MAX, MPI_COMM_WORLD );

    REQUIRE( global_non_positive == 0 );
    REQUIRE( global_max_right_rho > 0.20 );
}

TEST_CASE( "Rejected SSPRK stages leave the accepted Sod solution unchanged",
           "[run][positivity][mpi]" )
{
    heliosk::io::SimulationInput input;
    input.case_name = "sod";
    input.num_cells.fill( 4 );
    input.num_cells[0] = 32;
    input.amr.block_cells.fill( 4 );
    input.amr.block_cells[0] = 8;
    input.periodic.fill( true );
    input.periodic[0] = false;
    input.boundaries.setFace( 0, 0, Type::Symmetry );
    input.boundaries.setFace( 0, 1, Type::Symmetry );
    Solver retried( MPI_COMM_WORLD, input );
    Solver direct( MPI_COMM_WORLD, input );
    retried.evolve( 1.0, 16.0, {}, 1 );
    REQUIRE( retried.rejectedSteps() > 0 );
    REQUIRE( retried.stepCount() == 1 );
    REQUIRE( retried.time() > 0 );
    direct.evolve( retried.time(), 16.0, {}, 1 );
    CHECK( direct.rejectedSteps() == 0 );
    const auto a = Kokkos::create_mirror_view_and_copy(
        Kokkos::HostSpace(), retried.state().view() );
    const auto b = Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(),
                                                        direct.state().view() );
    const auto own =
        direct.state().indexSpace( Cabana::Grid::Own(), Cabana::Grid::Local() );
    Scalar deviation = 0;
    for ( int block = 0; block < own.max( 0 ); ++block )
        for ( int i = own.min( 1 ); i < own.max( 1 ); ++i )
            for ( int j = own.min( 2 ); j < own.max( 2 ); ++j )
                for ( int k = kminBlock3( own ); k < kmaxBlock3( own ); ++k )
                    for ( int c = 0; c < ModelType::ncons(); ++c )
                        deviation = std::max(
                            deviation,
                            std::abs( blockAt3( a, block, i, j, k, c ) -
                                      blockAt3( b, block, i, j, k, c ) ) );
    CHECK( deviation == 0 );
    // One rank corrupts its state. All ranks must fail before CFL or halo
    // exchange.
    if ( direct.mesh().globalGrid()->commRank() == 0 )
        Kokkos::deep_copy( direct.state().view(), Scalar( 0 ) );
    CHECK_THROWS_AS( direct.evolve( 2.0, 0.3, {}, 1 ), std::runtime_error );
    CHECK( direct.stepCount() == 1 );
}

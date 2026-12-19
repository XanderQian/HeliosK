#include <algorithm>
#include <cmath>
#include <iomanip>
#include <sstream>
#include <string>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "../mesh/conserved_integral.hpp"
#include "boundary/physical_boundary.hpp"
#include "hydro/positivity.hpp"
#include "solver/compressible_flow.hpp"
#include "solver/compressible_scheme.hpp"

using heliosk::Dim;
using heliosk::EOSParams;
using heliosk::ModelType;
using heliosk::ReconstructorType;
using heliosk::Scalar;
using heliosk::boundary::Condition;
using heliosk::boundary::DomainBoundary;
using heliosk::mesh::component;
using heliosk::mesh::Mesh;
using heliosk::solver::CompressibleFlow;
using heliosk::test::firstK;
using heliosk::test::pastLastK;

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
    CompressibleFlow solver( mesh, params );

    // rho = 1.4, p = 1.0 => c = 1.0; u = (1, 0[, 0]), dx = 0.1.
    // sigma = (|1|+1)/0.1 + (Dim-1)*(0+1)/0.1 = (Dim+1)*10.
    Scalar P[ModelType::PrimitiveIndex::nprim]{};
    P[ModelType::PrimitiveIndex::rho] = 1.4;
    P[ModelType::PrimitiveIndex::u] = 1.0;
    P[ModelType::PrimitiveIndex::p] = 1.0;
    Scalar C[ModelType::ConservedIndex::ncons]{};
    ModelType::primToCons( P, C, params );
    Kokkos::Array<Scalar, ModelType::ConservedIndex::ncons> c_init;
    for ( int m = 0; m < ModelType::ConservedIndex::ncons; ++m )
        c_init[m] = C[m];

    auto own =
        solver.state().indexSpace( Cabana::Grid::Own(), Cabana::Grid::Local() );
    auto uv = solver.state().view();
    {
        auto host = Kokkos::create_mirror_view( uv );
        for ( long b = own.min( 0 ); b < own.max( 0 ); ++b )
            for ( long i = own.min( 1 ); i < own.max( 1 ); ++i )
                for ( long j = own.min( 2 ); j < own.max( 2 ); ++j )
                    for ( long k = firstK( own ); k < pastLastK( own ); ++k )
                        for ( int c = 0; c < ModelType::ConservedIndex::ncons;
                              ++c )
                            component( host, b, i, j, k, c ) = c_init[c];
        Kokkos::deep_copy( uv, host );
    }
    Kokkos::fence();

    const Scalar expected_dt =
        0.4 / ( static_cast<Scalar>( Dim + 1 ) * Scalar( 10.0 ) );
    REQUIRE( solver.computeDt( 0.4 ) == Catch::Approx( expected_dt ) );
}

TEST_CASE( "Closed reflective Sod tube conserves mass and energy and "
           "propagates shock",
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

    DomainBoundary<ModelType> bc;
    bc.setFace( 0, 0, Condition::Symmetry );
    bc.setFace( 0, 1, Condition::Symmetry );

    CompressibleFlow solver( mesh, params, bc );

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
                    for ( long k = firstK( own_cells );
                          k < pastLastK( own_cells ); ++k )
                    {
                        const Scalar x = x0[0] + ( ( i - ng ) + 0.5 ) * dx;
                        Scalar P[ModelType::PrimitiveIndex::nprim]{};
                        if ( x < 0.5 )
                        {
                            P[ModelType::PrimitiveIndex::rho] = 1.0;
                            P[ModelType::PrimitiveIndex::p] = 1.0;
                        }
                        else
                        {
                            P[ModelType::PrimitiveIndex::rho] = 0.125;
                            P[ModelType::PrimitiveIndex::p] = 0.1;
                        }
                        Scalar C[ModelType::ConservedIndex::ncons];
                        ModelType::primToCons( P, C, params );
                        for ( int m = 0; m < ModelType::ConservedIndex::ncons;
                              ++m )
                            component( host, b, i, j, k, m ) = C[m];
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
    REQUIRE( total1[ModelType::ConservedIndex::rho] ==
             Catch::Approx( total0[ModelType::ConservedIndex::rho] )
                 .epsilon( 1e-12 ) );
    REQUIRE( total1[ModelType::ConservedIndex::E] ==
             Catch::Approx( total0[ModelType::ConservedIndex::E] )
                 .epsilon( 1e-12 ) );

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
                for ( long k = firstK( own_cells ); k < pastLastK( own_cells );
                      ++k )
                {
                    Scalar C[ModelType::ConservedIndex::ncons],
                        P[ModelType::PrimitiveIndex::nprim];
                    for ( int m = 0; m < ModelType::ConservedIndex::ncons; ++m )
                        C[m] = component( h, b, i, j, k, m );
                    ModelType::consToPrim( C, P, params );
                    if ( !( P[ModelType::PrimitiveIndex::rho] > 0.0 &&
                            P[ModelType::PrimitiveIndex::p] > 0.0 ) )
                        ++non_positive;
                    const Scalar x = x0[0] + ( ( i - ng ) + 0.5 ) * dx;
                    if ( x > 0.55 && x < 0.70 )
                        local_max_right_rho =
                            std::max( local_max_right_rho,
                                      P[ModelType::PrimitiveIndex::rho] );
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

TEST_CASE( "Invalid Sod states stop evolution on every rank",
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
    input.boundaries.setFace( 0, 0, Condition::Symmetry );
    input.boundaries.setFace( 0, 1, Condition::Symmetry );
    CompressibleFlow solver( MPI_COMM_WORLD, input );

    SECTION( "An oversized step fails at the original CFL time step" )
    {
        const Scalar cfl = 16.0;
        const Scalar dt = solver.computeDt( cfl );
        std::ostringstream expected;
        expected << "inadmissible forward Euler step=0 stage=1 time=0 dt="
                 << std::setprecision( 17 ) << dt << " rank=";
        std::string diagnostic;
        try
        {
            solver.evolve( 1.0, cfl, {}, 1 );
        }
        catch ( const heliosk::hydro::InadmissibleStep& error )
        {
            diagnostic = error.what();
        }
        INFO( diagnostic );
        CHECK( diagnostic.starts_with( expected.str() ) );
        CHECK( diagnostic.find( " cell=(" ) != std::string::npos );
    }
    SECTION( "An invalid initial state on one rank fails before the CFL "
             "calculation" )
    {
        if ( solver.mesh().globalGrid()->commRank() == 0 )
            Kokkos::deep_copy( solver.state().view(), Scalar( 0 ) );
        CHECK_THROWS_AS( solver.evolve( 1.0, 0.3, {}, 1 ),
                         heliosk::hydro::InadmissibleStep );
    }
    CHECK( solver.stepCount() == 0 );
    CHECK( solver.time() == 0 );
}

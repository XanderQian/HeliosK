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
using heliosk::test::at3;
using heliosk::test::kmax3;
using heliosk::test::kmin3;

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

    // rho = 1.4, p = 1.0 => c = 1.0; u = (1, 0, 0), dx = 0.1.
    // sigma = (|1|+1)/0.1 + (0+1)/0.1 + (0+1)/0.1 = 40 => dt(cfl=0.4) = 0.01.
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
        for ( long i = own.min( 0 ); i < own.max( 0 ); ++i )
            for ( long j = own.min( 1 ); j < own.max( 1 ); ++j )
                for ( long k = kmin3( own ); k < kmax3( own ); ++k )
                    for ( int c = 0; c < ModelType::CIdx::ncons; ++c )
                        at3( host, i, j, k, c ) = c_init[c];
        Kokkos::deep_copy( uv, host );
    }
    Kokkos::fence();

    REQUIRE( solver.computeDt( 0.4 ) == Catch::Approx( 0.01 ) );
}

TEST_CASE(
    "Closed reflective Sod tube conserves mass and energy and propagates shock",
    "[run][sod]" )
{
    constexpr EOSParams params{ 1.4 };
    std::array<Scalar, Dim> low{};
    std::array<Scalar, Dim> high;
    high.fill( 1.0 );
    std::array<int, Dim> ncells;
    const int nc3[3] = { 32, 4, 4 };
    for ( std::size_t d = 0; d < Dim; ++d )
        ncells[d] = nc3[d];
    std::array<bool, Dim> periodic;
    const bool pd3[3] = { false, true, true };
    for ( std::size_t d = 0; d < Dim; ++d )
        periodic[d] = pd3[d];

    Mesh<Scalar, Dim> mesh( MPI_COMM_WORLD, low, high, ncells, periodic,
                            ReconstructorType::requiredNumGhost() );

    BoundarySet<ModelType> bc;
    bc.setFace( 0, 0, Type::Symmetry );
    bc.setFace( 0, 1, Type::Symmetry );

    Solver solver( mesh, params, bc );

    auto own_cells = mesh.localGrid()->indexSpace(
        Cabana::Grid::Own(), Cabana::Grid::Cell(), Cabana::Grid::Local() );
    auto global_cells = mesh.localGrid()->indexSpace(
        Cabana::Grid::Own(), Cabana::Grid::Cell(), Cabana::Grid::Global() );
    const long off_i = global_cells.min( 0 ) - own_cells.min( 0 );
    const Scalar dx = mesh.cellSize( 0 );

    auto uv = solver.state().view();
    {
        auto host = Kokkos::create_mirror_view( uv );
        for ( long i = own_cells.min( 0 ); i < own_cells.max( 0 ); ++i )
            for ( long j = own_cells.min( 1 ); j < own_cells.max( 1 ); ++j )
                for ( long k = kmin3( own_cells ); k < kmax3( own_cells ); ++k )
                {
                    const Scalar x = ( ( i + off_i ) + 0.5 ) * dx;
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
                        at3( host, i, j, k, m ) = C[m];
                }
        Kokkos::deep_copy( uv, host );
    }
    Kokkos::fence();

    auto sumConserved = [&]()
    {
        auto own = solver.state().indexSpace( Cabana::Grid::Own(),
                                              Cabana::Grid::Local() );
        auto h = Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(),
                                                      solver.state().view() );
        std::array<Scalar, ModelType::CIdx::ncons> loc{}, glob{};
        for ( long i = own.min( 0 ); i < own.max( 0 ); ++i )
            for ( long j = own.min( 1 ); j < own.max( 1 ); ++j )
                for ( long k = kmin3( own ); k < kmax3( own ); ++k )
                    for ( int m = 0; m < ModelType::CIdx::ncons; ++m )
                        loc[m] += at3( h, i, j, k, m );
        MPI_Allreduce( loc.data(), glob.data(), ModelType::CIdx::ncons,
                       MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD );
        return glob;
    };

    const auto total0 = sumConserved();

    solver.advanceTo( 0.1, 0.3 );

    REQUIRE( solver.time() == Catch::Approx( 0.1 ) );
    REQUIRE( solver.stepCount() > 0 );

    const auto total1 = sumConserved();
    REQUIRE( total1[ModelType::CIdx::rho] ==
             Catch::Approx( total0[ModelType::CIdx::rho] ).epsilon( 1e-12 ) );
    REQUIRE( total1[ModelType::CIdx::E] ==
             Catch::Approx( total0[ModelType::CIdx::E] ).epsilon( 1e-12 ) );

    // Positivity and right-running shock compression past x = 0.55.
    auto h = Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(),
                                                  solver.state().view() );
    Scalar local_max_right_rho = 0.0;
    int non_positive = 0;
    for ( long i = own_cells.min( 0 ); i < own_cells.max( 0 ); ++i )
        for ( long j = own_cells.min( 1 ); j < own_cells.max( 1 ); ++j )
            for ( long k = kmin3( own_cells ); k < kmax3( own_cells ); ++k )
            {
                Scalar C[ModelType::CIdx::ncons], P[ModelType::PIdx::nprim];
                for ( int m = 0; m < ModelType::CIdx::ncons; ++m )
                    C[m] = at3( h, i, j, k, m );
                ModelType::consToPrim( C, P, params );
                if ( !( P[ModelType::PIdx::rho] > 0.0 &&
                        P[ModelType::PIdx::p] > 0.0 ) )
                    ++non_positive;
                const Scalar x = ( ( i + off_i ) + 0.5 ) * dx;
                if ( x > 0.55 && x < 0.70 )
                    local_max_right_rho = std::max( local_max_right_rho,
                                                    P[ModelType::PIdx::rho] );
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

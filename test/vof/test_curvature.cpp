//---------------------------------------------------------------------------//
/*!
  \file test_curvature.cpp
  \brief Restoring force and early evolution of a standing capillary wave.
*/
#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "vof/advection.hpp"
#include "vof/curvature.hpp"
#include "vof/initial_condition.hpp"
#include "vof/pressure_projection.hpp"

namespace heliosk
{
namespace vof
{

//---------------------------------------------------------------------------//
TEST_CASE( "An inviscid capillary wave accelerates toward equilibrium and "
           "transports its liquid volume across MPI blocks",
           "[vof][capillary][wave][mpi]" )
{
    constexpr int nx = 48, ny = 8, nz = 32, steps = 12;
    constexpr Scalar h = 1. / nx;
    constexpr Scalar depth = ( nz / 2 + 0.5 ) * h;
    constexpr Scalar wave_number = 2 * physics::pi;
    const PhaseProperties properties{ 10, 1, 0, 0, 1 };
    Mesh mesh( MPI_COMM_WORLD, { 0, 0, 0 }, { 1, ny * h, nz * h },
               { nx, ny, nz }, { true, true, false }, 4, 0, { 8, 8, 8 } );
    MixtureState state( "wave", mesh.localGrid() ),
        old( "old", mesh.localGrid() );
    Cells<1> pressure( "pressure", mesh.localGrid() ),
        kappa( "curvature", mesh.localGrid() );
    Cells<3> patch( "wave_geometry", mesh.localGrid() );
    Faces<1> velocity( mesh.localGrid() );
    Faces<4> flux( mesh.localGrid() );
    PressureProjection projection( mesh );
    const auto q = Kokkos::create_mirror_view( state.view() );
    const auto faces = faceViews( velocity );
    const std::array w{ Kokkos::create_mirror_view( faces[0] ),
                        Kokkos::create_mirror_view( faces[1] ),
                        Kokkos::create_mirror_view( faces[2] ) };
    const auto low = Kokkos::create_mirror_view_and_copy(
        Kokkos::HostSpace{}, mesh.blockLowCorners() );
    const auto n = mesh.blockCells();
    const int g = mesh.haloWidth();

    // One mixed layer contains the entire cosine wave. Its column average
    // follows by integrating over the cell width, including the sinc factor.
    const Scalar phase = 0.5 * wave_number * h;
    const Scalar amplitude = ( h / 8 ) * std::sin( phase ) / phase;
    auto cells = [&]( auto&& visit )
    {
        for ( int b = 0; b < mesh.numLocalBlocks(); ++b )
            for ( int i = g; i < g + n[0]; ++i )
            {
                const Scalar x = low( b, 0 ) + ( i - g + 0.5 ) * h;
                const Scalar mode = std::cos( wave_number * x );
                for ( int j = g; j < g + n[1]; ++j )
                    for ( int k = g; k < g + n[2]; ++k )
                    {
                        const Scalar z = low( b, 2 ) + ( k - g + 0.5 ) * h;
                        visit( b, i, j, k, mode, z );
                    }
            }
    };
    Kokkos::deep_copy( q, Scalar( 0 ) );
    Kokkos::deep_copy( pressure.view(), Scalar( 0 ) );
    cells(
        [&]( int b, int i, int j, int k, Scalar mode, Scalar z )
        {
            const Scalar eta = depth + amplitude * mode;
            q( b, i, j, k, 0 ) = std::clamp( 0.5 + ( eta - z ) / h, 0., 1. );
        } );

    Kokkos::deep_copy( state.view(), q );

    // Zero normal velocity at the two lids gives coth(k H) for the added
    // inertia of each phase. The linear mode satisfies a'' = -omega^2 a.
    const Scalar inertia =
        properties.rho_liquid / std::tanh( wave_number * depth ) +
        properties.rho_gas / std::tanh( wave_number * ( nz * h - depth ) );
    const Scalar omega2 =
        properties.sigma * std::pow( wave_number, 3 ) / inertia;
    const Scalar dt =
        0.45 * std::sqrt( ( properties.rho_liquid + properties.rho_gas ) * h *
                          h * h / ( 2 * physics::pi * properties.sigma ) );
    constexpr Scalar tolerance = 1.e-12;
    Scalar acceleration = 0;
    Scalar height = amplitude;
    for ( int step = 0; step < steps; ++step )
    {
        computeCurvature( state, mesh, kappa, patch );
        projection.project( state, pressure, kappa, velocity, properties, dt,
                            tolerance, 1000 );
        advect( state, old, flux, velocity, mesh, properties, dt, step );

        Kokkos::deep_copy( q, state.view() );
        for ( int d = 0; d < 3; ++d )
            Kokkos::deep_copy( w[d], faces[d] );
        Scalar sums[3]{}; // Liquid volume, height and vertical velocity modes.
        Scalar defect = 0;
        int invalid = 0;
        cells(
            [&]( int b, int i, int j, int k, Scalar mode, Scalar z )
            {
                const Scalar c = q( b, i, j, k, 0 );
                const Scalar weight = 2 * mode / ( nx * ny );
                sums[0] += c * h * h * h;
                sums[1] += weight * h * c;
                if ( std::abs( z - depth ) < 0.5 * h )
                    sums[2] +=
                        weight * 0.5 *
                        ( w[2]( b, i, j, k, 0 ) + w[2]( b, i, j, k + 1, 0 ) );
                const Scalar div =
                    ( w[0]( b, i + 1, j, k, 0 ) - w[0]( b, i, j, k, 0 ) +
                      w[1]( b, i, j + 1, k, 0 ) - w[1]( b, i, j, k, 0 ) +
                      w[2]( b, i, j, k + 1, 0 ) - w[2]( b, i, j, k, 0 ) ) /
                    h;
                defect = std::max( defect, dt * std::abs( div ) );
                invalid += !( c >= 0 && c <= 1 && std::isfinite( div ) );
                for ( int m = 1; m < 4; ++m )
                    invalid += !std::isfinite( q( b, i, j, k, m ) );
            } );
        MPI_Allreduce( MPI_IN_PLACE, sums, 3, MPI_DOUBLE, MPI_SUM,
                       MPI_COMM_WORLD );
        MPI_Allreduce( MPI_IN_PLACE, &defect, 1, MPI_DOUBLE, MPI_MAX,
                       MPI_COMM_WORLD );
        MPI_Allreduce( MPI_IN_PLACE, &invalid, 1, MPI_INT, MPI_SUM,
                       MPI_COMM_WORLD );
        CAPTURE( step );
        REQUIRE( invalid == 0 );
        REQUIRE( defect <= 1.001 * tolerance );
        REQUIRE( std::abs( sums[0] / ( ny * h * depth ) - 1 ) < 1.e-11 );
        REQUIRE( sums[2] < 0 );
        REQUIRE( sums[1] < height );
        height = sums[1];
        if ( step == 0 )
            acceleration = sums[2] / dt;
    }

    // Project before transport, so a constant initial acceleration contributes
    // dt^2 times 1 + ... + steps. Here omega * steps * dt is close to 0.1.
    const Scalar expected = 0.5 * omega2 * dt * dt * steps * ( steps + 1 );
    const Scalar force_ratio = -acceleration / ( omega2 * amplitude );
    const Scalar displacement_ratio = ( 1 - height / amplitude ) / expected;
    if ( mesh.globalGrid()->commRank() == 0 )
        std::cout << "Capillary wave acceleration ratio=" << force_ratio
                  << " displacement ratio=" << displacement_ratio << '\n';
    REQUIRE( std::abs( force_ratio - 1 ) < 0.08 );
    REQUIRE( std::abs( displacement_ratio - 1 ) < 0.08 );
}

//---------------------------------------------------------------------------//
TEST_CASE( "Cell-averaged quartic heights recover the local graph derivatives",
           "[vof][curvature]" )
{
    Kokkos::View<Scalar*****, Kokkos::HostSpace> q( "quartic", 1, 9, 9, 9, 1 );
    // Unit-cell averages of x^m for m=2,3,4 are x²+1/12, x³+x/4,
    // and x⁴+x²/2+1/80. Cross terms test the mixed derivative.
    constexpr Scalar a = 0.15, b = -0.12, xx = -0.09, xy = 0.04, yy = 0.06;
    for ( int i = -4; i <= 4; ++i )
        for ( int j = -4; j <= 4; ++j )
        {
            const Scalar x = i, y = j;
            const Scalar x2 = x * x + 1. / 12, y2 = y * y + 1. / 12;
            const Scalar x3 = x * x * x + x / 4, y3 = y * y * y + y / 4;
            const Scalar x4 = x * x * x * x + x * x / 2 + 1. / 80;
            const Scalar height = a * x + b * y + 0.5 * xx * x2 + xy * x * y +
                                  0.5 * yy * y2 + 0.006 * x3 - 0.01 * x * y2 +
                                  0.002 * x4 + 0.003 * x2 * y2 -
                                  0.002 * x3 * y + 0.005 * x * y3;
            for ( int k = -4; k <= 4; ++k )
                q( 0, i + 4, j + 4, k + 4, 0 ) =
                    std::clamp( height + 0.5 - k, 0., 1. );
        }
    const Scalar exact =
        -( ( 1 + b * b ) * xx - 2 * a * b * xy + ( 1 + a * a ) * yy ) /
        std::pow( 1 + a * a + b * b, 1.5 );
    int method = -1;
    const Scalar result = curvature( q, 0, 4, 4, 4, 1., &method );
    REQUIRE( method == FullHeight );
    REQUIRE( std::abs( result - exact ) < 1.e-12 );
}

//---------------------------------------------------------------------------//
TEST_CASE(
    "An aligned phase jump at an MPI block boundary has zero planar force",
    "[vof][curvature][mpi]" )
{
    Mesh mesh( MPI_COMM_WORLD, { 0, 0, 0 }, { 1, 1, 1 }, { 16, 16, 16 },
               { true, true, false }, 4, 0, { 8, 8, 8 } );
    MixtureState state( "planar_sheet", mesh.localGrid() );
    Cells<1> kappa( "curvature", mesh.localGrid() );
    Cells<3> patch( "patch", mesh.localGrid() );
    const auto q = Kokkos::create_mirror_view( state.view() );
    const auto low = Kokkos::create_mirror_view_and_copy(
        Kokkos::HostSpace{}, mesh.blockLowCorners() );
    Kokkos::deep_copy( q, Scalar( 0 ) );
    for ( int b = 0; b < mesh.numLocalBlocks(); ++b )
        for ( int i = 4; i < 12; ++i )
            for ( int j = 4; j < 12; ++j )
                for ( int k = 4; k < 12; ++k )
                    q( b, i, j, k, 0 ) = low( b, 2 ) < 0.5;
    Kokkos::deep_copy( state.view(), q );
    const auto methods = computeCurvature( state, mesh, kappa, patch );
    long long aligned = methods.back();
    MPI_Allreduce( MPI_IN_PLACE, &aligned, 1, MPI_LONG_LONG_INT, MPI_SUM,
                   MPI_COMM_WORLD );
    REQUIRE( aligned == 2 * 16 * 16 );
    const auto values = Kokkos::create_mirror_view_and_copy(
        Kokkos::HostSpace{}, kappa.view() );
    Scalar peak = 0;
    for ( int b = 0; b < mesh.numLocalBlocks(); ++b )
        for ( int i = 4; i < 12; ++i )
            for ( int j = 4; j < 12; ++j )
                for ( int k = 4; k < 12; ++k )
                    peak =
                        std::max( peak, std::abs( values( b, i, j, k, 0 ) ) );
    MPI_Allreduce( MPI_IN_PLACE, &peak, 1, MPI_DOUBLE, MPI_MAX,
                   MPI_COMM_WORLD );
    REQUIRE( peak == 0 );
}

//---------------------------------------------------------------------------//
TEST_CASE( "Shared PLIC facets follow a moving drop across coarse-fine seams",
           "[vof][curvature][mpi]" )
{
    Mesh mesh( MPI_COMM_WORLD, { 0, 0, 0 }, { 1, 1, 1 }, { 16, 16, 16 },
               { false, false, false }, 4, 1, { 8, 8, 8 } );
    using Flag = Cabana::Grid::RefineFlag;
    std::vector<Flag> flags( mesh.numLocalBlocks(), Flag::Keep );
    if ( mesh.globalGrid()->localBeginGid() == 0 && !flags.empty() )
        flags.front() = Flag::Refine;
    REQUIRE( mesh.adapt( flags, 0 ) );
    MixtureState state( "drop", mesh.localGrid() );
    Cells<1> kappa( "curvature", mesh.localGrid() );
    Cells<3> patch( "surface", mesh.localGrid() );
    CurvatureStencils stencils;
    const auto h = mesh.blockCellSizes<Kokkos::HostSpace>();
    InitialCondition drop;
    drop.radius = 0.214;
    for ( Scalar x : { 0.47, 0.56 } )
    {
        drop.center = { x, 0.45, 0.43 };
        initialize( state, mesh, { 1000, 1, 0, 0, 1 }, drop );
        computeCurvature( state, mesh, kappa, patch, stencils );
        const auto q = Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(),
                                                            state.view() );
        const auto raw = Kokkos::create_mirror_view_and_copy(
            Kokkos::HostSpace(), patch.view() );
        Scalar error = 0;
        int counts[2] = {};
        for ( int b = 0; b < mesh.numLocalBlocks(); ++b )
            for ( int i = 4; i < 12; ++i )
                for ( int j = 4; j < 12; ++j )
                    for ( int k = 4; k < 12; ++k )
                    {
                        const Scalar c = q( b, i, j, k, 0 );
                        if ( c <= 0 || c >= 1 )
                            continue;
                        int method;
                        const Scalar direct =
                            curvature( q, b, i, j, k, h( b, 0 ), &method );
                        error = std::max(
                            error, std::abs( direct - raw( b, i, j, k, 0 ) ) );
                        counts[0] += method == FacetFit;
                        counts[1] += method != raw( b, i, j, k, 1 );
                    }
        MPI_Allreduce( MPI_IN_PLACE, counts, 2, MPI_INT, MPI_SUM,
                       MPI_COMM_WORLD );
        MPI_Allreduce( MPI_IN_PLACE, &error, 1, MPI_DOUBLE, MPI_MAX,
                       MPI_COMM_WORLD );
        CAPTURE( x );
        REQUIRE( counts[0] > 0 );
        REQUIRE( counts[1] == 0 );
        REQUIRE( error < 1.e-8 );
    }
}

} // namespace vof
} // namespace heliosk

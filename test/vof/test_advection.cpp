//---------------------------------------------------------------------------//
/*!
  \file test_advection.cpp
  \brief Distributed geometric transport, stress divergence and explicit time
  step.
*/
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <vector>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "vof/advection.hpp"
#include "vof/initial_condition.hpp"

namespace heliosk
{
namespace vof
{
namespace advection_test
{

template <class F>
void cells( const Mesh& mesh, F&& f )
{
    const auto low = Kokkos::create_mirror_view_and_copy(
        Kokkos::HostSpace{}, mesh.blockLowCorners() );
    const auto h = Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace{},
                                                        mesh.blockCellSizes() );
    const int g = mesh.haloWidth();
    const auto n = mesh.blockCells();
    for ( int b = 0; b < mesh.numLocalBlocks(); ++b )
        for ( int i = g; i < g + n[0]; ++i )
            for ( int j = g; j < g + n[1]; ++j )
                for ( int k = g; k < g + n[2]; ++k )
                {
                    const Vector x = {
                        low( b, 0 ) + h( b, 0 ) * ( i - g + 0.5 ),
                        low( b, 1 ) + h( b, 1 ) * ( j - g + 0.5 ),
                        low( b, 2 ) + h( b, 2 ) * ( k - g + 0.5 ) };
                    f( b, i, j, k, x );
                }
}

//! Place a coarse-fine interface at x = 1/2 and another at the periodic seam.
inline void refineRightHalf( Mesh& mesh )
{
    using Flag = Cabana::Grid::RefineFlag;
    std::vector<Flag> flags( mesh.numLocalBlocks(), Flag::Keep );
    const auto low = Kokkos::create_mirror_view_and_copy(
        Kokkos::HostSpace{}, mesh.blockLowCorners() );
    for ( int b = 0; b < mesh.numLocalBlocks(); ++b )
        if ( low( b, 0 ) >= 0.5 )
            flags[b] = Flag::Refine;
    mesh.adapt( flags, 0 );
}

} // namespace advection_test

//---------------------------------------------------------------------------//
TEST_CASE( "A fully mixed periodic flow fills every swept face of rectangular "
           "blocks, then empties the face list at rest",
           "[vof][advection][mpi]" )
{
    Mesh mesh( MPI_COMM_WORLD, { 0, 0, 0 }, { 1, 1.25, 1.5 }, { 16, 20, 24 },
               { true, true, true }, 4, 0, { 8, 10, 12 } );
    const PhaseProperties properties{ 1, 1, 0, 0, 0 };
    MixtureState state( "uniform", mesh.localGrid() ),
        previous( "previous", mesh.localGrid() );
    Faces<4> flux( mesh.localGrid() );
    Faces<1> velocity( mesh.localGrid() );
    Kokkos::deep_copy( state.view(), Scalar( 0.5 ) );
    const int blocks = mesh.numLocalBlocks();
    REQUIRE( maxSweptFaces( mesh ) == blocks * 9 * 10 * 12 );
    Kokkos::View<int*> mixed( "mixed_faces", maxSweptFaces( mesh ) + 1 );
    // The first three permutations finish in z, x and y respectively.
    const int counts[] = { 8 * 10 * 13, 9 * 10 * 12, 8 * 11 * 12, 0 };
    for ( int step = 0; step < 4; ++step )
    {
        for ( auto& w : faceViews( velocity ) )
            Kokkos::deep_copy( w, step == 3 ? 0. : 0.5 );
        for ( auto& f : faceViews( flux ) )
            Kokkos::deep_copy( f, std::numeric_limits<Scalar>::quiet_NaN() );
        advect( state, previous, flux, velocity, mesh, properties,
                0.2 * mesh.cellSize( 0 ), step, false, mixed );
        const auto faces =
            Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace{}, mixed );
        CAPTURE( step );
        REQUIRE( faces( 0 ) == blocks * counts[step] );
    }
    const auto q = Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace{},
                                                        state.view() );
    Scalar error = 0;
    advection_test::cells(
        mesh,
        [&]( int b, int i, int j, int k, Vector )
        {
            for ( int m = 0; m < 4; ++m )
                error = std::max( error, std::abs( q( b, i, j, k, m ) - 0.5 ) );
        } );
    REQUIRE( error < 1.e-13 );
}

//---------------------------------------------------------------------------//
TEST_CASE( "A translating sphere conserves phase volume, momentum and uniform "
           "velocity across MPI blocks and a periodic seam",
           "[vof][advection][mpi]" )
{
    Mesh mesh( MPI_COMM_WORLD, { 0, 0, 0 }, { 1, 1, 1 }, { 32, 32, 32 },
               { true, true, true }, 4, 0, { 8, 8, 8 } );
    const PhaseProperties properties{ 10000, 1, 0, 0, 0 };
    InitialCondition drop;
    drop.center = { 0.803, 0.52, 0.49 };
    drop.radius = 0.1875;
    drop.velocity = { 1, -0.5, 0.25 };
    MixtureState state( "translating", mesh.localGrid() ),
        previous( "old", mesh.localGrid() );
    Faces<4> flux( mesh.localGrid() );
    Faces<1> velocity( mesh.localGrid() );
    const auto w = faceViews( velocity );
    for ( int d = 0; d < 3; ++d )
        Kokkos::deep_copy( w[d], drop.velocity[d] );
    initialize( state, mesh, properties, drop );
    const Scalar h = mesh.cellSize( 0 );
    const Scalar dt = 0.25 * h;
    constexpr int steps =
        12; // Two complete permutations of the six sweep orders.
    for ( int step = 0; step < steps; ++step )
        advect( state, previous, flux, velocity, mesh, properties, dt, step );

    const auto q = Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace{},
                                                        state.view() );
    Scalar integral[6]{}; // volume, three momenta, shape error, wrapped volume
    Scalar error[2]{};
    advection_test::cells(
        mesh,
        [&]( int b, int i, int j, int k, Vector x )
        {
            const Scalar c = q( b, i, j, k, 0 );
            const Scalar dv = h * h * h;
            integral[0] += c * dv;
            if ( x[0] < 0.125 )
                integral[5] += c * dv;
            error[0] = std::max( { error[0], -c, c - 1 } );
            for ( int d = 0; d < 3; ++d )
            {
                const Scalar momentum = q( b, i, j, k, d + 1 );
                integral[d + 1] += momentum * dv;
                error[1] = std::max(
                    error[1], std::abs( momentum / properties.density( c ) -
                                        drop.velocity[d] ) );
                x[d] -= drop.center[d] + steps * dt * drop.velocity[d];
                x[d] = ( x[d] - std::round( x[d] ) ) / drop.radius;
            }
            const Scalar a = h / drop.radius;
            const auto exact = droplet::liquidPortion( x, { a, a, a }, 0 );
            integral[4] += std::abs( exact.fraction - c ) * dv;
        } );
    MPI_Allreduce( MPI_IN_PLACE, integral, 6, MPI_DOUBLE, MPI_SUM,
                   MPI_COMM_WORLD );
    MPI_Allreduce( MPI_IN_PLACE, error, 2, MPI_DOUBLE, MPI_MAX,
                   MPI_COMM_WORLD );
    const Scalar volume = 4 * physics::pi * std::pow( drop.radius, 3 ) / 3;
    REQUIRE( integral[0] == Catch::Approx( volume ).epsilon( 1.e-11 ) );
    for ( int d = 0; d < 3; ++d )
        REQUIRE(
            integral[d + 1] ==
            Catch::Approx( properties.density( volume ) * drop.velocity[d] )
                .epsilon( 1.e-11 ) );
    REQUIRE( integral[4] / volume < 0.15 );
    REQUIRE( integral[5] / volume > 0.05 );
    REQUIRE( error[0] == 0 );
    REQUIRE( error[1] < 1.e-8 );
}

//---------------------------------------------------------------------------//
TEST_CASE( "A pure phase carries steady shear and damps by the discrete "
           "viscous Fourier factor",
           "[vof][advection][viscosity][mpi]" )
{
    Mesh mesh( MPI_COMM_WORLD, { 0, 0, 0 }, { 1, 1, 1 }, { 16, 16, 16 },
               { true, true, true }, 4, 0, { 8, 8, 8 } );
    const PhaseProperties properties{ 10, 1, 0.5, 0.2, 0 };
    MixtureState state( "shear", mesh.localGrid() ),
        old( "old", mesh.localGrid() );
    Faces<4> flux( mesh.localGrid() );
    Faces<1> velocity( mesh.localGrid() );
    const auto q = Kokkos::create_mirror_view( state.view() );
    const auto w = faceViews( velocity );
    const auto shear = Kokkos::create_mirror_view( w[0] );
    Kokkos::deep_copy( w[1], Scalar( 0 ) );
    Kokkos::deep_copy( w[2], Scalar( 0 ) );
    const Scalar h = mesh.cellSize( 0 );
    const Scalar dt = h * h / ( 12 * 0.2 );
    for ( Scalar c : { 0., 1. } )
    {
        const Scalar rho = properties.density( c );
        const Scalar nu = properties.viscosity( c ) / rho;
        Kokkos::deep_copy( q, Scalar( 0 ) );
        advection_test::cells( mesh,
                               [&]( int b, int i, int j, int k, Vector x )
                               {
                                   const Scalar ux =
                                       std::sin( 2 * physics::pi * x[1] );
                                   q( b, i, j, k, 0 ) = c;
                                   q( b, i, j, k, 1 ) = rho * ux;
                                   shear( b, i, j, k, 0 ) = ux;
                                   shear( b, i + 1, j, k, 0 ) = ux;
                               } );
        Kokkos::deep_copy( state.view(), q );
        Kokkos::deep_copy( w[0], shear );
        REQUIRE( stableStep( mesh, velocity, properties, 0.5, 1 ) ==
                 Catch::Approx( dt ) );
        advect( state, old, flux, velocity, mesh, properties, dt, 0 );
        diffuse( state, flux, mesh, properties, dt );
        Kokkos::deep_copy( q, state.view() );
        const Scalar factor =
            1 - 4 * nu * dt / ( h * h ) *
                    std::pow( std::sin( physics::pi * h ), 2 );
        Scalar error = 0;
        advection_test::cells(
            mesh,
            [&]( int b, int i, int j, int k, Vector x )
            {
                const Scalar exact =
                    rho * factor * std::sin( 2 * physics::pi * x[1] );
                error = std::max( { error, std::abs( q( b, i, j, k, 0 ) - c ),
                                    std::abs( q( b, i, j, k, 1 ) - exact ),
                                    std::abs( q( b, i, j, k, 2 ) ),
                                    std::abs( q( b, i, j, k, 3 ) ) } );
            } );
        MPI_Allreduce( MPI_IN_PLACE, &error, 1, MPI_DOUBLE, MPI_MAX,
                       MPI_COMM_WORLD );
        REQUIRE( error < 1.e-12 );
    }
}

//---------------------------------------------------------------------------//
TEST_CASE( "The finest blocks constrain the global transport and capillary "
           "time steps",
           "[vof][advection][mpi]" )
{
    Mesh mesh( MPI_COMM_WORLD, { 0, 0, 0 }, { 1, 1, 1 }, { 16, 16, 16 },
               { true, true, true }, 4, 1, { 8, 8, 8 } );
    {
        Faces<1> rest( mesh.localGrid() );
        Faces<4> flux( mesh.localGrid() );
        const auto faces = faceViews( rest );
        for ( int d = 0; d < 3; ++d )
            Kokkos::deep_copy( faces[d], Scalar( 0 ) );
        const PhaseProperties viscous{ 10, 1, 10, 0, 0 };
        REQUIRE( stableStep( mesh, rest, viscous, 0.4, 1, &flux ) ==
                 Catch::Approx( 1. / ( 16 * 16 * 12 ) ) );
    }
    std::vector<Cabana::Grid::RefineFlag> flags(
        mesh.numLocalBlocks(), Cabana::Grid::RefineFlag::Keep );
    if ( mesh.globalGrid()->localBeginGid() == 0 && !flags.empty() )
        flags[0] = Cabana::Grid::RefineFlag::Refine;
    mesh.adapt( flags, 0 );
    Faces<1> velocity( mesh.localGrid() );
    const auto w = faceViews( velocity );
    PhaseProperties properties{ 10, 1, 0, 0, 0 };
    for ( int d = 0; d < 3; ++d )
        Kokkos::deep_copy( w[d], Scalar( 0 ) );
    const Scalar h = 1. / 32;
    const Scalar cfl = 0.4;
    REQUIRE( stableStep( mesh, velocity, properties, cfl, 2 ) == 2 );
    Kokkos::deep_copy( w[0], Scalar( 2 ) );
    Kokkos::deep_copy( w[1], Scalar( -1 ) );
    Kokkos::deep_copy( w[2], Scalar( 0.5 ) );
    const Scalar transport = cfl * h / 3.5;
    REQUIRE( stableStep( mesh, velocity, properties, cfl, 2 ) ==
             Catch::Approx( transport ) );
    REQUIRE( stableStep( mesh, velocity, properties, cfl, transport / 2 ) ==
             transport / 2 );
    properties.sigma = 100;
    const Scalar capillary =
        0.5 *
        std::sqrt( 11 * h * h * h / ( 2 * physics::pi * properties.sigma ) );
    REQUIRE( stableStep( mesh, velocity, properties, cfl, 2 ) ==
             Catch::Approx( capillary ) );
}

//---------------------------------------------------------------------------//
TEST_CASE( "Fine ghosts split a mixed parent PLIC up to block and wall corners",
           "[vof][advection][amr][mpi]" )
{
    Mesh mesh( MPI_COMM_WORLD, { 0, 0, 0 }, { 1, 1, 1 }, { 16, 16, 16 },
               { false, false, false }, 4, 1, { 8, 8, 8 } );
    advection_test::refineRightHalf( mesh );
    const PhaseProperties properties{ 10000, 1, 0, 0, 0 };
    MixtureState state( "plane", mesh.localGrid() );
    const auto q = Kokkos::create_mirror_view( state.view() );
    const auto h = Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace{},
                                                        mesh.blockCellSizes() );
    const auto low = Kokkos::create_mirror_view_and_copy(
        Kokkos::HostSpace{}, mesh.blockLowCorners() );
    const int g = mesh.haloWidth();
    const auto n = mesh.blockCells();
    Kokkos::deep_copy( q, std::numeric_limits<Scalar>::quiet_NaN() );
    // The final coarse cell has C = 3/4. Its two x halves have C = 1
    // and C = 1/2. Tangential symmetry walls leave the x velocity intact.
    const Scalar cut = 0.5 - 0.25 / 16;
    advection_test::cells( mesh,
                           [&]( int b, int i, int j, int k, Vector x )
                           {
                               const Scalar c = std::clamp(
                                   0.5 + ( cut - x[0] ) / h( b, 0 ), 0., 1. );
                               q( b, i, j, k, 0 ) = c;
                               q( b, i, j, k, 1 ) = properties.density( c );
                               q( b, i, j, k, 2 ) = q( b, i, j, k, 3 ) = 0;
                           } );
    Kokkos::deep_copy( state.view(), q );
    fillBoundary( state, mesh, true, PhaseTransfer{ properties } );
    Kokkos::deep_copy( q, state.view() );
    int count = 0;
    Scalar error = 0;
    for ( int b = 0; b < mesh.numLocalBlocks(); ++b )
        if ( low( b, 0 ) == 0.5 )
            for ( int i = g - 2; i < g; ++i )
                for ( int j = 0; j < n[1] + 2 * g; ++j )
                    for ( int k = 0; k < n[2] + 2 * g; ++k )
                    {
                        const Scalar exact = i == g - 2 ? 1 : 0.5;
                        const Scalar c = q( b, i, j, k, 0 );
                        const Scalar u =
                            q( b, i, j, k, 1 ) / properties.density( exact );
                        if ( !std::isfinite( c + u ) )
                            error = 1;
                        error = std::max( { error, std::abs( c - exact ),
                                            std::abs( u - 1 ) } );
                        ++count;
                    }
    MPI_Allreduce( MPI_IN_PLACE, &count, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD );
    MPI_Allreduce( MPI_IN_PLACE, &error, 1, MPI_DOUBLE, MPI_MAX,
                   MPI_COMM_WORLD );
    REQUIRE( count == 16 * 2 * ( n[1] + 2 * g ) * ( n[2] + 2 * g ) );
    REQUIRE( error < 1.e-13 );
}

//---------------------------------------------------------------------------//
TEST_CASE( "A split VOF sweep refluxes only its own face direction",
           "[vof][advection][amr][mpi]" )
{
    Mesh mesh( MPI_COMM_WORLD, { 0, 0, 0 }, { 1, 1, 1 }, { 16, 16, 16 },
               { true, true, true }, 4, 1, { 8, 8, 8 } );
    advection_test::refineRightHalf( mesh );
    const auto& grid = *mesh.globalGrid();
    const int g = mesh.haloWidth();
    const auto n = mesh.blockCells();
    Faces<4> flux( mesh.localGrid() );
    const auto x = flux.flux<0>().view();
    const auto values = Kokkos::create_mirror_view( x );
    Kokkos::deep_copy( values, Scalar( -1 ) );
    for ( int b = 0; b < mesh.numLocalBlocks(); ++b )
        if ( grid.localLeaf( b ).level == 1 )
            for ( int j = g; j < g + n[1]; ++j )
                for ( int k = g; k < g + n[2]; ++k )
                    values( b, g, j, k, 0 ) = ( j - g ) % 2 ? 2 : 4;
    Kokkos::deep_copy( x, values );

    // At x = 1/2 the fine values average to three. A transverse sweep
    // must leave the old coarse value untouched, including across ranks.
    for ( int axis : { 1, 0 } )
    {
        flux.synchronize( {}, axis );
        Kokkos::deep_copy( values, x );
        int matches = 0;
        for ( int b = 0; b < mesh.numLocalBlocks(); ++b )
            if ( grid.localLeaf( b ).level == 0 )
                for ( int j = g; j < g + n[1]; ++j )
                    for ( int k = g; k < g + n[2]; ++k )
                        matches += values( b, g + n[0], j, k, 0 ) ==
                                   ( axis == 1 ? -1 : 3 );
        MPI_Allreduce( MPI_IN_PLACE, &matches, 1, MPI_INT, MPI_SUM,
                       MPI_COMM_WORLD );
        REQUIRE( matches == 16 * 16 );
    }
}

//---------------------------------------------------------------------------//
TEST_CASE( "An oblique liquid sheet crosses mixed coarse-fine faces in both "
           "directions",
           "[vof][advection][amr][mpi]" )
{
    Mesh mesh( MPI_COMM_WORLD, { 0, 0, 0 }, { 1, 1, 1 }, { 16, 16, 16 },
               { true, true, true }, 4, 1, { 8, 8, 8 } );
    advection_test::refineRightHalf( mesh );
    const PhaseProperties properties{ 10000, 1, 0, 0, 0 };
    MixtureState state( "sheet", mesh.localGrid() ),
        old( "old", mesh.localGrid() );
    Faces<4> flux( mesh.localGrid() );
    Faces<1> velocity( mesh.localGrid() );
    const auto w = faceViews( velocity );
    const auto q = Kokkos::create_mirror_view( state.view() );
    const auto h = Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace{},
                                                        mesh.blockCellSizes() );
    constexpr int steps = 12;
    constexpr Scalar width = 0.36;
    // The two faces of the periodic sheet cannot intersect the same cell.
    // Opposite normals give equal volumes in the centred cube.
    const auto sheet = []( Vector x, Scalar dx )
    {
        const Scalar z = x[0] + x[1] + x[2] - 0.37;
        const Scalar distance = std::abs( z - std::round( z ) );
        const Plane plane{ { 1, 1, 1 }, ( 0.5 * width - distance ) / dx };
        return fraction( plane, { -0.5, -0.5, -0.5 }, { 0.5, 0.5, 0.5 } );
    };
    for ( Scalar sign : { 1., -1. } )
    {
        const Vector u{ sign, -0.5 * sign, 0.25 * sign };
        for ( int d = 0; d < 3; ++d )
            Kokkos::deep_copy( w[d], u[d] );
        advection_test::cells( mesh,
                               [&]( int b, int i, int j, int k, Vector x )
                               {
                                   const Scalar c = sheet( x, h( b, 0 ) );
                                   q( b, i, j, k, 0 ) = c;
                                   for ( int d = 0; d < 3; ++d )
                                       q( b, i, j, k, d + 1 ) =
                                           properties.density( c ) * u[d];
                               } );
        Kokkos::deep_copy( state.view(), q );
        const Scalar dt =
            stableStep( mesh, velocity, properties, 0.4, 1, &flux );
        REQUIRE( dt == Catch::Approx( 0.4 / ( 32 * 1.75 ) ) );
        for ( int step = 0; step < steps; ++step )
            advect( state, old, flux, velocity, mesh, properties, dt, step,
                    true );

        Kokkos::deep_copy( q, state.view() );
        Scalar integral[5]{}; // Liquid volume, momenta and shape error.
        Scalar error[2]{};    // Bounds and velocity.
        advection_test::cells(
            mesh,
            [&]( int b, int i, int j, int k, Vector x )
            {
                const Scalar dx = h( b, 0 );
                const Scalar dv = dx * dx * dx;
                const Scalar c = q( b, i, j, k, 0 );
                integral[0] += c * dv;
                error[0] = std::max( { error[0], -c, c - 1 } );
                for ( int d = 0; d < 3; ++d )
                {
                    const Scalar m = q( b, i, j, k, d + 1 );
                    integral[d + 1] += m * dv;
                    error[1] = std::max(
                        error[1],
                        std::abs( m / properties.density( c ) - u[d] ) );
                    x[d] -= steps * dt * u[d];
                }
                integral[4] += std::abs( c - sheet( x, dx ) ) * dv;
            } );
        MPI_Allreduce( MPI_IN_PLACE, integral, 5, MPI_DOUBLE, MPI_SUM,
                       MPI_COMM_WORLD );
        MPI_Allreduce( MPI_IN_PLACE, error, 2, MPI_DOUBLE, MPI_MAX,
                       MPI_COMM_WORLD );
        REQUIRE( integral[0] == Catch::Approx( width ).epsilon( 1.e-11 ) );
        for ( int d = 0; d < 3; ++d )
            REQUIRE( integral[d + 1] ==
                     Catch::Approx( properties.density( width ) * u[d] )
                         .epsilon( 1.e-11 ) );
        REQUIRE( integral[4] < 0.04 );
        REQUIRE( error[0] == 0 );
        REQUIRE( error[1] < 1.e-8 );
    }
}

//---------------------------------------------------------------------------//
TEST_CASE( "A zero net coarse face speed still admits subface inflow",
           "[vof][advection][amr][mpi]" )
{
    Mesh mesh( MPI_COMM_WORLD, { 0, 0, 0 }, { 1, 1, 1 }, { 16, 16, 16 },
               { true, true, true }, 4, 1, { 8, 8, 8 } );
    advection_test::refineRightHalf( mesh );
    const PhaseProperties properties{ 10000, 1, 0, 0, 0 };
    Faces<4> flux( mesh.localGrid() );
    Faces<1> velocity( mesh.localGrid() );
    const auto w = faceViews( velocity );
    const auto levels = Kokkos::create_mirror_view_and_copy(
        Kokkos::HostSpace{}, mesh.blockLevels() );
    const auto x_speed = Kokkos::create_mirror_view( w[0] );
    const auto y_speed = Kokkos::create_mirror_view( w[1] );
    const int g = mesh.haloWidth();
    Kokkos::deep_copy( w[2], Scalar( 0 ) );
    advection_test::cells(
        mesh,
        [&]( int b, int i, int j, int k, Vector )
        {
            const Scalar ux = levels( b ) ? ( ( j - g ) % 2 ? 0.5 : -0.5 ) : 0;
            const Scalar uy = levels( b ) ? 0 : 1;
            x_speed( b, i, j, k, 0 ) = x_speed( b, i + 1, j, k, 0 ) = ux;
            y_speed( b, i, j, k, 0 ) = y_speed( b, i, j + 1, k, 0 ) = uy;
        } );
    Kokkos::deep_copy( w[0], x_speed );
    Kokkos::deep_copy( w[1], y_speed );
    // The coarse cell receives a full y flux plus 1/2 on half its x face.
    const Scalar dt = 0.4 / 16;
    REQUIRE( stableStep( mesh, velocity, properties, 0.4, 1 ) ==
             Catch::Approx( dt ) );
    REQUIRE( stableStep( mesh, velocity, properties, 0.4, 1, &flux ) ==
             Catch::Approx( dt / 1.25 ) );
}

} // namespace vof
} // namespace heliosk

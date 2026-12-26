//---------------------------------------------------------------------------//
/*!
  \file test_pressure_projection.cpp
  \brief Composite pressure gradients, flux continuity and capillary balance.
*/
#include <catch2/catch_test_macros.hpp>

#include "vof/pressure_projection.hpp"

namespace heliosk
{
namespace vof
{
namespace projection_test
{

Mesh octree( int cells_per_axis = 16 )
{
    Mesh mesh( MPI_COMM_WORLD, { 0, 0, 0 }, { 1, 1, 1 },
               { cells_per_axis, cells_per_axis, cells_per_axis },
               { true, true, false }, 4, 1, { 8, 8, 8 } );
    std::vector<Cabana::Grid::RefineFlag> flags(
        mesh.numLocalBlocks(), Cabana::Grid::RefineFlag::Keep );
    for ( int b = 0; b < mesh.numLocalBlocks(); ++b )
    {
        const auto& id = mesh.globalGrid()->localLeaf( b );
        if ( !id.coord[0] && !id.coord[1] && !id.coord[2] )
            flags[b] = Cabana::Grid::RefineFlag::Refine;
    }
    mesh.adapt( flags, 0 );
    return mesh;
}

template <class F>
void cells( const Mesh& mesh, F&& f )
{
    const auto dx = Kokkos::create_mirror_view_and_copy(
        Kokkos::HostSpace{}, mesh.blockCellSizes() );
    const auto low = Kokkos::create_mirror_view_and_copy(
        Kokkos::HostSpace{}, mesh.blockLowCorners() );
    const int g = mesh.haloWidth();
    for ( int b = 0; b < mesh.numLocalBlocks(); ++b )
        for ( int i = g; i < g + 8; ++i )
            for ( int j = g; j < g + 8; ++j )
                for ( int k = g; k < g + 8; ++k )
                {
                    const Scalar h = dx( b, 0 );
                    f( b, i, j, k, h, low( b, 0 ) + h * ( i - g + 0.5 ),
                       low( b, 1 ) + h * ( j - g + 0.5 ),
                       low( b, 2 ) + h * ( k - g + 0.5 ) );
                }
}

auto faceSpeeds( const Faces<1>& velocity )
{
    const auto v = faceViews( velocity );
    return std::array{
        Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace{}, v[0] ),
        Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace{}, v[1] ),
        Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace{}, v[2] ) };
}

Scalar maximum( Scalar value )
{
    MPI_Allreduce( MPI_IN_PLACE, &value, 1, MPI_DOUBLE, MPI_MAX,
                   MPI_COMM_WORLD );
    return value;
}

} // namespace projection_test

//---------------------------------------------------------------------------//
TEST_CASE( "Compact pressure neighbours preserve face order across blocks",
           "[vof][projection]" )
{
    PressureProjection::Stencil stencil;
    stencil.axis_bits = 3;
    stencil.neighbor = PressureProjection::Neighbors( "boundary", 3 * 64 );
    auto boundary = Kokkos::create_mirror_view( stencil.neighbor );
    for ( int slot = 0; slot < 3 * 64; ++slot )
        for ( int f = 0; f < 6; ++f )
            boundary( slot, f ) = -( 6 * slot + f + 1 );
    Kokkos::deep_copy( stencil.neighbor, boundary );

    int errors = 0;
    Kokkos::parallel_reduce(
        "checkPressureNeighbors", 3 * 512,
        KOKKOS_LAMBDA( const int cell, int& count ) {
            const int block = cell / 512;
            const int x = cell / 64 % 8, y = cell / 8 % 8, z = cell % 8;
            const int coord[] = { x, y, z };
            const int plane[] = { y * 8 + z, x * 8 + z, x * 8 + y };
            const int stride[] = { 64, 8, 1 };
            for ( int face = 0; face < 6; ++face )
            {
                const int axis = face / 2, sign = face % 2 ? 1 : -1;
                const int slot = block * 64 + plane[axis];
                const int expected = coord[axis] == ( sign > 0 ? 7 : 0 )
                                         ? -( 6 * slot + face + 1 )
                                         : cell + 1 + sign * stride[axis];
                count += stencil.adjacent( cell, face ) != expected;
            }
        },
        errors );
    REQUIRE( errors == 0 );
}

//---------------------------------------------------------------------------//
TEST_CASE( "Composite projection conserves normal flux across periodic, "
           "coarse-fine and MPI boundaries",
           "[vof][projection][mpi]" )
{
    const auto mesh = projection_test::octree();
    REQUIRE( mesh.numGlobalBlocks() == 15 );
    PhaseProperties properties{};
    properties.sigma = 0;
    properties.rho_gas = 1;
    properties.rho_liquid = 10000;
    MixtureState state( "tentative", mesh.localGrid() );
    Cells<1> p( "pressure", mesh.localGrid() ),
        curvature( "curvature", mesh.localGrid() );
    Kokkos::deep_copy( p.view(), Scalar( 0 ) );
    Faces<1> speeds( mesh.localGrid() );
    const auto q = Kokkos::create_mirror_view( state.view() );
    projection_test::cells(
        mesh,
        [&]( int b, int i, int j, int k, Scalar, Scalar x, Scalar y, Scalar z )
        {
            const Scalar c = x + y + z < 1.1 ? 1 : 0;
            const Scalar rho = properties.density( c );
            q( b, i, j, k, 0 ) = c;
            q( b, i, j, k, 1 ) = rho * x * z;
            q( b, i, j, k, 2 ) = rho * ( 0.4 - y );
            q( b, i, j, k, 3 ) = rho * ( x + z );
        } );

    Kokkos::deep_copy( state.view(), q );
    PressureProjection solve( mesh );
    constexpr Scalar dt = 0.005, tol = 1.e-10;
    REQUIRE_THROWS_AS(
        solve.project( state, p, curvature, speeds, properties, dt, tol, 0 ),
        std::runtime_error );
    // Reuse the same projection with a different time step and iteration cap.
    REQUIRE_THROWS_AS( solve.project( state, p, curvature, speeds, properties,
                                      2 * dt, 0.1 * tol, 1 ),
                       std::runtime_error );
    const int it =
        solve.project( state, p, curvature, speeds, properties, dt, tol, 700 );
    REQUIRE( it > 0 );
    auto u = projection_test::faceSpeeds( speeds );
    Scalar residual = 0, wall = 0;
    projection_test::cells(
        mesh,
        [&]( int b, int i, int j, int k, Scalar h, Scalar, Scalar, Scalar z )
        {
            const Scalar div =
                ( u[0]( b, i + 1, j, k, 0 ) - u[0]( b, i, j, k, 0 ) +
                  u[1]( b, i, j + 1, k, 0 ) - u[1]( b, i, j, k, 0 ) +
                  u[2]( b, i, j, k + 1, 0 ) - u[2]( b, i, j, k, 0 ) ) /
                h;
            residual = std::max( residual, std::abs( dt * div ) );
            if ( z == h / 2 )
                wall = std::max( wall, std::abs( u[2]( b, i, j, k, 0 ) ) );
            if ( z == 1 - h / 2 )
                wall = std::max( wall, std::abs( u[2]( b, i, j, k + 1, 0 ) ) );
        } );
    REQUIRE( projection_test::maximum( residual ) <= tol * 1.001 );
    REQUIRE( projection_test::maximum( wall ) == 0 );
    speeds.synchronize();
    u = projection_test::faceSpeeds( speeds );
    Scalar mismatch = 0;
    projection_test::cells(
        mesh,
        [&]( int b, int i, int j, int k, Scalar h, Scalar, Scalar, Scalar )
        {
            const Scalar div =
                ( u[0]( b, i + 1, j, k, 0 ) - u[0]( b, i, j, k, 0 ) +
                  u[1]( b, i, j + 1, k, 0 ) - u[1]( b, i, j, k, 0 ) +
                  u[2]( b, i, j, k + 1, 0 ) - u[2]( b, i, j, k, 0 ) ) /
                h;
            mismatch = std::max( mismatch, std::abs( dt * div ) );
        } );
    REQUIRE( projection_test::maximum( mismatch ) <= tol * 1.001 );
}

//---------------------------------------------------------------------------//
TEST_CASE(
    "Constant curvature balances the pressure jump on a moving octree drop",
    "[vof][projection][mpi]" )
{
    const auto mesh = projection_test::octree();
    PhaseProperties properties{};
    properties.rho_gas = 1;
    properties.rho_liquid = 1000;
    properties.sigma = 0.5;
    MixtureState state( "translating", mesh.localGrid() );
    Cells<1> pressure( "pressure", mesh.localGrid() ),
        curvature( "curvature", mesh.localGrid() );
    Faces<1> speeds( mesh.localGrid() );
    const auto q = Kokkos::create_mirror_view( state.view() );
    const auto p = Kokkos::create_mirror_view( pressure.view() );
    const auto kap = Kokkos::create_mirror_view( curvature.view() );
    constexpr Scalar dt = 0.01, kappa = 8;
    const Scalar translation[3] = { 0.125, -0.25, 0 };
    Scalar sums[2]{};
    projection_test::cells(
        mesh,
        [&]( int b, int i, int j, int k, Scalar h, Scalar x, Scalar y,
             Scalar z )
        {
            x -= 0.5;
            y -= 0.5;
            z -= 0.5;
            // Manufactured C crosses each refinement boundary without a
            // pure-liquid to pure-gas jump. Curvature is supplied only in cuts.
            const Scalar r = std::sqrt( x * x + y * y + z * z );
            const Scalar c = std::clamp( 0.5 + ( 0.25 - r ) / 0.12, 0., 1. );
            sums[0] += c * h * h * h;
            sums[1] += h * h * h;
            q( b, i, j, k, 0 ) = c;
            // An odd-even pressure mode must not survive the projection.
            p( b, i, j, k, 0 ) = ( i + j + k ) % 2 ? 1 : -1;
            kap( b, i, j, k, 0 ) = c > 0 && c < 1 ? kappa : 0;
            for ( int d = 0; d < 3; ++d )
                q( b, i, j, k, d + 1 ) =
                    properties.density( c ) * translation[d];
        } );
    Kokkos::deep_copy( state.view(), q );
    Kokkos::deep_copy( pressure.view(), p );
    Kokkos::deep_copy( curvature.view(), kap );
    MPI_Allreduce( MPI_IN_PLACE, sums, 2, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD );
    PressureProjection solve( mesh );
    solve.project( state, pressure, curvature, speeds, properties, dt, 1.e-13,
                   700 );
    auto u = projection_test::faceSpeeds( speeds );
    Kokkos::deep_copy( q, state.view() );
    Kokkos::deep_copy( p, pressure.view() );
    Scalar motion = 0, pressure_error = 0;
    projection_test::cells(
        mesh,
        [&]( int b, int i, int j, int k, Scalar, Scalar, Scalar, Scalar )
        {
            const Scalar c = q( b, i, j, k, 0 );
            const Scalar exact =
                kappa * properties.sigma * ( c - sums[0] / sums[1] );
            pressure_error = std::max( pressure_error,
                                       std::abs( p( b, i, j, k, 0 ) - exact ) );
            for ( int d = 0; d < 3; ++d )
            {
                const Scalar v =
                    q( b, i, j, k, d + 1 ) / properties.density( c );
                motion = std::max( motion, std::abs( v - translation[d] ) );
                motion = std::max( motion, std::abs( u[d]( b, i, j, k, 0 ) -
                                                     translation[d] ) );
            }
        } );
    REQUIRE( projection_test::maximum( motion ) < 1.e-9 );
    REQUIRE( projection_test::maximum( pressure_error ) < 1.e-6 );
}

//---------------------------------------------------------------------------//
TEST_CASE(
    "A resolved cut takes precedence over a trace, including zero curvature",
    "[vof][projection]" )
{
    REQUIRE( faceCurvature( 1.e-15, 0.4, -300, 0 ) == 0 );
    REQUIRE( faceCurvature( 0.6, 1 - 1.e-15, 3, 400 ) == 3 );
    REQUIRE( faceCurvature( 0.25, 0.75, 0, 4 ) == 2 );
    REQUIRE( faceCurvature( 1, 0, 3, 5 ) == 4 );
    REQUIRE( faceCurvature( 0, 1.e-15, 0, 3 ) == 3 );
}

//---------------------------------------------------------------------------//
TEST_CASE( "Constant capillary jump balances across a sharp coarse-fine face",
           "[vof][projection][mpi]" )
{
    const auto mesh = projection_test::octree();
    const PhaseProperties properties{ 10000, 1, 0, 0, 0.54 };
    MixtureState state( "aligned", mesh.localGrid() );
    Cells<1> pressure( "pressure", mesh.localGrid() ),
        kappa( "curvature", mesh.localGrid() );
    Faces<1> velocity( mesh.localGrid() );
    const auto q = Kokkos::create_mirror_view( state.view() );
    Kokkos::deep_copy( q, Scalar( 0 ) );
    Kokkos::deep_copy( pressure.view(), Scalar( 0 ) );
    Kokkos::deep_copy( kappa.view(), Scalar( 6 ) );
    projection_test::cells( mesh, [&]( int b, int i, int j, int k, Scalar,
                                       Scalar, Scalar, Scalar z )
                            { q( b, i, j, k, 0 ) = z < 0.5; } );
    Kokkos::deep_copy( state.view(), q );
    PressureProjection projection( mesh );
    projection.project( state, pressure, kappa, velocity, properties, 0.01,
                        1.e-13, 700 );
    Scalar error = 0, motion = 0;
    const auto w = projection_test::faceSpeeds( velocity );
    const auto p = Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace{},
                                                        pressure.view() );
    projection_test::cells(
        mesh,
        [&]( int b, int i, int j, int k, Scalar, Scalar, Scalar, Scalar z )
        {
            const Scalar exact = ( z < 0.5 ? 3 : -3 ) * properties.sigma;
            error = std::max( error, std::abs( p( b, i, j, k, 0 ) - exact ) );
            for ( int d = 0; d < 3; ++d )
                motion = std::max( motion, std::abs( w[d]( b, i, j, k, 0 ) ) );
        } );
    REQUIRE( projection_test::maximum( error ) < 1.e-6 );
    REQUIRE( projection_test::maximum( motion ) < 1.e-9 );
}

//---------------------------------------------------------------------------//
TEST_CASE( "Multilevel projection updates the density jump on a fixed octree",
           "[vof][projection][mlmg][mpi]" )
{
    // Odd base block count along each axis exercises cross-block aggregation.
    const auto mesh = projection_test::octree( 24 );
    linear::MultigridOptions options;
    options.enabled = true;
    SECTION( "Smoothed prolongation with graph replay" )
    {
        options.prolongation = linear::Prolongation::Smoothed;
    }
    SECTION( "Constant prolongation with Chebyshev relaxation" )
    {
        options.prolongation = linear::Prolongation::Constant;
        options.smoother = linear::Relaxation::Chebyshev;
        options.sweeps = 2;
        options.cuda_graph = false;
    }

    PressureProjection reference( mesh ), multilevel( mesh, options );
    MixtureState state( "translating", mesh.localGrid() );
    Cells<1> pressure( "pressure", mesh.localGrid() ),
        expected( "reference_pressure", mesh.localGrid() ),
        curvature( "curvature", mesh.localGrid() );
    Faces<1> speed( mesh.localGrid() ), reference_speed( mesh.localGrid() );
    Kokkos::deep_copy( pressure.view(), Scalar( 0 ) );
    Kokkos::deep_copy( expected.view(), Scalar( 0 ) );
    Kokkos::deep_copy( curvature.view(), Scalar( 6 ) );
    constexpr PhaseProperties phase{ 10000, 1, 0, 0, 0.54 };
    constexpr Scalar tolerance = 1.e-12;
    const auto q = Kokkos::create_mirror( state.view() );

    // Move the jump from the 2:1 interface to a periodic slab. Keep the
    // previous pressure guess, change dt and reuse the same hierarchy.
    for ( int step = 0; step < 2; ++step )
    {
        const Scalar dt = step ? 0.005 : 0.01;
        const Scalar fraction = step ? 0.25 : 1. / 3;
        projection_test::cells( mesh,
                                [&]( int b, int i, int j, int k, Scalar,
                                     Scalar x, Scalar, Scalar z )
                                {
                                    const Scalar c =
                                        ( step ? x : z ) < fraction;
                                    q( b, i, j, k, 0 ) = c;
                                    q( b, i, j, k, 1 ) = 0;
                                    q( b, i, j, k, 2 ) =
                                        0.25 * phase.density( c );
                                    q( b, i, j, k, 3 ) = 0;
                                } );
        Kokkos::deep_copy( state.view(), q );
        REQUIRE( reference.project( state, expected, curvature, reference_speed,
                                    phase, dt, tolerance, 700 ) > 0 );
        Kokkos::deep_copy( state.view(), q );
        REQUIRE( multilevel.project( state, pressure, curvature, speed, phase,
                                     dt, tolerance, 700 ) > 0 );

        speed.synchronize();
        const auto u = projection_test::faceSpeeds( speed );
        const auto p = Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace{},
                                                            pressure.view() );
        const auto base = Kokkos::create_mirror_view_and_copy(
            Kokkos::HostSpace{}, expected.view() );
        Scalar error = 0, motion = 0, defect = 0;
        projection_test::cells(
            mesh,
            [&]( int b, int i, int j, int k, Scalar h, Scalar, Scalar, Scalar )
            {
                const Scalar exact =
                    6 * phase.sigma * ( q( b, i, j, k, 0 ) - fraction );
                const Scalar value = p( b, i, j, k, 0 );
                if ( !std::isfinite( value ) ||
                     !std::isfinite( base( b, i, j, k, 0 ) ) )
                    error = std::numeric_limits<Scalar>::infinity();
                error =
                    std::max( { error, std::abs( value - exact ),
                                std::abs( value - base( b, i, j, k, 0 ) ) } );
                Scalar flux = 0;
                for ( int d = 0; d < 3; ++d )
                {
                    const Scalar lo = u[d]( b, i, j, k, 0 );
                    flux += u[d]( b, i + ( d == 0 ), j + ( d == 1 ),
                                  k + ( d == 2 ), 0 ) -
                            lo;
                    motion = std::max( motion,
                                       std::abs( lo - ( d == 1 ? 0.25 : 0 ) ) );
                }
                defect = std::isfinite( flux )
                             ? std::max( defect, std::abs( dt * flux / h ) )
                             : std::numeric_limits<Scalar>::infinity();
            } );
        REQUIRE( projection_test::maximum( error ) < 1.e-5 );
        REQUIRE( projection_test::maximum( motion ) < 1.e-9 );
        REQUIRE( projection_test::maximum( defect ) <= tolerance * 1.001 );
    }
}

} // namespace vof
} // namespace heliosk

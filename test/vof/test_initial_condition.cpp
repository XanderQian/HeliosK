/*! \file test_initial_condition.cpp
    \brief Drop geometry, harmonic pressure kicks and distributed momentum.
*/

#include <algorithm>
#include <cmath>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "vof/initial_condition.hpp"

namespace heliosk
{
namespace vof
{

//---------------------------------------------------------------------------//
TEST_CASE( "VOF integrates circular sections and hemispherical end caps",
           "[vof][initial_condition]" )
{
    using droplet::liquidPortion;
    const auto octant = liquidPortion( { 0.5, 0.5, 0.5 }, { 1, 1, 1 }, 0 );
    REQUIRE( octant.fraction ==
             Catch::Approx( physics::pi / 6 ).margin( 1e-11 ) );
    for ( int d = 0; d < 3; ++d )
        REQUIRE( octant.centroid[d] == Catch::Approx( 0.375 ).margin( 1e-11 ) );

    const auto cap = liquidPortion( { -2.5, 0, 0 }, { 1, 2, 2 }, 2 );
    REQUIRE( cap.fraction == Catch::Approx( physics::pi / 6 ).margin( 1e-11 ) );
    REQUIRE( cap.centroid[0] == Catch::Approx( -2.375 ).margin( 1e-11 ) );

    const auto cylinder = liquidPortion( { 0, 0, 0 }, { 2, 2, 2 }, 2 );
    REQUIRE( cylinder.fraction ==
             Catch::Approx( physics::pi / 4 ).margin( 1e-11 ) );
    REQUIRE( liquidPortion( { 0, 0, 0 }, { 0.1, 0.2, 0.3 }, 0 ).fraction == 1 );
    REQUIRE( liquidPortion( { 1.5, 0, 0 }, { 1, 1, 1 }, 0 ).fraction == 0 );
}

//---------------------------------------------------------------------------//
TEST_CASE( "VOF pressure impulse removes translation and matches normal speed",
           "[vof][initial_condition]" )
{
    InitialCondition initial;
    initial.propulsion = 3.25;
    initial.degree = 2;
    const droplet::Impulse impulse( initial );
    // a1 and a2 for W = 1.5 from docs/ins_vof/impulse.py.
    const Scalar rate = initial.propulsion * 0.3339509027 / 0.3537036574;
    auto u = impulse.velocity( { 0.2, -0.5, 0.1 }, false );
    REQUIRE( u[0] == Catch::Approx( 0.2 * rate ).epsilon( 1e-8 ) );
    REQUIRE( u[1] == Catch::Approx( -0.5 * rate ).epsilon( 1e-8 ) );
    REQUIRE( u[2] == Catch::Approx( -0.2 * rate ).epsilon( 1e-8 ) );
    auto far = impulse.velocity( { 2, 0, 0 }, true );
    REQUIRE( far[0] == Catch::Approx( rate / 16 ).epsilon( 1e-8 ) );

    initial.degree = 32;
    initial.mode = 3;
    initial.perturbation = 0.05;
    const droplet::Impulse asymmetric( initial );
    const droplet::Point p{ 0.36, -0.48, 0.8 };
    const auto inner = asymmetric.velocity( p, false );
    const auto outer = asymmetric.velocity( p, true );
    const auto trace = asymmetric.velocity( p, true, 0.1 );
    Scalar difference = 0;
    for ( int d = 0; d < 3; ++d )
    {
        difference += p[d] * ( inner[d] - outer[d] );
        REQUIRE( trace[d] == Catch::Approx( inner[d] ).margin( 1e-11 ) );
        REQUIRE( asymmetric.velocity( { 0, 0, 0 }, false )[d] == 0 );
    }
    REQUIRE( std::abs( difference ) < 1e-11 );
}

//---------------------------------------------------------------------------//
TEST_CASE( "VOF azimuthal kick is a regular solid harmonic",
           "[vof][initial_condition]" )
{
    InitialCondition initial;
    initial.propulsion = 5;
    initial.width = physics::pi;
    initial.mode = 2;
    initial.perturbation = 0.1;
    initial.degree = 3;
    // f = (1-z)/2. The perturbation potential is proportional to
    // (x^2-y^2)(1-z), already harmonic throughout the sphere.
    const droplet::Impulse impulse( initial );
    const auto u = impulse.velocity( { 0.4, 0.3, -0.5 }, false );
    REQUIRE( u[0] == Catch::Approx( -0.6 ).margin( 1e-10 ) );
    REQUIRE( u[1] == Catch::Approx( 0.45 ).margin( 1e-10 ) );
    REQUIRE( u[2] == Catch::Approx( 0.035 ).margin( 1e-10 ) );
    initial.mode = 1;
    REQUIRE_THROWS_AS( droplet::Impulse{ initial }, std::invalid_argument );
    initial.perturbation = 0;
    initial.width = 0;
    REQUIRE_THROWS_AS( droplet::Impulse{ initial }, std::invalid_argument );
}

//---------------------------------------------------------------------------//
//! The six axis points and eight cube corners integrate polynomials through
//! degree five on the sphere. This suffices for all quadrupole projections.
template <class Pressure>
void sampleQuadrupole( droplet::SurfaceImpulse& impulse, Pressure pressure )
{
    for ( int d = 0; d < 3; ++d )
        for ( Scalar sign : { -1., 1. } )
        {
            droplet::Point n{};
            n[d] = sign;
            impulse.add( n, pressure( n ) * 4 * physics::pi / 15 );
        }
    const Scalar a = 1 / std::sqrt( 3. );
    for ( Scalar x : { -a, a } )
        for ( Scalar y : { -a, a } )
            for ( Scalar z : { -a, a } )
            {
                const droplet::Point n{ x, y, z };
                impulse.add( n, pressure( n ) * 3 * physics::pi / 10 );
            }
}

//---------------------------------------------------------------------------//
TEST_CASE( "Uniform and dipolar pressure impart no drop-frame deformation",
           "[vof][initial_condition][surface_impulse]" )
{
    const droplet::Point n{ 0.36, -0.48, 0.8 };
    const droplet::SurfaceImpulse absent;
    REQUIRE( absent.empty() );
    REQUIRE( absent.value( n ) == 0 );
    for ( Scalar a : { 0., 1. } )
    {
        droplet::SurfaceImpulse impulse( 2, 0.25, 8 );
        auto profile = [=]( droplet::Point p )
        { return 5 + a * ( p[0] - 2 * p[1] + 3 * p[2] ); };
        sampleQuadrupole( impulse, profile );
        REQUIRE( impulse.value( n ) ==
                 Catch::Approx( profile( n ) ).margin( 1.e-12 ) );
        const droplet::Point expected{ -a / 2, a, -1.5 * a };
        for ( int d = 0; d < 3; ++d )
        {
            REQUIRE( impulse.translation()[d] ==
                     Catch::Approx( expected[d] ).margin( 1.e-12 ) );
            REQUIRE( std::abs( impulse.velocity( n, false )[d] ) < 1.e-12 );
            REQUIRE( std::abs( impulse.velocity( n, true )[d] ) < 1.e-12 );
        }
    }
    REQUIRE_THROWS_AS( droplet::SurfaceImpulse( 33, 1, 1 ),
                       std::invalid_argument );
    droplet::SurfaceImpulse impulse( 2, 1, 1 );
    REQUIRE_THROWS_AS( impulse.add( { 0, 0, 0 }, 1 ), std::invalid_argument );
}

//---------------------------------------------------------------------------//
TEST_CASE( "A tilted spherical quadrupole matches its Cartesian gradient",
           "[vof][initial_condition][surface_impulse]" )
{
    const droplet::Point axis{ 0.36, -0.48, 0.8 };
    auto dot = [&]( droplet::Point p )
    { return axis[0] * p[0] + axis[1] * p[1] + axis[2] * p[2]; };
    droplet::SurfaceImpulse impulse( 2, 0.5, 4 );
    sampleQuadrupole( impulse, [&]( droplet::Point p )
                      { return 3 * dot( p ) * dot( p ) - 1; } );
    const droplet::Point x{ 0.25, -0.1, 0.5 };
    const droplet::Point n{ 0, 0, 1 };
    const auto properties = impulse.velocity( x, false );
    const auto trace = impulse.velocity( n, true, 0.1 );
    for ( int d = 0; d < 3; ++d )
    {
        REQUIRE(
            properties[d] ==
            Catch::Approx( x[d] - 3 * dot( x ) * axis[d] ).margin( 1.e-12 ) );
        REQUIRE(
            trace[d] ==
            Catch::Approx( n[d] - 3 * dot( n ) * axis[d] ).margin( 1.e-12 ) );
        REQUIRE( impulse.velocity( { 0, 0, 0 }, false )[d] == 0 );
    }
    const auto gas = impulse.velocity( { 0, 0, 2 }, true );
    REQUIRE( gas[2] == Catch::Approx( trace[2] / 16 ).margin( 1.e-12 ) );
}

//---------------------------------------------------------------------------//
TEST_CASE( "The spherical addition theorem holds for every angular order",
           "[vof][initial_condition][surface_impulse]" )
{
    constexpr int degree = droplet::SurfaceImpulse::max_degree;
    droplet::SurfaceImpulse impulse( degree, 1, 1 );
    const droplet::Point n{ 0.48, 0.8, -0.36 };
    impulse.add( n, 4 * physics::pi );
    // A point load of weight 4 pi has degree-l term (2l+1) P_l(n.x)
    // on the unit sphere. Its gradient at n is radial, even off axis.
    REQUIRE(
        impulse.value( n ) ==
        Catch::Approx( ( degree + 1 ) * ( degree + 1 ) ).epsilon( 1.e-11 ) );
    Scalar radial = 0;
    for ( int l = 2; l <= degree; ++l )
        radial -= l * ( 2 * l + 1 );
    const auto u = impulse.velocity( n, false );
    for ( int d = 0; d < 3; ++d )
        REQUIRE( u[d] == Catch::Approx( radial * n[d] ).epsilon( 1.e-11 ) );
}

//---------------------------------------------------------------------------//
TEST_CASE( "A supplied impulse replaces the prescribed kick across MPI blocks",
           "[vof][initial_condition][surface_impulse][mpi]" )
{
    Mesh mesh( MPI_COMM_WORLD, { -2, -2, -2 }, { 2, 2, 2 }, { 16, 16, 16 },
               { false, false, false }, 2, 0, { 8, 8, 8 } );
    MixtureState state( "laser_drop", mesh.localGrid() );
    const PhaseProperties properties{ 4, 1, 0, 0, 0 };
    InitialCondition initial;
    initial.propulsion = 3;
    initial.velocity = { 0, 0, 2 };
    initial.radius = 1;
    droplet::SurfaceImpulse impulse( 2, initial.radius, properties.rho_liquid );
    sampleQuadrupole( impulse,
                      []( droplet::Point p ) { return 3 + 4 * p[0] * p[1]; } );
    initialize( state, mesh, properties, initial, impulse );
    const auto q = Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace{},
                                                        state.view() );
    const auto low = Kokkos::create_mirror_view_and_copy(
        Kokkos::HostSpace{}, mesh.blockLowCorners() );
    const auto dx = Kokkos::create_mirror_view_and_copy(
        Kokkos::HostSpace{}, mesh.blockCellSizes() );
    const int g = mesh.haloWidth();
    int count = 0;
    Scalar error = 0;
    for ( int b = 0; b < mesh.numLocalBlocks(); ++b )
        for ( int i = g; i < g + 8; ++i )
            for ( int j = g; j < g + 8; ++j )
                for ( int k = g; k < g + 8; ++k )
                {
                    if ( q( b, i, j, k, 0 ) != 1 )
                        continue;
                    const Scalar x = low( b, 0 ) + ( i - g + 0.5 ) * dx( b, 0 );
                    const Scalar y = low( b, 1 ) + ( j - g + 0.5 ) * dx( b, 1 );
                    const droplet::Point exact{ -y, -x, 2 };
                    for ( int d = 0; d < 3; ++d )
                        error =
                            std::max( error, std::abs( q( b, i, j, k, d + 1 ) -
                                                       properties.rho_liquid *
                                                           exact[d] ) );
                    ++count;
                }
    MPI_Allreduce( MPI_IN_PLACE, &count, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD );
    MPI_Allreduce( MPI_IN_PLACE, &error, 1, MPI_DOUBLE, MPI_MAX,
                   MPI_COMM_WORLD );
    REQUIRE( count > 0 );
    REQUIRE( error < 1.e-11 );
}

//---------------------------------------------------------------------------//
TEST_CASE( "VOF initialization conserves off-centre drop volume across blocks",
           "[vof][initial_condition][mpi]" )
{
    Mesh mesh( MPI_COMM_WORLD, { -2, -2, -2 }, { 2, 2, 2 }, { 16, 16, 16 },
               { false, false, false }, 2, 0, { 8, 8, 8 } );
    MixtureState state( "drop", mesh.localGrid() );
    PhaseProperties properties{};
    properties.rho_liquid = 7000;
    properties.rho_gas = 0.7;
    InitialCondition initial;
    initial.center = { 0.13, -0.045, 0.091 };
    initial.radius = 0.76;
    initial.velocity = { 2, -3, 4 };
    for ( Scalar length : { 0., 1.4 } )
    {
        initial.length = length;
        initialize( state, mesh, properties, initial );
        const auto values = Kokkos::create_mirror_view_and_copy(
            Kokkos::HostSpace(), state.view() );
        const auto own = mesh.localGrid()->indexSpace(
            Cabana::Grid::Own(), Cabana::Grid::Cell(), Cabana::Grid::Local() );
        Scalar volume = 0;
        Scalar error = 0;
        for ( int b = 0; b < mesh.numLocalBlocks(); ++b )
            for ( int i = own.min( 1 ); i < own.max( 1 ); ++i )
                for ( int j = own.min( 2 ); j < own.max( 2 ); ++j )
                    for ( int k = own.min( 3 ); k < own.max( 3 ); ++k )
                    {
                        const Scalar c = values( b, i, j, k, 0 );
                        volume += c / 64;
                        for ( int d = 0; d < 3; ++d )
                            error += std::abs( values( b, i, j, k, d + 1 ) -
                                               properties.density( c ) *
                                                   initial.velocity[d] );
                    }
        MPI_Allreduce( MPI_IN_PLACE, &volume, 1, MPI_DOUBLE, MPI_SUM,
                       MPI_COMM_WORLD );
        MPI_Allreduce( MPI_IN_PLACE, &error, 1, MPI_DOUBLE, MPI_SUM,
                       MPI_COMM_WORLD );
        const Scalar r = initial.radius;
        REQUIRE( volume ==
                 Catch::Approx( physics::pi * r * r * ( 4 * r / 3 + length ) )
                     .epsilon( 1e-8 ) );
        REQUIRE( error < 1e-7 );
    }
    initial.length = 0;
    initial.waves = 1;
    REQUIRE_THROWS_AS( initialize( state, mesh, properties, initial ),
                       std::invalid_argument );
}

//---------------------------------------------------------------------------//
TEST_CASE( "Rayleigh-Plateau filament volume and neck span periodic blocks",
           "[vof][initial_condition][mpi]" )
{
    constexpr Scalar length = 8;
    constexpr Scalar dx = length / 64;
    Mesh mesh( MPI_COMM_WORLD, { -4, -1, -1 }, { 4, 1, 1 }, { 64, 16, 16 },
               { true, false, false }, 2, 0, { 8, 8, 8 } );
    MixtureState state( "filament", mesh.localGrid() );
    const PhaseProperties properties{ 7000, 0.7, 0.0018, 1.e-6, 0.54 };
    InitialCondition initial;
    initial.center = { dx / 2, 0.02, -0.03 };
    initial.radius = 0.45;
    initial.waves = 2;
    initial.modulation = 0.3;
    initialize( state, mesh, properties, initial );
    const auto q = Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(),
                                                        state.view() );
    const int g = mesh.haloWidth();
    const Scalar neck = initial.center[0] + length / ( 2 * initial.waves );
    Scalar volume = 0, neck_area = 0;
    for ( int b = 0; b < mesh.numLocalBlocks(); ++b )
    {
        const auto grid = mesh.globalGrid();
        const auto low = grid->blockLowCorner( grid->localLeaf( b ) );
        for ( int i = g; i < g + 8; ++i )
        {
            const Scalar x = low[0] + ( i - g + 0.5 ) * dx;
            for ( int j = g; j < g + 8; ++j )
                for ( int k = g; k < g + 8; ++k )
                {
                    const Scalar area = q( b, i, j, k, 0 ) * dx * dx;
                    volume += area * dx;
                    if ( std::abs( x - neck ) < dx / 2 )
                        neck_area += area;
                }
        }
    }
    MPI_Allreduce( MPI_IN_PLACE, &volume, 1, MPI_DOUBLE, MPI_SUM,
                   MPI_COMM_WORLD );
    MPI_Allreduce( MPI_IN_PLACE, &neck_area, 1, MPI_DOUBLE, MPI_SUM,
                   MPI_COMM_WORLD );
    const Scalar a = initial.modulation;
    const Scalar area = physics::pi * initial.radius * initial.radius;
    const Scalar phase = physics::pi * initial.waves * dx / length;
    // The neck is sampled over one axial cell, not at a single point.
    const Scalar mean_neck =
        area * ( 1 + a * a / 2 - 2 * a * std::sin( phase ) / phase +
                 a * a * std::sin( 2 * phase ) / ( 4 * phase ) );
    REQUIRE(
        volume ==
        Catch::Approx( area * length * ( 1 + a * a / 2 ) ).epsilon( 1e-9 ) );
    REQUIRE( neck_area == Catch::Approx( mean_neck ).epsilon( 1e-9 ) );
    initial.modulation = 1;
    REQUIRE_THROWS_AS( initialize( state, mesh, properties, initial ),
                       std::invalid_argument );
    initial.modulation = 0;
    initial.length = 1;
    REQUIRE_THROWS_AS( initialize( state, mesh, properties, initial ),
                       std::invalid_argument );
    initial.length = 0;
    initial.propulsion = 1;
    REQUIRE_THROWS_AS( initialize( state, mesh, properties, initial ),
                       std::invalid_argument );
}

} // namespace vof
} // namespace heliosk

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "../test_index.hpp"
#include "boundary/boundary.hpp"
#include "boundary/boundary_set.hpp"
#include "boundary/reflective.hpp"
#include "boundary/zero_gradient.hpp"
#include "field/field.hpp"
#include "mesh/mesh.hpp"
#include "model/eos/idealgas.hpp"
#include "model/euler_model.hpp"

using heliosk::Dim;
using heliosk::Scalar;
using heliosk::boundary::mirrorHigh;
using heliosk::boundary::mirrorLow;
using heliosk::field::Field;
using heliosk::mesh::Mesh;
using heliosk::model::EulerModel;
using heliosk::model::eos::IdealGas;
using heliosk::test::blockAt3;
using heliosk::test::kmaxBlock3;
using heliosk::test::kminBlock3;
using Euler = EulerModel<IdealGas>;

TEST_CASE( "mirror index geometry", "[boundary]" )
{
    // Owned cells [2, 8) in local coordinates (halo width 2).
    // First low ghost 1 mirrors onto first owned 2, second ghost 0 onto 3.
    REQUIRE( mirrorLow( 1, 2 ) == 2 );
    REQUIRE( mirrorLow( 0, 2 ) == 3 );
    // High side: last owned is 7; first ghost 8 mirrors onto 7.
    REQUIRE( mirrorHigh( 8, 7 ) == 7 );
    REQUIRE( mirrorHigh( 9, 7 ) == 6 );
}

TEST_CASE( "reflective fill on a non-periodic boundary", "[boundary]" )
{
    std::array<double, Dim> low{};
    std::array<double, Dim> high;
    high.fill( 1.0 );
    std::array<int, Dim> ncells;
    ncells.fill( 16 );
    std::array<bool, Dim> periodic{};
    std::array<int, Dim> block_hint;
    block_hint.fill( 8 );

    Mesh<double, Dim> mesh( MPI_COMM_WORLD, low, high, ncells, periodic, 2, 0,
                            block_hint );
    Field<double, Dim, Euler::CIdx::ncons> U( "conserved", mesh.localGrid() );

    auto view = U.view();
    auto own =
        U.layout()->indexSpace( Cabana::Grid::Own(), Cabana::Grid::Local() );
    // Interior state: rho=1, rhou=(2,0,0) E=5 everywhere; initialize ghosts to
    // 0.
    {
        auto host = Kokkos::create_mirror_view( view );
        Kokkos::deep_copy( host, 0.0 );
        for ( long b = own.min( 0 ); b < own.max( 0 ); ++b )
            for ( long i = own.min( 1 ); i < own.max( 1 ); ++i )
                for ( long j = own.min( 2 ); j < own.max( 2 ); ++j )
                    for ( long k = kminBlock3( own ); k < kmaxBlock3( own );
                          ++k )
                        for ( int c = 0; c < Euler::CIdx::ncons; ++c )
                        {
                            Scalar v = 0.0;
                            if ( c == Euler::CIdx::rho )
                                v = 1.0;
                            if ( c == Euler::CIdx::rhou )
                                v = 2.0;
                            if ( c == Euler::CIdx::E )
                                v = 5.0;
                            blockAt3( host, b, i, j, k, c ) = v;
                        }
        Kokkos::deep_copy( view, host );
    }
    Kokkos::fence();

    heliosk::boundary::fillReflective<Euler>( U, 0, 0 );
    Kokkos::fence();

    // Verify ghost layers on blocks touching the low x physical boundary,
    // and verify interior blocks not touching (0, 0) are left untouched.
    const auto& ggrid = *mesh.globalGrid();
    auto host =
        Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(), view );
    for ( int b = 0; b < ggrid.numLocalLeaves(); ++b )
    {
        const long j = own.min( 2 );
        const long k = kminBlock3( own );
        const bool is_bc =
            ggrid.isPhysicalBoundary( ggrid.localLeaf( b ), 0, 0 );
        if ( is_bc )
        {
            REQUIRE( blockAt3( host, b, 1, j, k, Euler::CIdx::rhou ) ==
                     Catch::Approx( -2.0 ) );
            REQUIRE( blockAt3( host, b, 1, j, k, Euler::CIdx::rho ) ==
                     Catch::Approx( 1.0 ) );
            REQUIRE( blockAt3( host, b, 1, j, k, Euler::CIdx::E ) ==
                     Catch::Approx( 5.0 ) );
            REQUIRE( blockAt3( host, b, 0, j, k, Euler::CIdx::rhou ) ==
                     Catch::Approx( -2.0 ) );
        }
        else
        {
            REQUIRE( blockAt3( host, b, 1, j, k, Euler::CIdx::rho ) ==
                     Catch::Approx( 0.0 ) );
        }
    }

    // Zero gradient on the same face: ghosts copy nearest interior.
    heliosk::boundary::fillZeroGradient<Euler>( U, 0, 0 );
    Kokkos::fence();
    auto host2 =
        Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(), view );
    for ( int b = 0; b < ggrid.numLocalLeaves(); ++b )
    {
        if ( ggrid.isPhysicalBoundary( ggrid.localLeaf( b ), 0, 0 ) )
        {
            const long j = own.min( 2 );
            const long k = kminBlock3( own );
            REQUIRE( blockAt3( host2, b, 1, j, k, Euler::CIdx::rhou ) ==
                     Catch::Approx( 2.0 ) );
            REQUIRE( blockAt3( host2, b, 0, j, k, Euler::CIdx::rhou ) ==
                     Catch::Approx( 2.0 ) );
        }
    }
}

TEST_CASE( "moving no-slip wall mirrors velocity about the wall state",
           "[boundary][noslip]" )
{
    Euler::Params params{};
    params.gamma = 1.4;

    std::array<double, Dim> low{};
    std::array<double, Dim> high;
    high.fill( 1.0 );
    std::array<int, Dim> ncells;
    ncells.fill( 16 );
    std::array<bool, Dim> periodic{};
    std::array<int, Dim> block_hint;
    block_hint.fill( 8 );

    Mesh<double, Dim> mesh( MPI_COMM_WORLD, low, high, ncells, periodic, 2, 0,
                            block_hint );
    Field<double, Dim, Euler::CIdx::ncons> U( "conserved", mesh.localGrid() );

    Scalar P_inner[Euler::PIdx::nprim]{};
    P_inner[Euler::PIdx::rho] = 1.0;
    P_inner[Euler::PIdx::u] = 0.25;
    P_inner[Euler::PIdx::u + 1] = -0.1;
    P_inner[Euler::PIdx::p] = 1.0;
    Scalar C_inner[Euler::CIdx::ncons]{};
    Euler::primToCons( P_inner, C_inner, params );

    auto view = U.view();
    auto own =
        U.layout()->indexSpace( Cabana::Grid::Own(), Cabana::Grid::Local() );
    {
        auto host = Kokkos::create_mirror_view( view );
        Kokkos::deep_copy( host, 0.0 );
        for ( long b = own.min( 0 ); b < own.max( 0 ); ++b )
            for ( long i = own.min( 1 ); i < own.max( 1 ); ++i )
                for ( long j = own.min( 2 ); j < own.max( 2 ); ++j )
                    for ( long k = kminBlock3( own ); k < kmaxBlock3( own );
                          ++k )
                        for ( int c = 0; c < Euler::CIdx::ncons; ++c )
                            blockAt3( host, b, i, j, k, c ) = C_inner[c];
        Kokkos::deep_copy( view, host );
    }
    Kokkos::fence();

    std::array<Scalar, Dim> wall_velocity{};
    wall_velocity[0] = 0.8;
    wall_velocity[1] = 0.3;
    heliosk::boundary::BoundarySet<Euler, Dim> bc;
    bc.setFace( 0, 0, heliosk::boundary::Type::NoSlipAdiabatic );
    bc.setWallVelocity( 0, 0, wall_velocity );
    bc.fillPhysicalBoundaries( mesh, U, params );
    Kokkos::fence();

    Scalar P_ghost[Euler::PIdx::nprim]{};
    P_ghost[Euler::PIdx::rho] = P_inner[Euler::PIdx::rho];
    for ( std::size_t d = 0; d < Dim; ++d )
        P_ghost[Euler::PIdx::u + d] =
            2.0 * wall_velocity[d] - P_inner[Euler::PIdx::u + d];
    P_ghost[Euler::PIdx::p] = P_inner[Euler::PIdx::p];
    Scalar C_expected[Euler::CIdx::ncons]{};
    Euler::primToCons( P_ghost, C_expected, params );

    const auto& ggrid = *mesh.globalGrid();
    auto host =
        Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(), view );
    const long j = own.min( 2 );
    const long k = kminBlock3( own );
    bool checked_boundary_block = false;
    for ( int b = 0; b < ggrid.numLocalLeaves(); ++b )
    {
        if ( !ggrid.isPhysicalBoundary( ggrid.localLeaf( b ), 0, 0 ) )
            continue;
        checked_boundary_block = true;
        for ( int c = 0; c < Euler::CIdx::ncons; ++c )
        {
            REQUIRE( blockAt3( host, b, 1, j, k, c ) ==
                     Catch::Approx( C_expected[c] ).margin( 1e-13 ) );
            REQUIRE( blockAt3( host, b, 0, j, k, c ) ==
                     Catch::Approx( C_expected[c] ).margin( 1e-13 ) );
        }
    }
    REQUIRE( checked_boundary_block );

    // Isothermal walls mirror temperature about the prescribed wall value.
    bc.setFace( 0, 0, heliosk::boundary::Type::NoSlipIsothermal );
    bc.setWallTemperature( 0, 0, 1.2 );
    bc.fillPhysicalBoundaries( mesh, U, params );
    Kokkos::fence();

    const Scalar temperature_inner =
        P_inner[Euler::PIdx::p] / P_inner[Euler::PIdx::rho];
    const Scalar temperature_ghost = 2.0 * 1.2 - temperature_inner;
    P_ghost[Euler::PIdx::p] = P_ghost[Euler::PIdx::rho] * temperature_ghost;
    Euler::primToCons( P_ghost, C_expected, params );

    host = Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(), view );
    for ( int b = 0; b < ggrid.numLocalLeaves(); ++b )
    {
        if ( !ggrid.isPhysicalBoundary( ggrid.localLeaf( b ), 0, 0 ) )
            continue;
        for ( int c = 0; c < Euler::CIdx::ncons; ++c )
            REQUIRE( blockAt3( host, b, 1, j, k, c ) ==
                     Catch::Approx( C_expected[c] ).margin( 1e-13 ) );
    }
}

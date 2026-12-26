#include <array>
#include <vector>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "../mesh/conserved_integral.hpp"
#include "boundary/physical_boundary.hpp"
#include "mesh/field.hpp"
#include "mesh/mesh.hpp"
#include "model/eos/ideal_gas.hpp"
#include "model/euler_model.hpp"

using heliosk::Dim;
using heliosk::Scalar;
using heliosk::boundary::mirrorHigh;
using heliosk::boundary::mirrorLow;
using heliosk::mesh::component;
using heliosk::mesh::Field;
using heliosk::mesh::Mesh;
using heliosk::model::EulerModel;
using heliosk::model::eos::IdealGas;
using heliosk::test::firstK;
using heliosk::test::pastLastK;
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
    Field<double, Dim, Euler::ConservedIndex::ncons> U( "conserved",
                                                        mesh.localGrid() );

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
                    for ( long k = firstK( own ); k < pastLastK( own ); ++k )
                        for ( int c = 0; c < Euler::ConservedIndex::ncons; ++c )
                        {
                            Scalar v = 0.0;
                            if ( c == Euler::ConservedIndex::rho )
                                v = 1.0;
                            if ( c == Euler::ConservedIndex::rhou )
                                v = 2.0;
                            if ( c == Euler::ConservedIndex::E )
                                v = 5.0;
                            component( host, b, i, j, k, c ) = v;
                        }
        Kokkos::deep_copy( view, host );
    }
    Kokkos::fence();

    heliosk::boundary::DomainBoundary<Euler> bc;
    bc.setFace( 0, 0, heliosk::boundary::Condition::Symmetry );
    bc.fillPhysicalBoundaries( mesh, U, {} );
    Kokkos::fence();

    // Verify ghost layers on blocks touching the low x physical boundary,
    // and verify interior blocks not touching (0, 0) are left untouched.
    const auto& ggrid = *mesh.globalGrid();
    auto host =
        Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(), view );
    for ( int b = 0; b < ggrid.numLocalLeaves(); ++b )
    {
        const long j = own.min( 2 );
        const long k = firstK( own );
        const bool is_bc =
            ggrid.isPhysicalBoundary( ggrid.localLeaf( b ), 0, 0 );
        if ( is_bc )
        {
            REQUIRE(
                component( host, b, 1, j, k, Euler::ConservedIndex::rhou ) ==
                Catch::Approx( -2.0 ) );
            REQUIRE(
                component( host, b, 1, j, k, Euler::ConservedIndex::rho ) ==
                Catch::Approx( 1.0 ) );
            REQUIRE( component( host, b, 1, j, k, Euler::ConservedIndex::E ) ==
                     Catch::Approx( 5.0 ) );
            REQUIRE(
                component( host, b, 0, j, k, Euler::ConservedIndex::rhou ) ==
                Catch::Approx( -2.0 ) );
        }
        else
        {
            REQUIRE(
                component( host, b, 1, j, k, Euler::ConservedIndex::rho ) ==
                Catch::Approx( 0.0 ) );
        }
    }

    // Zero gradient on the same face: ghosts copy nearest interior.
    bc.setFace( 0, 0, heliosk::boundary::Condition::ZeroGradient );
    bc.fillPhysicalBoundaries( mesh, U, {} );
    Kokkos::fence();
    auto host2 =
        Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(), view );
    for ( int b = 0; b < ggrid.numLocalLeaves(); ++b )
    {
        if ( ggrid.isPhysicalBoundary( ggrid.localLeaf( b ), 0, 0 ) )
        {
            const long j = own.min( 2 );
            const long k = firstK( own );
            REQUIRE(
                component( host2, b, 1, j, k, Euler::ConservedIndex::rhou ) ==
                Catch::Approx( 2.0 ) );
            REQUIRE(
                component( host2, b, 0, j, k, Euler::ConservedIndex::rhou ) ==
                Catch::Approx( 2.0 ) );
        }
    }
}

TEST_CASE( "Fixed inflow and reflection fill only the requested AMR level",
           "[boundary][amr]" )
{
    using Flag = Cabana::Grid::RefineFlag;
    using C = Euler::ConservedIndex;
    std::array<Scalar, Dim> high;
    std::array<int, Dim> cells, block;
    high.fill( 1 );
    cells.fill( 16 );
    block.fill( 8 );
    Mesh<Scalar, Dim> mesh( MPI_COMM_WORLD, {}, high, cells, {}, 2, 1, block );

    // The high-x and high-y faces each retain a coarse segment.
    std::vector<Flag> flags( mesh.numLocalBlocks(), Flag::Keep );
    for ( int b = 0; b < mesh.numLocalBlocks(); ++b )
    {
        const auto& grid = *mesh.globalGrid();
        const auto& leaf = grid.localLeaf( b );
        if ( grid.isPhysicalBoundary( leaf, 0, 1 ) &&
             grid.isPhysicalBoundary( leaf, 1, 1 ) )
            flags[b] = Flag::Refine;
    }
    REQUIRE( mesh.adapt( flags, 0 ) );

    std::array<Scalar, C::ncons> inflow{};
    inflow[C::rho] = 2;
    inflow[C::rhou] = -3;
    inflow[C::rhou + 1] = 4;
    inflow[C::E] = 16;
    heliosk::boundary::DomainBoundary<Euler> bc;
    bc.setFixedFace( 0, 1, inflow );
    bc.setFace( 1, 1, heliosk::boundary::Condition::Symmetry );
    Field<Scalar, Dim, C::ncons> state( "conserved", mesh.localGrid() );
    const auto own =
        state.indexSpace( Cabana::Grid::Own(), Cabana::Grid::Local() );
    const int i = own.min( 1 ), j = own.min( 2 ), k = firstK( own );
    const int x_hi = own.max( 1 ), y_hi = own.max( 2 );
    const auto& grid = *mesh.globalGrid();
    auto host = Kokkos::create_mirror_view( state.view() );
    constexpr Scalar untouched = -777;
    for ( int level : { 0, 1, -1 } )
    {
        Kokkos::deep_copy( host, untouched );
        // Distinct donors distinguish reflection from a nearest-cell copy.
        for ( int b = 0; b < mesh.numLocalBlocks(); ++b )
            for ( int layer = 0; layer < mesh.haloWidth(); ++layer )
                for ( int c = 0; c < C::ncons; ++c )
                    component( host, b, i, y_hi - 1 - layer, k, c ) =
                        ( 2 + layer ) * inflow[c];
        Kokkos::deep_copy( state.view(), host );
        bc.fillPhysicalBoundaries( mesh, state, {}, level );
        Kokkos::deep_copy( host, state.view() );

        int fixed = 0, reflected = 0, corners = 0;
        for ( int b = 0; b < mesh.numLocalBlocks(); ++b )
        {
            const auto& leaf = grid.localLeaf( b );
            const bool active = level < 0 || leaf.level == level;
            const bool x_face = grid.isPhysicalBoundary( leaf, 0, 1 );
            const bool y_face = grid.isPhysicalBoundary( leaf, 1, 1 );
            fixed += active && x_face;
            reflected += active && y_face;
            corners += active && x_face && y_face;
            for ( int layer = 0; layer < mesh.haloWidth(); ++layer )
                for ( int c = 0; c < C::ncons; ++c )
                {
                    CAPTURE( level, b, layer, c );
                    const Scalar mirror =
                        c == C::rhou + 1 ? -inflow[c] : inflow[c];
                    CHECK( component( host, b, x_hi + layer, j, k, c ) ==
                           ( active && x_face ? inflow[c] : untouched ) );
                    CHECK( component( host, b, i, y_hi + layer, k, c ) ==
                           ( active && y_face ? ( 2 + layer ) * mirror
                                              : untouched ) );
                    if ( x_face && y_face )
                        CHECK( component( host, b, x_hi + layer, y_hi + layer,
                                          k, c ) ==
                               ( active ? mirror : untouched ) );
                }
        }
        const int local[] = { fixed, reflected, corners };
        int global[3];
        MPI_Allreduce( local, global, 3, MPI_INT, MPI_SUM, MPI_COMM_WORLD );
        REQUIRE( global[0] > 0 );
        REQUIRE( global[1] > 0 );
        if ( level == 1 )
            REQUIRE( global[2] > 0 );
    }
}

TEST_CASE( "Opposite physical faces on a single block retain distinct corners",
           "[boundary][amr]" )
{
    using C = Euler::ConservedIndex;
    using heliosk::boundary::Condition;
    std::array<Scalar, Dim> high;
    std::array<int, Dim> cells, block;
    high.fill( 1 );
    block.fill( 8 );
    cells = block;
    cells[1] = 32;
    Mesh<Scalar, Dim> mesh( MPI_COMM_WORLD, {}, high, cells, {}, 2, 0, block );
    Field<Scalar, Dim, C::ncons> state( "conserved", mesh.localGrid() );
    constexpr Scalar untouched = -777;
    Kokkos::deep_copy( state.view(), untouched );

    heliosk::boundary::DomainBoundary<Euler> bc;
    std::array<std::array<Scalar, C::ncons>, 2> inflow{};
    for ( int side = 0; side < 2; ++side )
    {
        inflow[side][C::rho] = 1 + side;
        inflow[side][C::rhou + 1] = 3 - 5 * side;
        inflow[side][C::E] = 12 + side;
        bc.setFixedFace( 0, side, inflow[side] );
    }
    bc.setFace( 1, 0, Condition::Symmetry );
    bc.setFace( 1, 1, Condition::ZeroGradient );
    bc.fillPhysicalBoundaries( mesh, state, {}, -1,
                               Kokkos::DefaultExecutionSpace() );

    const auto host = Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(),
                                                           state.view() );
    const auto own =
        state.indexSpace( Cabana::Grid::Own(), Cabana::Grid::Local() );
    const auto& grid = *mesh.globalGrid();
    const int k = firstK( own );
    for ( int b = 0; b < mesh.numLocalBlocks(); ++b )
    {
        const bool reflect =
            grid.isPhysicalBoundary( grid.localLeaf( b ), 1, 0 );
        CHECK( component( host, b, own.min( 1 ), own.min( 2 ), k, C::rho ) ==
               untouched );
        for ( int side = 0; side < 2; ++side )
            for ( int layer = 0; layer < mesh.haloWidth(); ++layer )
                for ( int c = 0; c < C::ncons; ++c )
                {
                    CAPTURE( b, side, layer, c );
                    const int i = side == 0 ? own.min( 1 ) - layer - 1
                                            : own.max( 1 ) + layer;
                    const Scalar value = inflow[side][c];
                    CHECK( component( host, b, i, own.min( 2 ), k, c ) ==
                           value );
                    CHECK( component( host, b, i, own.min( 2 ) - 1 - layer, k,
                                      c ) ==
                           ( reflect && c == C::rhou + 1 ? -value : value ) );
                    CHECK( component( host, b, i, own.max( 2 ) + layer, k,
                                      c ) == value );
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
    Field<double, Dim, Euler::ConservedIndex::ncons> U( "conserved",
                                                        mesh.localGrid() );

    Scalar P_inner[Euler::PrimitiveIndex::nprim]{};
    P_inner[Euler::PrimitiveIndex::rho] = 1.0;
    P_inner[Euler::PrimitiveIndex::u] = 0.25;
    P_inner[Euler::PrimitiveIndex::u + 1] = -0.1;
    P_inner[Euler::PrimitiveIndex::p] = 1.0;
    Scalar C_inner[Euler::ConservedIndex::ncons]{};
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
                    for ( long k = firstK( own ); k < pastLastK( own ); ++k )
                        for ( int c = 0; c < Euler::ConservedIndex::ncons; ++c )
                            component( host, b, i, j, k, c ) = C_inner[c];
        Kokkos::deep_copy( view, host );
    }
    Kokkos::fence();

    std::array<Scalar, Dim> wall_velocity{};
    wall_velocity[0] = 0.8;
    wall_velocity[1] = 0.3;
    heliosk::boundary::DomainBoundary<Euler, Dim> bc;
    bc.setFace( 0, 0, heliosk::boundary::Condition::NoSlipAdiabatic );
    bc.setWallVelocity( 0, 0, wall_velocity );
    bc.fillPhysicalBoundaries( mesh, U, params );
    Kokkos::fence();

    Scalar P_ghost[Euler::PrimitiveIndex::nprim]{};
    P_ghost[Euler::PrimitiveIndex::rho] = P_inner[Euler::PrimitiveIndex::rho];
    for ( std::size_t d = 0; d < Dim; ++d )
        P_ghost[Euler::PrimitiveIndex::u + d] =
            2.0 * wall_velocity[d] - P_inner[Euler::PrimitiveIndex::u + d];
    P_ghost[Euler::PrimitiveIndex::p] = P_inner[Euler::PrimitiveIndex::p];
    Scalar C_expected[Euler::ConservedIndex::ncons]{};
    Euler::primToCons( P_ghost, C_expected, params );

    const auto& ggrid = *mesh.globalGrid();
    auto host =
        Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(), view );
    const long j = own.min( 2 );
    const long k = firstK( own );
    int local_boundary_blocks = 0;
    for ( int b = 0; b < ggrid.numLocalLeaves(); ++b )
        local_boundary_blocks +=
            ggrid.isPhysicalBoundary( ggrid.localLeaf( b ), 0, 0 );
    int boundary_blocks = 0;
    MPI_Allreduce( &local_boundary_blocks, &boundary_blocks, 1, MPI_INT,
                   MPI_SUM, MPI_COMM_WORLD );
    REQUIRE( boundary_blocks > 0 );
    for ( int b = 0; b < ggrid.numLocalLeaves(); ++b )
    {
        if ( !ggrid.isPhysicalBoundary( ggrid.localLeaf( b ), 0, 0 ) )
            continue;
        for ( int c = 0; c < Euler::ConservedIndex::ncons; ++c )
        {
            REQUIRE( component( host, b, 1, j, k, c ) ==
                     Catch::Approx( C_expected[c] ).margin( 1e-13 ) );
            REQUIRE( component( host, b, 0, j, k, c ) ==
                     Catch::Approx( C_expected[c] ).margin( 1e-13 ) );
        }
    }

    // Isothermal walls mirror temperature about the prescribed wall value.
    bc.setFace( 0, 0, heliosk::boundary::Condition::NoSlipIsothermal );
    bc.setWallTemperature( 0, 0, 1.2 );
    bc.fillPhysicalBoundaries( mesh, U, params );
    Kokkos::fence();

    const Scalar temperature_inner =
        P_inner[Euler::PrimitiveIndex::p] / P_inner[Euler::PrimitiveIndex::rho];
    const Scalar temperature_ghost = 2.0 * 1.2 - temperature_inner;
    P_ghost[Euler::PrimitiveIndex::p] =
        P_ghost[Euler::PrimitiveIndex::rho] * temperature_ghost;
    Euler::primToCons( P_ghost, C_expected, params );

    host = Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(), view );
    for ( int b = 0; b < ggrid.numLocalLeaves(); ++b )
    {
        if ( !ggrid.isPhysicalBoundary( ggrid.localLeaf( b ), 0, 0 ) )
            continue;
        for ( int c = 0; c < Euler::ConservedIndex::ncons; ++c )
            REQUIRE( component( host, b, 1, j, k, c ) ==
                     Catch::Approx( C_expected[c] ).margin( 1e-13 ) );
    }
}

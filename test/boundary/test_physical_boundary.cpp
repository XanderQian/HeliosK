#include <array>
#include <cmath>
#include <vector>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "../mesh/conserved_integral.hpp"
#include "boundary/physical_boundary.hpp"
#include "io/simulation_input.hpp"
#include "mesh/field.hpp"
#include "mesh/mesh.hpp"
#include "model/eos/ideal_gas.hpp"
#include "model/euler_model.hpp"
#include "solver/compressible_flow.hpp"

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

    bc.setWallTemperature( 0, 0, 0.25 );
    bc.fillPhysicalBoundaries( mesh, U, params );
    host = Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(), view );
    for ( int b = 0; b < ggrid.numLocalLeaves(); ++b )
    {
        if ( !ggrid.isPhysicalBoundary( ggrid.localLeaf( b ), 0, 0 ) )
            continue;
        for ( int c = 0; c < Euler::ncons(); ++c )
            C_expected[c] = component( host, b, 1, j, k, c );
        Euler::consToPrim( C_expected, P_ghost, params );
        CHECK( P_ghost[Euler::PrimitiveIndex::p] ==
               Catch::Approx( 0.25 * 0.25 / temperature_inner ) );
    }
}

TEST_CASE( "Repeated reflections on a one-cell axis use completed ghost layers",
           "[boundary]" )
{
    std::array<double, Dim> high;
    high.fill( 1 );
    std::array<int, Dim> cells;
    cells.fill( 8 );
    cells[0] = 1;
    Mesh<double, Dim> mesh( MPI_COMM_SELF, {}, high, cells, {}, 4 );
    Field<double, Dim, Euler::ncons()> u( "one_cell", mesh.localGrid() );
    auto host = Kokkos::create_mirror_view( u.view() );
    Kokkos::deep_copy( host, 0.0 );
    const auto own = u.indexSpace( Cabana::Grid::Own(), Cabana::Grid::Local() );
    const int i = own.min( 1 ), j = own.min( 2 ), k = firstK( own );
    component( host, 0, i, j, k, Euler::ConservedIndex::rhou ) = 2;
    Kokkos::deep_copy( u.view(), host );
    heliosk::boundary::DomainBoundary<Euler> walls;
    walls.types.fill( heliosk::boundary::Condition::Symmetry );
    walls.fillPhysicalBoundaries( mesh, u, {} );
    Kokkos::deep_copy( host, u.view() );
    for ( int d = -4; d <= 4; ++d )
        CHECK( component( host, 0, i + d, j, k, Euler::ConservedIndex::rhou ) ==
               ( d % 2 ? -2 : 2 ) );
}

TEST_CASE( "Ideal-gas open boundaries use outgoing characteristics",
           "[boundary]" )
{
    using heliosk::boundary::Condition;
    using P = Euler::PrimitiveIndex;
    using State = std::array<Scalar, Euler::nprim()>;
    for ( int side : { 0, 1 } )
    {
        CAPTURE( side );
        const int sign = 2 * side - 1;
        State fluid{}, data{};
        fluid[P::rho] = 1.4;
        fluid[P::p] = 1;
        fluid[P::u] = sign * 0.3;
        fluid[P::u + 1] = 0.2;
        const auto prescribed = [&]( Condition type )
        {
            Scalar ghost[Euler::ncons()];
            Euler::primToCons( fluid.data(), ghost, {} );
            heliosk::boundary::characteristicState<Euler>( ghost, data.data(),
                                                           type, 0, side, {} );
            State answer;
            Euler::consToPrim( ghost, answer.data(), {} );
            return answer;
        };
        data[0] = 0.8;
        auto result = prescribed( Condition::PressureOutlet );
        CHECK( result[P::p] == Catch::Approx( 0.8 ) );
        CHECK( result[P::rho] ==
               Catch::Approx( 1.4 * std::pow( 0.8, 1 / 1.4 ) ) );
        CHECK( result[P::u + 1] == Catch::Approx( 0.2 ) );
        CHECK( sign * result[P::u] +
                   5 * std::sqrt( 1.4 * result[P::p] / result[P::rho] ) ==
               Catch::Approx( 5.3 ) );

        // The oblique inlet has |u| = 0.5, c = 1 and R = 1.
        fluid[P::u] = -sign * 0.4;
        data[0] = std::pow( 1.05, 3.5 );
        data[1] = 1.05 / 1.4;
        data[2] = -sign * 0.8;
        data[3] = 0.6;
        result = prescribed( Condition::TotalInlet );
        CHECK( result[P::p] == Catch::Approx( 1 ) );
        CHECK( result[P::rho] == Catch::Approx( 1.4 ) );
        CHECK( result[P::u] == Catch::Approx( -sign * 0.4 ) );
        CHECK( result[P::u + 1] == Catch::Approx( 0.3 ) );

        data = fluid;
        data[P::u] = -sign * 1.5;
        data[P::u + 1] = -0.6;
        for ( Scalar un : { -2., 2. } )
        {
            fluid[P::u] = sign * un;
            result = prescribed( Condition::CharacteristicFarfield );
            const auto& expected = un < 0 ? data : fluid;
            for ( int i = 0; i < Euler::nprim(); ++i )
                CHECK( result[i] == Catch::Approx( expected[i] ) );
        }
    }
}

TEST_CASE( "A subsonic acoustic pulse clears a non-reflecting outlet",
           "[boundary]" )
{
    using M = heliosk::ModelType;
    using P = M::PrimitiveIndex;
    heliosk::io::SimulationInput input;
    input.case_name = "mach3_flow";
    input.num_cells.fill( 1 );
    input.num_cells[0] = 64;
    input.periodic.fill( true );
    input.periodic[0] = false;
    for ( int side : { 0, 1 } )
    {
        input.boundaries.setFace(
            0, side, heliosk::boundary::Condition::CharacteristicFarfield );
        auto& reference = input.boundaries.exterior[side];
        reference[P::rho] = 1.4;
        reference[P::u] = 0.2;
        reference[P::p] = 1;
    }

    heliosk::solver::CompressibleFlow flow( MPI_COMM_WORLD, input );
    auto& state = flow.state();
    const auto cells =
        state.indexSpace( Cabana::Grid::Own(), Cabana::Grid::Local() );
    const auto low = flow.mesh().blockLowCorners<Kokkos::HostSpace>();
    const auto dx = flow.mesh().blockCellSizes<Kokkos::HostSpace>();
    auto host = Kokkos::create_mirror_view( state.view() );
    const int j = cells.min( 2 ), k = firstK( cells );
    constexpr Scalar amplitude = 1e-3;
    // Right-running isentropic wave with uniform u - 5 c and c_inf=1.
    for ( int b = 0; b < cells.max( 0 ); ++b )
        for ( int i = cells.min( 1 ); i < cells.max( 1 ); ++i )
        {
            const Scalar x =
                low( b, 0 ) + ( i - cells.min( 1 ) + 0.5 ) * dx( b, 0 );
            const Scalar du =
                amplitude * std::exp( -std::pow( ( x - 0.65 ) / 0.07, 2 ) );
            const Scalar sound = 1 + 0.2 * du;
            auto p = input.boundaries.exterior[0];
            p[P::u] += du;
            p[P::rho] *= std::pow( sound, 5 );
            p[P::p] *= std::pow( sound, 7 );
            Scalar u[M::ncons()];
            M::primToCons( p.data(), u, flow.params() );
            for ( int c = 0; c < M::ncons(); ++c )
                component( host, b, i, j, k, c ) = u[c];
        }
    Kokkos::deep_copy( state.view(), host );
    flow.evolve( 0.55, 0.3, {}, 500 );
    REQUIRE( flow.time() == Catch::Approx( 0.55 ) );
    Kokkos::deep_copy( host, state.view() );
    Scalar max_pressure_error = 0;
    for ( int b = 0; b < cells.max( 0 ); ++b )
        for ( int i = cells.min( 1 ); i < cells.max( 1 ); ++i )
        {
            Scalar u[M::ncons()], p[M::nprim()];
            for ( int c = 0; c < M::ncons(); ++c )
                u[c] = component( host, b, i, j, k, c );
            M::consToPrim( u, p, flow.params() );
            max_pressure_error =
                std::max( max_pressure_error, std::abs( p[P::p] - 1 ) );
        }
    MPI_Allreduce( MPI_IN_PLACE, &max_pressure_error, 1, MPI_DOUBLE, MPI_MAX,
                   MPI_COMM_WORLD );
    CHECK( max_pressure_error < 0.02 * 1.4 * amplitude );
}

TEST_CASE( "An inlet uses the stage time and a sponge damps only its own strip",
           "[boundary]" )
{
    auto input = heliosk::io::parseInputString(
        "case: mach3_flow\ntime: {max_steps: 2}\nboundary:\n"
        "  x_lo: supersonic_inlet\n"
#if HELIOSK_DIM == 2
        "  x_lo_profile: [[0, 1.4, 3, 0, 1], [2.0e-6, 1.4, 3.2, 0, 1]]\n"
        "  x_hi_sponge: {width: 0.25, rate: 1.0e6, prim: [1,3,0,1]}\n"
#else
        "  x_lo_profile: [[0, 1.4, 3, 0, 0, 1], [2.0e-6, 1.4, 3.2, 0, 0, 1]]\n"
        "  x_hi_sponge: {width: 0.25, rate: 1.0e6, prim: [1,3,0,0,1]}\n"
#endif
        "  x_hi: non_reflecting\n"
#if HELIOSK_DIM == 2
        "  x_hi_prim: [1.4,3,0,1]\n"
#else
        "  x_hi_prim: [1.4,3,0,0,1]\n"
#endif
    );
    auto& bc = input.boundaries;
    REQUIRE( bc.timeDependent() );
    bc.setTime( -1 );
    CHECK( bc.faceData( 0 )[1] == 3 );
    bc.setTime( 1 );
    CHECK( bc.faceData( 0 )[1] == 3.2 );
    bc.setTime( 0 );

    heliosk::solver::CompressibleFlow flow( MPI_COMM_WORLD, input );
    bc.sponge_rate.fill( 0 );
    heliosk::solver::CompressibleFlow undamped( MPI_COMM_WORLD, input );
    CHECK( 1 / flow.computeDt( 0.4 ) ==
           Catch::Approx( 1 / undamped.computeDt( 0.4 ) + 1e6 ) );
    flow.evolve( 1e-6, 0.4 );
    flow.prepareGhosts( flow.state() );
    const auto cells =
        flow.state().indexSpace( Cabana::Grid::Own(), Cabana::Grid::Local() );
    const auto host = Kokkos::create_mirror_view_and_copy(
        Kokkos::HostSpace(), flow.state().view() );
    const auto& grid = *flow.mesh().globalGrid();
    const int j = cells.min( 2 ), k = firstK( cells );
    for ( int b = 0; b < cells.max( 0 ); ++b )
    {
        if ( grid.isPhysicalBoundary( grid.localLeaf( b ), 0, 0 ) )
        {
            CHECK( component( host, b, cells.min( 1 ) - 1, j, k, 1 ) ==
                   Catch::Approx( 1.4 * 3.1 ) );
            // The first stage is unperturbed. Later stages must see the ramp.
            CHECK( component( host, b, cells.min( 1 ), j, k, 1 ) >
                   1.4 * 3.0 + 1e-8 );
        }
        if ( grid.isPhysicalBoundary( grid.localLeaf( b ), 0, 1 ) )
        {
            CHECK( component( host, b, cells.max( 1 ) - 1, j, k, 0 ) < 1.3 );
            CHECK( component( host, b, cells.max( 1 ) - 6, j, k, 0 ) ==
                   Catch::Approx( 1.4 ) );
        }
    }
}

TEST_CASE( "Boundary tables and reservoir input are checked before the run",
           "[boundary]" )
{
    const auto read = []( const std::string& bc )
    {
        return heliosk::io::parseInputString(
            "case: mach3_flow\ntime: {max_steps: 1}\nboundary:\n  " + bc );
    };
    auto input = read( "x_lo: total_inlet\n  x_lo_profile: [[0,1,2],[1,3,4]]\n "
                       " x_hi: pressure_outlet\n  x_hi_pressure: 0.8" );
    input.boundaries.setTime( 0.25 );
    auto reservoir = input.boundaries.faceData( 0 );
    CHECK( reservoir[0] == Catch::Approx( 1.5 ) );
    CHECK( reservoir[1] == Catch::Approx( 2.5 ) );
    CHECK( reservoir[2] == 1 );
    CHECK( input.boundaries.faceData( 1 )[0] == 0.8 );
    REQUIRE_THROWS( read( "x_hi: pressure_outlet" ) );
    REQUIRE_THROWS( read( "x_hi: total_inlet\n  x_hi_total_temperature: -1\n  "
                          "x_hi_total_pressure: 1" ) );
    REQUIRE_THROWS( read( "x_hi: pressure_outlet\n  x_hi_pressure: 0.2\n  "
                          "x_hi_profile: [[0,1],[1,2]]" ) );
    REQUIRE_THROWS(
        read( "x_hi: pressure_outlet\n  x_hi_profile: [[1,1],[1,2]]" ) );
    REQUIRE_THROWS(
        read( "x_hi: pressure_outlet\n  x_hi_profile: [[0,1],[1,-2]]" ) );
    REQUIRE_THROWS( read( "x_lo: symmetry\n  x_lo_profile: [[0,1],[1,2]]" ) );
    REQUIRE_THROWS( read( "x_lo: moving_wall" ) );
#if HELIOSK_DIM == 2
    auto lid = read( "y_hi: moving_wall\n  y_hi_profile: [[0,0,0],[1,1,0]]" );
    REQUIRE_THROWS( read( "y_hi: moving_wall\n  y_hi_velocity: [0,1]" ) );
    REQUIRE_THROWS( read( "x_lo: supersonic_inlet\n  x_lo_profile: "
                          "[[0,1.4,1.01,0,1],[1,1.4,3.01,0,9]]" ) );
#else
    auto lid =
        read( "y_hi: moving_wall\n  y_hi_profile: [[0,0,0,0],[1,1,0,0]]" );
    REQUIRE_THROWS( read( "y_hi: moving_wall\n  y_hi_velocity: [0,1,0]" ) );
    REQUIRE_THROWS( read( "x_lo: supersonic_inlet\n  x_lo_profile: "
                          "[[0,1.4,1.01,0,0,1],[1,1.4,3.01,0,0,9]]" ) );
#endif
    heliosk::solver::CompressibleFlow flow( MPI_COMM_WORLD, lid );
    lid.boundaries.setTime( 0.25 );
    lid.boundaries.fillPhysicalBoundaries( flow.mesh(), flow.state(),
                                           flow.params() );
    const auto host = Kokkos::create_mirror_view_and_copy(
        Kokkos::HostSpace(), flow.state().view() );
    const auto& grid = *flow.mesh().globalGrid();
    const auto own =
        flow.state().indexSpace( Cabana::Grid::Own(), Cabana::Grid::Local() );
    for ( int b = 0; b < grid.numLocalLeaves(); ++b )
        if ( grid.isPhysicalBoundary( grid.localLeaf( b ), 1, 1 ) )
            CHECK( component( host, b, own.min( 1 ), own.max( 2 ),
                              firstK( own ),
                              1 ) == Catch::Approx( 1.4 * ( 2 * 0.25 - 3 ) ) );
}

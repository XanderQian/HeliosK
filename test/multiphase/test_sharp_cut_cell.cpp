//---------------------------------------------------------------------------//
/*!
  \file test_sharp_cut_cell.cpp
  \brief Compressible subcell geometry, interface work and conservation.
*/
#include "../mesh/conserved_integral.hpp"
#include "multiphase/sharp_cut_cell.hpp"
#include "solver/compressible_flow.hpp"

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <numbers>
#include <yaml-cpp/yaml.h>
#ifdef KOKKOS_ENABLE_CUDA
#include <cuda_runtime_api.h>
#endif

namespace heliosk
{
namespace test
{
namespace material_cut
{
namespace cut = multiphase::cut_cell;
using Flow = solver::CompressibleFlow;
using M = ModelType;
using C = M::ConservedIndex;
constexpr int n = M::phase_components;

//! Small periodic domain with a drop intersecting the middle block face.
io::SimulationInput droplet()
{
    io::SimulationInput cfg;
    cfg.case_name = "two_phase_droplet";
    cfg.boundaries.types.fill( boundary::Condition::Periodic );
    cfg.periodic.fill( true );
    cfg.amr.block_cells.fill( 12 );
    cfg.num_cells.fill( 12 );
    cfg.num_cells[0] = 24;
    cfg.high_corner[0] = 2;
    cfg.two_phase.center.fill( 0.5 );
    cfg.two_phase.center[0] = 1;
    cfg.two_phase.radius = 0.327;
    cfg.two_phase.liquid_density = 5;
    cfg.two_phase.gas_density = 1;
    cfg.eos_params.liquid.gamma = 2;
    cfg.eos_params.liquid.pressure_offset = 6;
    cfg.eos_params.gas.law = EOSType::Law::IdealGas;
    cfg.eos_params.gas.gamma = 1.4;
    cfg.eos_params.reinitialization_interval = 1;
    cfg.eos_params.reinitialization_steps = 2;
    cfg.output.plot_interval = 0;
    cfg.max_steps = 4;
    cfg.cfl = 0.22;
    cfg.max_time = 1;
    return cfg;
}

using Totals = std::array<Scalar, M::ncons()>;

//! A closed domain conserves each mass, and the sum of momentum and energy.
void checkConservation( const Totals& initial, const Totals& final )
{
    for ( int c = 0; c < n; ++c )
    {
        CAPTURE( c );
        if ( c == 0 )
            for ( int phase : { 0, n } )
                CHECK( final[phase] ==
                       Catch::Approx( initial[phase] ).epsilon( 3e-12 ) );
        else
            CHECK( final[c] + final[n + c] ==
                   Catch::Approx( initial[c] + initial[n + c] )
                       .epsilon( 3e-12 )
                       .margin( 2e-12 ) );
    }
}

//---------------------------------------------------------------------------//
TEST_CASE( "Simplex cuts match a linear signed distance on stretched cells",
           "[sharp_cut_cell][geometry]" )
{
    cut::Vector h;
    for ( std::size_t d = 0; d < Dim; ++d )
        h[d] = d + 1;
    for ( int direction = 0; direction < static_cast<int>( Dim ); ++direction )
        for ( Scalar a : { 1e-9, 0.375, 1 - 1e-9 } )
        {
            CAPTURE( direction, a );
            Scalar phi[1 << Dim];
            for ( int m = 0; m < ( 1 << Dim ); ++m )
                phi[m] = ( a - ( ( m >> direction ) & 1 ) ) * h[direction];
            cut::Vector normal{};
            CHECK( cut::fraction( phi, h, normal.data() ) ==
                   Catch::Approx( a ).margin( 3e-15 ) );
            CHECK( normal[direction] == Catch::Approx( 1 ) );
        }
    Scalar phi[1 << Dim];
    for ( int m = 0; m < ( 1 << Dim ); ++m )
        phi[m] = 1 - ( m & 1 ) - ( ( m >> 1 ) & 1 ) - ( m >> 2 );
    CHECK( cut::fraction( phi, h ) ==
           Catch::Approx( Dim == 3 ? 1. / 6 : 0.5 ).margin( 1e-11 ) );
}

TEST_CASE( "The acoustic contact matches both incoming waves and ignores slip",
           "[sharp_cut_cell][acoustics]" )
{
    const auto params = droplet().eos_params;
    Scalar liquid[n]{}, gas[n]{};
    liquid[0] = 5;
    liquid[1] = 3;
    liquid[2] = -17;
    liquid[n - 1] = 4;
    gas[0] = 1;
    gas[1] = -1;
    gas[2] = 42;
    gas[n - 1] = 1;
    const auto contact = cut::acousticContact( liquid, gas, { 1 }, params );
    CHECK( contact.pressure ==
           Catch::Approx( 4 + 10 * ( 3 - contact.normal_velocity ) ) );
    CHECK( contact.pressure ==
           Catch::Approx( 1 + std::sqrt( 1.4 ) *
                                  ( contact.normal_velocity + 1 ) ) );
    gas[1] = liquid[1];
    gas[n - 1] = liquid[n - 1];
    const auto equilibrium = cut::acousticContact( liquid, gas, { 1 }, params );
    CHECK( equilibrium.pressure == 4 );
    CHECK( equilibrium.normal_velocity == 3 );
}

TEST_CASE( "A partial stiffened fluid admits tension and no ghost mass",
           "[sharp_cut_cell][positivity]" )
{
    const auto params = droplet().eos_params;
    using P = M::PrimitiveIndex;
    Scalar w[M::nprim()]{}, q[M::ncons()]{};
    w[P::liquid] = 10;
    w[P::gas] = 2;
    w[P::liquid + P::p] = -4;
    w[P::gas + P::p] = 1;
    w[P::alpha] = 1e-16;
    M::primToCons( w, q, params );
    CHECK( hydro::isAdmissibleState<M>( q, params ) );
    CHECK( q[0] == Catch::Approx( 1e-15 ) );
    M::consToPrim( q, w, params );
    CHECK( w[P::liquid + P::p] == Catch::Approx( -4 ) );
    w[P::liquid + P::p] = -7;
    M::primToCons( w, q, params );
    CHECK( hydro::stateError<M>( q, params ) == hydro::StateError::Pressure );
    w[P::alpha] = 0;
    M::primToCons( w, q, params );
    CHECK( hydro::isAdmissibleState<M>( q, params ) );
    q[C::E] = 1e-18;
    CHECK( hydro::stateError<M>( q, params ) == hydro::StateError::Phase );
}

//---------------------------------------------------------------------------//
TEST_CASE( "Overlapping neighborhoods redistribute a cut and a vanished phase",
           "[sharp_cut_cell][redistribution][mpi]" )
{
    const auto cfg = droplet();
    Flow flow( MPI_COMM_WORLD, cfg );
    const auto& mesh = flow.mesh();
    ConservedField trial( "material_trials", mesh.localGrid() );
    ConservedField stencil( "signed_distance", mesh.localGrid() );
    Kokkos::deep_copy( stencil.view(), 0. );
    auto q = trial.view();
    const auto low = mesh.blockLowCorners();
    const auto params = flow.params();
    const int ng = mesh.haloWidth();
    const auto own = mesh.localGrid()->indexSpace(
        Cabana::Grid::Own(), Cabana::Grid::Cell(), Cabana::Grid::Local() );
    Scalar volume = 1.e-12;
    Scalar integral = -0.02;
    SECTION( "A sliver with a negative mass trial" ) {}
    SECTION( "A cut above half volume still shares a full cell" )
    {
        volume = 0.625;
        integral = 0.5;
    }
    Kokkos::parallel_for(
        "two_overlapping_neighborhoods",
        Cabana::Grid::createExecutionPolicy( own, cut::ExecutionSpace{} ),
        KOKKOS_LAMBDA( int b, int i, int j, int k = 0 ) {
            const int cell = ( low( b, 0 ) > 0 ? 12 : 0 ) + i - ng;
            const Scalar a = cell == 12 ? 1 : cell == 11 ? volume : 0;
            mesh::component( q, b, i, j, k, C::alpha ) = a;
            mesh::component( q, b, i, j, k, C::phi ) = 1;
            for ( int phase = 0; phase < 2; ++phase )
            {
                Scalar v = M::fraction( a, phase );
                if ( phase == 0 && cell == 11 )
                    v = integral;
                if ( phase == 0 && cell == 13 )
                    v = 0.06;
                Scalar w[n]{}, u[n];
                w[0] = phase ? 1 : 5;
                w[n - 1] = 2;
                M::phaseConserved( w, u, params.phase( phase ) );
                for ( int c = 0; c < n; ++c )
                    mesh::component( q, b, i, j, k, c + phase * n ) = v * u[c];
            }
        } );
    const auto before = conservedVolumeIntegral<M>( mesh, trial );
    cut::redistribute( trial, stencil, flow.state(), mesh, params );
    const auto after = conservedVolumeIntegral<M>( mesh, flow.state() );
    checkConservation( before, after );
    CAPTURE( volume );
    const auto u = Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(),
                                                        flow.state().view() );
    // The cut and the vanished phase share the full cell.
    const Scalar share = ( 1 - volume ) / 2;
    const Scalar density = 5 * ( share + integral ) / ( share + volume );
    Scalar worst = 0;
    int invalid = 0;
    for ( int b = 0; b < mesh.numLocalBlocks(); ++b )
        for ( int k = firstK( own ); k < pastLastK( own ); ++k )
            for ( int j = own.min( 2 ); j < own.max( 2 ); ++j )
                for ( int i = own.min( 1 ); i < own.max( 1 ); ++i )
                {
                    Scalar state[M::ncons()];
                    for ( int c = 0; c < M::ncons(); ++c )
                        state[c] = mesh::component( u, b, i, j, k, c );
                    if ( !hydro::isAdmissibleState<M>( state, params ) )
                        ++invalid;
                    if ( state[C::alpha] == volume )
                        worst = std::max(
                            worst, std::abs( state[0] / volume - density ) );
                }
    CHECK( invalid == 0 );
    CHECK( worst < 1.e-12 );
}

//---------------------------------------------------------------------------//
TEST_CASE( "A cut at a block edge gives equivalent neighbors equal shares",
           "[sharp_cut_cell][redistribution][mpi]" )
{
    Flow flow( MPI_COMM_WORLD, droplet() );
    const auto& mesh = flow.mesh();
    ConservedField trial( "material_trials", mesh.localGrid() );
    ConservedField stencil( "signed_distance", mesh.localGrid() );
    const auto q = trial.view();
    const auto low = mesh.blockLowCorners();
    const int ng = mesh.haloWidth();
    const auto own = mesh.localGrid()->indexSpace(
        Cabana::Grid::Own(), Cabana::Grid::Cell(), Cabana::Grid::Local() );
    const auto params = flow.params();
    Kokkos::deep_copy( stencil.view(), 0. );
    Kokkos::parallel_for(
        "symmetric_density_pulse",
        Cabana::Grid::createExecutionPolicy( own, cut::ExecutionSpace{} ),
        KOKKOS_LAMBDA( int b, int i, int j, int k = 0 ) {
            const bool patch = low( b, 0 ) == 0 && i == ng + 11 &&
                               j == ng + 5 && ( Dim == 2 || k == ng + 5 );
            const Scalar alpha = patch ? 0.625 : 1;
            mesh::component( q, b, i, j, k, C::alpha ) = alpha;
            mesh::component( q, b, i, j, k, C::phi ) = 1;
            for ( int phase = 0; phase < 2; ++phase )
            {
                Scalar w[n]{}, state[n];
                w[0] = phase ? 1 : patch ? 7 : 5;
                w[n - 1] = 2;
                M::phaseConserved( w, state, params.phase( phase ) );
                for ( int c = 0; c < n; ++c )
                    mesh::component( q, b, i, j, k, c + phase * n ) =
                        M::fraction( alpha, phase ) * state[c];
            }
        } );
    const auto before = conservedVolumeIntegral<M>( mesh, trial );
    cut::redistribute( trial, stencil, flow.state(), mesh, params );
    checkConservation( before,
                       conservedVolumeIntegral<M>( mesh, flow.state() ) );
    flow.prepareGhosts( flow.state() );
    const auto u = Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(),
                                                        flow.state().view() );
    const auto corner = mesh.blockLowCorners<Kokkos::HostSpace>();
    for ( int b = 0; b < mesh.numLocalBlocks(); ++b )
    {
        if ( corner( b, 0 ) != 0 )
            continue;
        const int i = ng + 11, j = ng + 5, k = Dim == 2 ? 0 : ng + 5;
        const Scalar density = mesh::component( u, b, i + 1, j, k, 0 );
        CHECK( density > 5 );
        for ( int d = 0; d < static_cast<int>( Dim ); ++d )
            for ( int step : { -1, 1 } )
                CHECK( mesh::component( u, b, i + step * ( d == 0 ),
                                        j + step * ( d == 1 ),
                                        k + step * ( d == 2 ), 0 ) ==
                       Catch::Approx( density ).margin( 2.e-14 ) );
    }
}

#if HELIOSK_DIM == 2
TEST_CASE( "Reflected material cuts have equal areas and reflected normals",
           "[sharp_cut_cell][geometry]" )
{
    // Curvature makes the two diagonals of a cell inequivalent.
    const cut::Vector h{ 2, 3 };
    constexpr Scalar phi[4] = { -0.65, 0.12, 0.36, 1.08 };
    cut::Vector normal;
    const Scalar volume = cut::fraction( phi, h, normal.data() );
    REQUIRE( volume > 0 );
    REQUIRE( volume < 1 );
    for ( int mask : { 1, 2, 3 } )
    {
        CAPTURE( mask );
        Scalar reflected[4];
        for ( int v = 0; v < 4; ++v )
            reflected[v] = phi[v ^ mask];
        cut::Vector direction;
        CHECK( cut::fraction( reflected, h, direction.data() ) ==
               Catch::Approx( volume ).margin( 2.e-15 ) );
        for ( int d = 0; d < 2; ++d )
            CHECK( direction[d] ==
                   Catch::Approx( mask & ( 1 << d ) ? -normal[d] : normal[d] )
                       .margin( 2.e-15 ) );
    }
}

TEST_CASE( "A weak acoustic pulse leaves an oblique water-air contact",
           "[sharp_cut_cell][acoustics][mpi]" )
{
    // Two neighboring liquid cuts have fractions 0.514... and 0.0001.
    // A threshold of one half leaves the longer diagonal cut unstabilized.
    constexpr Scalar h = 0.008 / 2048, pressure = 4.5e5, pulse = 1.e3;
    constexpr int side = 32;
    auto cfg = droplet();
    cfg.num_cells.fill( side );
    cfg.amr.block_cells.fill( side / 2 );
    cfg.high_corner.fill( side * h );
    cfg.periodic.fill( false );
    cfg.boundaries.types.fill( boundary::Condition::ZeroGradient );
    cfg.two_phase.center.fill( side * h / 2 );
    cfg.two_phase.radius = side * h / 4;
    cfg.two_phase.liquid_density = 1000;
    cfg.two_phase.gas_density = 1.225;
    cfg.two_phase.pressure = pressure;
    cfg.eos_params.liquid.gamma = 4.4;
    cfg.eos_params.liquid.pressure_offset = 6.e8;
    cfg.eos_params.gas.law = EOSType::Law::StiffenedGas;
    cfg.eos_params.reinitialization_steps = 4;
    cfg.cfl = 0.4;

    for ( int sign : { -1, 1 } )
    {
        CAPTURE( sign );
        Flow flow( MPI_COMM_WORLD, cfg );
        const auto& mesh = flow.mesh();
        const auto params = flow.params();
        const auto low = mesh.blockLowCorners();
        const auto u = flow.state().view();
        const int ng = mesh.haloWidth();
        const auto own = mesh.localGrid()->indexSpace(
            Cabana::Grid::Own(), Cabana::Grid::Cell(), Cabana::Grid::Local() );
        Kokkos::parallel_for(
            "oblique_acoustic_pulse",
            Cabana::Grid::createExecutionPolicy( own, cut::ExecutionSpace{} ),
            KOKKOS_LAMBDA( int b, int i, int j ) {
                const Scalar x = low( b, 0 ) / h + i - ng - side / 2;
                const Scalar y = low( b, 1 ) / h + j - ng - side / 2;
                u( b, i, j, C::phi ) =
                    h * ( ( x - sign * y ) / Kokkos::sqrt( 2. ) + 0.01 );
                const Scalar dx = x - 2, dy = y + 2 * sign;
                for ( int phase = 0; phase < 2; ++phase )
                {
                    Scalar w[n]{}, q[n];
                    w[0] = phase ? 1.225 : 1000;
                    w[n - 1] = pressure;
                    if ( !phase )
                        w[n - 1] +=
                            pulse * Kokkos::exp( -0.5 * ( dx * dx + dy * dy ) );
                    M::phaseConserved( w, q, params.phase( phase ) );
                    for ( int c = 0; c < n; ++c )
                        u( b, i, j, c + phase * n ) = q[c];
                }
            } );
        flow.prepareGhosts( flow.state() );
        cut::initializeVolumes( flow.state(), mesh );
        constexpr Scalar stop = 1.25e-7;
        flow.evolve( stop, cfg.cfl, cfg.output, 512 );
        REQUIRE( flow.time() == stop );

        const auto state =
            Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(), u );
        Scalar peak = 0;
        for ( int b = 0; b < mesh.numLocalBlocks(); ++b )
            for ( int i = own.min( 1 ); i < own.max( 1 ); ++i )
                for ( int j = own.min( 2 ); j < own.max( 2 ); ++j )
                {
                    const Scalar a = state( b, i, j, C::alpha );
                    if ( a == 0 )
                        continue;
                    Scalar q[n], w[n];
                    for ( int c = 0; c < n; ++c )
                        q[c] = state( b, i, j, c ) / a;
                    M::phasePrimitive( q, w, params.liquid );
                    peak = std::max( peak, std::abs( w[n - 1] - pressure ) );
                }
        CHECK( peak < pulse );
    }
}
#endif

TEST_CASE( "A planar contact translates across mesh faces and block edges",
           "[sharp_cut_cell][advection][mpi]" )
{
    auto cfg = droplet();
    constexpr Scalar speed = 1.75;
    Scalar center = 1;
    Scalar radius = 3.98 / 12;
    Scalar stop = 1;
    int steps = 1;
    SECTION( "First face crossing within one RK step" ) {}
    SECTION( "Both cuts move beyond the original distance band" )
    {
        // Keep the transverse periodic spacing equal to dx, even when
        // each transverse direction has only one cell.
        cfg.high_corner.fill( 1. / 12 );
        cfg.high_corner[0] = 8;
        cfg.num_cells.fill( 1 );
        cfg.num_cells[0] = 96;
        cfg.amr.block_cells.fill( 1 );
        cfg.amr.block_cells[0] = 12;
        cfg.two_phase.center.fill( 1. / 24 );
        center = cfg.two_phase.center[0] = 4;
        radius = 14.98 / 12;
        stop = 12.37 / ( 12 * speed );
        steps = 512;
    }
    Flow flow( MPI_COMM_WORLD, cfg );
    const auto& mesh = flow.mesh();
    const auto params = flow.params();
    const auto low = mesh.blockLowCorners();
    const auto spacing = mesh.blockCellSizes();
    const auto u = flow.state().view();
    const int ng = mesh.haloWidth();
    const auto own = mesh.localGrid()->indexSpace(
        Cabana::Grid::Own(), Cabana::Grid::Cell(), Cabana::Grid::Local() );
    Kokkos::parallel_for(
        "moving_material_slab",
        Cabana::Grid::createExecutionPolicy( own, cut::ExecutionSpace{} ),
        KOKKOS_LAMBDA( int b, int i, int j, int k = 0 ) {
            const Scalar x = low( b, 0 ) + ( i - ng + 0.5 ) * spacing( b, 0 );
            mesh::component( u, b, i, j, k, C::phi ) =
                radius - Kokkos::abs( x - center );
            for ( int phase = 0; phase < 2; ++phase )
            {
                Scalar w[n]{}, q[n];
                w[0] = phase ? 1 : 5;
                w[1] = speed;
                w[n - 1] = 1;
                M::phaseConserved( w, q, params.phase( phase ) );
                for ( int c = 0; c < n; ++c )
                    mesh::component( u, b, i, j, k, c + phase * n ) = q[c];
            }
        } );
    flow.prepareGhosts( flow.state() );
    cut::initializeVolumes( flow.state(), mesh );
    const auto before = conservedVolumeIntegral<M>( mesh, flow.state() );
    flow.evolve( stop, cfg.cfl, cfg.output, steps );
    checkConservation( before,
                       conservedVolumeIntegral<M>( mesh, flow.state() ) );
    const Scalar shift = speed * flow.time();
    if ( steps == 1 )
        REQUIRE( shift > 4. / 12 - radius );
    else
    {
        REQUIRE( flow.time() == stop );
        REQUIRE( 12 * shift > multiphase::sharp::DistanceBand::radius );
    }
    const auto h =
        Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(), u );
    const auto corner = mesh.blockLowCorners<Kokkos::HostSpace>();
    Scalar worst = 0;
    for ( int b = 0; b < mesh.numLocalBlocks(); ++b )
        for ( int i = own.min( 1 ); i < own.max( 1 ); ++i )
        {
            const Scalar x = corner( b, 0 ) + ( i - ng + 0.5 ) / 12;
            const Scalar a = std::clamp(
                0.5 + 12 * ( radius - std::abs( x - center - shift ) ), 0.,
                1. );
            Scalar q[M::ncons()], w[M::nprim()];
            for ( int c = 0; c < M::ncons(); ++c )
                q[c] = mesh::component( h, b, i, ng, ng, c );
            M::consToPrim( q, w, params );
            worst = std::max( worst, std::abs( q[C::alpha] - a ) );
            for ( int phase = 0; phase < 2; ++phase )
            {
                if ( M::fraction( a, phase ) == 0 )
                    continue;
                const auto* p = w + M::PrimitiveIndex::liquid + phase * n;
                worst = std::max( { worst, std::abs( p[0] - ( phase ? 1 : 5 ) ),
                                    std::abs( p[1] - speed ),
                                    std::abs( p[n - 1] - 1 ) } );
            }
        }
    CAPTURE( shift, worst );
    CHECK( worst < 2e-11 );
}

TEST_CASE( "Every full step restores signed distance only in the moving band",
           "[sharp_cut_cell][level_set][mpi]" )
{
    auto cfg = droplet();
    cfg.num_cells[0] = 72;
    cfg.high_corner[0] = 6;
    cfg.two_phase.center[0] = 3;
    cfg.eos_params.reinitialization_steps = 2;
    REQUIRE( cfg.eos_params.reinitialization_interval == 1 );
    Flow flow( MPI_COMM_WORLD, cfg );
    const auto& mesh = flow.mesh();
    const auto u = flow.state().view();
    const auto own = mesh.localGrid()->indexSpace(
        Cabana::Grid::Own(), Cabana::Grid::Cell(), Cabana::Grid::Local() );
    // Uniform rescaling leaves every zero crossing in its original place.
    for ( int step = 1; step <= 2; ++step )
    {
        Kokkos::parallel_for(
            "stretch_signed_distance",
            Cabana::Grid::createExecutionPolicy( own, cut::ExecutionSpace{} ),
            KOKKOS_LAMBDA( int b, int i, int j, int k = 0 ) {
                mesh::component( u, b, i, j, k, C::phi ) *= 1.15;
            } );
        const auto before = Kokkos::create_mirror( u );
        Kokkos::deep_copy( before, u );
        flow.evolve( 1, cfg.cfl, cfg.output, step );
        const auto after =
            Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(), u );
        int counts[3]{};
        Scalar max_change = 0;
        for ( int b = 0; b < mesh.numLocalBlocks(); ++b )
            for ( int k = firstK( own ); k < pastLastK( own ); ++k )
                for ( int j = own.min( 2 ); j < own.max( 2 ); ++j )
                    for ( int i = own.min( 1 ); i < own.max( 1 ); ++i )
                    {
                        const Scalar phi =
                            mesh::component( before, b, i, j, k, C::phi );
                        const Scalar next =
                            mesh::component( after, b, i, j, k, C::phi );
                        const Scalar a =
                            mesh::component( before, b, i, j, k, C::alpha );
                        const Scalar v =
                            mesh::component( after, b, i, j, k, C::alpha );
                        if ( std::abs( phi ) > 1.2 && phi == next )
                            ++counts[0];
                        if ( phi < -0.28 && phi > -0.54 && next - phi > 1.e-4 )
                            ++counts[1];
                        if ( a > 0 && a < 1 )
                            ++counts[2];
                        max_change = std::max( max_change, std::abs( a - v ) );
                        if ( std::abs( phi ) > 1.2 )
                            max_change =
                                std::max( max_change, std::abs( next - phi ) );
                    }
        MPI_Allreduce( MPI_IN_PLACE, counts, 3, MPI_INT, MPI_SUM,
                       MPI_COMM_WORLD );
        CHECK( counts[0] > 0 );
        CHECK( counts[1] > 0 );
        CHECK( counts[2] > 0 );
        CHECK( max_change < 2e-12 );
    }
}

TEST_CASE( "Stationary curved contact preserves the cut and both pressures",
           "[sharp_cut_cell][equilibrium]" )
{
    auto cfg = droplet();
    cfg.eos_params.reinitialization_interval = 1;
    Flow flow( MPI_COMM_WORLD, cfg );
    const auto before = conservedVolumeIntegral<M>( flow.mesh(), flow.state() );
    REQUIRE( before[C::alpha] > 0 );
    REQUIRE( before[0] == Catch::Approx( 5 * before[C::alpha] ) );
    flow.run();
    REQUIRE( flow.stepCount() == cfg.max_steps );
    const auto after = conservedVolumeIntegral<M>( flow.mesh(), flow.state() );
    checkConservation( before, after );
    CHECK( after[C::alpha] ==
           Catch::Approx( before[C::alpha] ).epsilon( 1e-13 ) );
    auto u = Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(),
                                                  flow.state().view() );
    const auto own =
        flow.state().indexSpace( Cabana::Grid::Own(), Cabana::Grid::Local() );
    Scalar error = 0;
    for ( int b = 0; b < flow.mesh().numLocalBlocks(); ++b )
        for ( int k = firstK( own ); k < pastLastK( own ); ++k )
            for ( int j = own.min( 2 ); j < own.max( 2 ); ++j )
                for ( int i = own.min( 1 ); i < own.max( 1 ); ++i )
                {
                    Scalar q[M::ncons()], w[M::nprim()];
                    for ( int c = 0; c < M::ncons(); ++c )
                        q[c] = mesh::component( u, b, i, j, k, c );
                    M::consToPrim( q, w, cfg.eos_params );
                    for ( int phase = 0; phase < 2; ++phase )
                    {
                        if ( M::fraction( q[C::alpha], phase ) == 0 )
                            continue;
                        const auto* p =
                            w + M::PrimitiveIndex::liquid + phase * n;
                        for ( int c = 1; c < n; ++c )
                            error = std::max(
                                error, std::abs( p[c] - ( c == n - 1 ) ) );
                    }
                }
    CHECK( error < 5.e-12 );
}

//---------------------------------------------------------------------------//
TEST_CASE( "A moving material cut conserves partial masses and total work on "
           "adaptive leaves",
           "[sharp_cut_cell][amr][mpi]" )
{
    auto cfg = droplet();
    cfg.num_cells[0] = 96;
    cfg.high_corner[0] = 8;
    cfg.two_phase.center[0] = 4;
    cfg.two_phase.velocity[0] = 0.43;
    cfg.two_phase.velocity[1] = -0.085;
    if constexpr ( Dim == 2 )
        cfg.two_phase.strain_rate = 0.6;
    cfg.amr.enabled = true;
    cfg.amr.max_level = 1;
    cfg.amr.safety_zone = 0;
    cfg.amr.regrid_interval = 2;
    cfg.amr.order = Cabana::Grid::AdaptiveBlockOrder::Hilbert;
    Flow flow( MPI_COMM_WORLD, cfg );
    const auto blocks = flow.mesh().numGlobalBlocks();
    REQUIRE( blocks > 8 );
    REQUIRE( blocks < 8 * ( 1 << Dim ) );
    const auto before = conservedVolumeIntegral<M>( flow.mesh(), flow.state() );
    flow.run();
    REQUIRE( flow.stepCount() == cfg.max_steps );
    const auto after = conservedVolumeIntegral<M>( flow.mesh(), flow.state() );
    checkConservation( before, after );
    // Explicitly exercise refinement and conservative restriction, including
    // repartitioning and protection of the material-interface stencil.
    using Flag = Cabana::Grid::RefineFlag;
    REQUIRE( flow.regridWithFlags(
        std::vector<Flag>( flow.mesh().numLocalBlocks(), Flag::Refine ) ) );
    CHECK( flow.mesh().numGlobalBlocks() == 8 * ( 1 << Dim ) );
    REQUIRE( flow.regridWithFlags(
        std::vector<Flag>( flow.mesh().numLocalBlocks(), Flag::Derefine ) ) );
    CHECK( flow.mesh().numGlobalBlocks() > 8 );
    CHECK( flow.mesh().numGlobalBlocks() < 8 * ( 1 << Dim ) );
    flow.evolve( 1, cfg.cfl, cfg.output, cfg.max_steps + 1 );
    checkConservation(
        before, conservedVolumeIntegral<M>( flow.mesh(), flow.state() ) );
}

TEST_CASE( "Either material can use the equilibrium table in the Euler update",
           "[sharp_cut_cell][eos]" )
{
    using Sn = model::eos::Feos;
    const auto table = Sn::load( HELIOSK_SOURCE_DIR "/data/feos/sn_pte.bin" );
    const Scalar pressure = Sn::pressureAtTemperature( 5, 32000, table );
    for ( int phase : { 0, 1, 2 } )
    {
        CAPTURE( phase );
        auto cfg = droplet();
        if ( phase != 1 )
        {
            cfg.eos_params.liquid.law = EOSType::Law::Feos;
            cfg.eos_params.liquid.table = table;
        }
        if ( phase != 0 )
        {
            cfg.eos_params.gas.law = EOSType::Law::Feos;
            cfg.eos_params.gas.table = table;
        }
        cfg.two_phase.liquid_density = cfg.two_phase.gas_density = 5;
        cfg.two_phase.pressure = pressure;
        cfg.two_phase.velocity[0] = 20;
        cfg.max_steps = 2;
        Flow flow( MPI_COMM_WORLD, cfg );
        const auto before =
            conservedVolumeIntegral<M>( flow.mesh(), flow.state() );
        flow.run();
        REQUIRE( flow.stepCount() == cfg.max_steps );
        checkConservation(
            before, conservedVolumeIntegral<M>( flow.mesh(), flow.state() ) );
    }
}

TEST_CASE( "Material laws and the distance sweeps are checked at input",
           "[sharp_cut_cell][io][level_set]" )
{
    auto input = YAML::LoadFile(
        Dim == 2 ? HELIOSK_SOURCE_DIR "/examples/shock_droplet_cut_2d.yaml"
                 : HELIOSK_SOURCE_DIR "/examples/moving_cut_drop_3d.yaml" );
    auto phases = input["multiphase"];
    const auto read = [&]
    { return io::parseInputString( YAML::Dump( input ) ); };
    REQUIRE( read().eos_params.reinitialization_interval == 1 );
    SECTION( "Distance must be restored after every completed step" )
    {
        for ( int interval : { 0, 2, 50 } )
        {
            phases["reinitialization_interval"] = interval;
            CHECK_THROWS_AS( read(), std::runtime_error );
        }
        phases["reinitialization_interval"] = 1;
        phases["reinitialization_steps"] = 0;
        CHECK_THROWS_AS( read(), std::runtime_error );
        phases.remove( "reinitialization_interval" );
        phases.remove( "reinitialization_steps" );
        CHECK( read().eos_params.reinitialization_interval == 1 );
        CHECK( read().eos_params.reinitialization_steps > 0 );
    }
    SECTION( "The ideal limit has zero pressure offset" )
    {
        auto gas = phases["gas"];
        gas["eos"] = "ideal_gas";
        gas["pressure_offset"] = 1;
        CHECK_THROWS_AS( read(), std::runtime_error );
        gas["pressure_offset"] = 0;
        CHECK( read().eos_params.gas.law == EOSType::Law::IdealGas );
        gas["eos"] = "unknown";
        CHECK_THROWS_AS( read(), std::runtime_error );
    }
    SECTION( "Thermodynamic parameters may not be mixed across EOS laws" )
    {
        phases["liquid"]["eos"] = "feos";
        CHECK_THROWS_AS( read(), std::runtime_error );
        phases["liquid"]["table"] = HELIOSK_SOURCE_DIR "/data/feos/sn_pte.bin";
        CHECK_THROWS_AS( read(), std::runtime_error );
        phases["liquid"].remove( "gamma" );
        phases["liquid"].remove( "pressure_offset" );
        using Sn = model::eos::Feos;
        const auto table =
            Sn::load( HELIOSK_SOURCE_DIR "/data/feos/sn_pte.bin" );
        phases["droplet"]["liquid_density"] = 5;
        phases["droplet"]["pressure"] =
            Sn::pressureAtTemperature( 5, 32000, table );
        CHECK( read().eos_params.liquid.law == EOSType::Law::Feos );
    }
}

#if defined( KOKKOS_ENABLE_CUDA ) && CUDART_VERSION >= 12040
TEST_CASE( "CUDA graph replay follows the moving cut and distance sweeps",
           "[sharp_cut_cell][cuda_graph]" )
{
    int ranks = 0;
    MPI_Comm_size( MPI_COMM_WORLD, &ranks );
    if ( ranks != 1 )
        SKIP( "Conditional SSPRK3 replay requires one rank" );
    auto cfg = droplet();
    cfg.two_phase.velocity[0] = 0.65;
    cfg.two_phase.velocity[1] = -0.15;
    cfg.eos_params.reinitialization_steps = 4;
    cfg.amr.cuda_graph = false;
    Flow ordinary( MPI_COMM_WORLD, cfg );
    cfg.amr.cuda_graph = true;
    Flow replay( MPI_COMM_WORLD, cfg );
    const Scalar stop = 4.25 * ordinary.computeDt( cfg.cfl );
    ordinary.evolve( stop, cfg.cfl, cfg.output, 8 );
    replay.evolve( stop, cfg.cfl, cfg.output, 8 );
    REQUIRE( replay.time() == stop );
    REQUIRE( replay.stepCount() >= 3 );
    REQUIRE( replay.stepCount() == ordinary.stepCount() );
    const auto a = Kokkos::create_mirror_view_and_copy(
        Kokkos::HostSpace{}, ordinary.state().view() );
    const auto b = Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace{},
                                                        replay.state().view() );
    const auto own = replay.mesh().localGrid()->indexSpace(
        Cabana::Grid::Own(), Cabana::Grid::Cell(), Cabana::Grid::Local() );
    Scalar error = 0;
    for ( int block = 0; block < replay.mesh().numLocalBlocks(); ++block )
        for ( int k = firstK( own ); k < pastLastK( own ); ++k )
            for ( int j = own.min( 2 ); j < own.max( 2 ); ++j )
                for ( int i = own.min( 1 ); i < own.max( 1 ); ++i )
                    for ( int c = 0; c < M::ncons(); ++c )
                    {
                        const auto expected =
                            mesh::component( a, block, i, j, k, c );
                        const auto observed =
                            mesh::component( b, block, i, j, k, c );
                        error =
                            std::max( error, std::abs( observed - expected ) );
                    }
    CHECK( error < 1e-11 );
}
#endif
#if HELIOSK_DIM == 2
TEST_CASE( "The incident Mach 2 shock is in the gas alone",
           "[sharp_cut_cell][initial_conditions]" )
{
    const auto cfg = io::loadInputFile( HELIOSK_SOURCE_DIR
                                        "/examples/shock_droplet_cut_2d.yaml" );
    REQUIRE( cfg.eos_params.gas.law == EOSType::Law::StiffenedGas );
    REQUIRE( cfg.eos_params.liquid.law == EOSType::Law::StiffenedGas );
    REQUIRE( cfg.eos_params.gas.pressure_offset == 0 );
    REQUIRE( cfg.eos_params.liquid.pressure_offset == 6e8 );
    initial_conditions::TwoPhaseDroplet<M> drop( cfg.two_phase );
    for ( const auto x : { 0.001, 0.0021 } )
    {
        Scalar q[M::ncons()], w[n];
        drop( { x, 0.002 }, {}, q, cfg.eos_params );
        M::phasePrimitive( q + n, w, cfg.eos_params.gas );
        const bool downstream = x < 0.002;
        CHECK( w[0] == Catch::Approx( downstream ? 1.225 * 8 / 3 : 1.225 ) );
        CHECK( w[1] == Catch::Approx(
                           downstream ? 1.25 * std::sqrt( 1.4 * 101325 / 1.225 )
                                      : 0 ) );
        CHECK( w[2] == 0 );
        CHECK( w[3] == Catch::Approx( downstream ? 455962.5 : 101325 ) );
    }
}
#endif
} // namespace material_cut
} // namespace test
} // namespace heliosk

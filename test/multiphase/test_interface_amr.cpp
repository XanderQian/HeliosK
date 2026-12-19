/*! \file test_interface_amr.cpp
    \brief Capillary balance and conservative metal heating on adaptive meshes.
*/
#if defined( HELIOSK_MODEL_TWO_PHASE ) && HELIOSK_DIM == 2

#include "finite_volume/flux_divergence.hpp"
#include "initial_conditions/cell_state.hpp"
#include "solver/compressible_flow.hpp"
#include <algorithm>
#include <array>
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <limits>

namespace heliosk
{
namespace interface_test
{
using M = ModelType;

io::SimulationInput capillaryInput()
{
    io::SimulationInput input;
    input.case_name = "two_phase_droplet";
    // Keep four blocks per axis and at least one coarse corner outside
    // the protected interface stencil even with five ghost layers.
    constexpr int block = two_phase_halo_width > 2 ? 16 : 8;
    input.num_cells.fill( 4 * block );
    input.periodic.fill( true );
    input.amr.enabled = true;
    input.amr.max_level = 1;
    input.amr.block_cells.fill( block );
    input.amr.safety_zone = 0;
    input.amr.regrid_interval = 2;
    input.amr.refine_threshold = 0.99;
    input.amr.derefine_threshold = 0.5;
    input.eos_params.liquid.gamma = 4.4;
    input.eos_params.liquid.pressure_offset = 6.0;
    input.eos_params.interface_width = 1.0 / 64.0;
    input.eos_params.surface_tension = 0.01;
    input.two_phase.center.fill( 0.5 );
    input.two_phase.radius = 0.2;
    input.two_phase.liquid_density = 1000.0;
    input.two_phase.gas_density = 1.0;
    input.two_phase.pressure = 2.0;
    input.max_time = 0.004;
    input.cfl = 0.2;
    input.output.plot_interval = 0;
    return input;
}

std::array<Scalar, 3> materialTotals( const solver::CompressibleFlow& solver )
{
    const auto u = Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(),
                                                        solver.state().view() );
    const auto dx = solver.mesh().blockCellSizes<Kokkos::HostSpace>();
    const auto shape = solver.mesh().blockCells();
    const int ng = solver.mesh().haloWidth();
    std::array<Scalar, 3> local{}, global{};
    const int components[3] = { M::ConservedIndex::rho,
                                M::ConservedIndex::liquid_mass,
                                M::ConservedIndex::E };
    for ( int b = 0; b < solver.mesh().numLocalBlocks(); ++b )
        for ( int i = ng; i < ng + shape[0]; ++i )
            for ( int j = ng; j < ng + shape[1]; ++j )
                for ( int c = 0; c < 3; ++c )
                    local[c] +=
                        u( b, i, j, components[c] ) * dx( b, 0 ) * dx( b, 1 );
    MPI_Allreduce( local.data(), global.data(), 3, MPI_DOUBLE, MPI_SUM,
                   solver.mesh().globalGrid()->comm() );
    return global;
}

Scalar depositedPower( const solver::CompressibleFlow& solver,
                       const laser::EnergyDeposition& heating )
{
    const auto q = Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(),
                                                        heating.diagnostics() );
    const auto dx = solver.mesh().blockCellSizes<Kokkos::HostSpace>();
    Scalar local = 0.0, global;
    for ( int b = 0; b < solver.mesh().numLocalBlocks(); ++b )
        for ( std::size_t n = 0; n < q.extent( 1 ); ++n )
            local += q( b, n, 0 ) * dx( b, 0 ) * dx( b, 1 );
    MPI_Allreduce( &local, &global, 1, MPI_DOUBLE, MPI_SUM,
                   solver.mesh().globalGrid()->comm() );
    return global;
}

struct LiquidSlab
{
    using ModelType = M;
    KOKKOS_INLINE_FUNCTION void
    operator()( const Kokkos::Array<Scalar, Dim>& x,
                const Kokkos::Array<Scalar, Dim>&, Scalar* u,
                const M::Params& params ) const noexcept
    {
        const Scalar alpha =
            multiphase::liquidIndicator( 0.5 - x[0], params.interface_width );
        Scalar p[M::nprim()]{};
        p[M::PrimitiveIndex::rho] = 1000.0 * alpha + 1.0 - alpha;
        p[M::PrimitiveIndex::liquid_mass_fraction] =
            1000.0 * alpha / p[M::PrimitiveIndex::rho];
        p[M::PrimitiveIndex::alpha] = alpha;
        p[M::PrimitiveIndex::p] = 2.0;
        M::primToCons( p, u, params );
    }
};

template <int Dir>
void setLaplaceFlux( const solver::CompressibleFlow& solver,
                     solver::CompressibleFlow::FaceFluxes& flux )
{
    auto& field = flux.flux<Dir>();
    Kokkos::deep_copy( field.view(), 0.0 );
    const auto face = field.view();
    const auto u = solver.state().view();
    const auto params = solver.params();
    const Scalar curvature = 1.0 / 0.2, ambient = 2.0;
    const auto owned = solver.mesh().localGrid()->indexSpace(
        Cabana::Grid::Own(), Cabana::Grid::Face<Dir>(), Cabana::Grid::Local() );
    Kokkos::parallel_for(
        "prescribed_laplace_pressure",
        Cabana::Grid::createExecutionPolicy( owned,
                                             Kokkos::DefaultExecutionSpace() ),
        KOKKOS_LAMBDA( int b, int i, int j ) {
            const Scalar alpha =
                0.5 * ( u( b, i - ( Dir == 0 ), j - ( Dir == 1 ),
                           M::ConservedIndex::alpha ) +
                        u( b, i, j, M::ConservedIndex::alpha ) );
            face( b, i, j, M::ncons() + 1 ) =
                params.surface_tension * curvature * alpha;
            face( b, i, j, M::ncons() + 2 ) =
                params.surface_tension * curvature;
            face( b, i, j, M::ConservedIndex::rhou + Dir ) =
                ambient + params.surface_tension * curvature * alpha;
        } );
}
} // namespace interface_test
} // namespace heliosk

using namespace heliosk;

TEST_CASE( "Capillary AMR resolves the interface and conserves material "
           "through regrids",
           "[multiphase][amr][surface_tension][mpi]" )
{
    auto input = interface_test::capillaryInput();
    solver::CompressibleFlow solver( MPI_COMM_WORLD, input );
    int low = 100, high = -1;
    for ( int b = 0; b < solver.mesh().numGlobalBlocks(); ++b )
    {
        const int level = solver.mesh().globalGrid()->globalLeaf( b ).level;
        low = std::min( low, level );
        high = std::max( high, level );
    }
    REQUIRE( low == 0 );
    REQUIRE( high == 1 );
    const auto before = interface_test::materialTotals( solver );
    solver.run();
    const auto after = interface_test::materialTotals( solver );
    CHECK( solver.time() == Catch::Approx( input.max_time ) );
    for ( int c = 0; c < 2; ++c )
        CHECK( after[c] == Catch::Approx( before[c] ).epsilon( 1e-11 ) );
    std::vector<Cabana::Grid::RefineFlag> flags(
        solver.mesh().numLocalBlocks(), Cabana::Grid::RefineFlag::Derefine );
    REQUIRE( solver.regridWithFlags( flags ) );
    const auto coarse = interface_test::materialTotals( solver );
    for ( int c = 0; c < 3; ++c )
        CHECK( coarse[c] == Catch::Approx( after[c] ).epsilon( 1e-11 ) );
    REQUIRE( solver.regrid() );
    const auto refined = interface_test::materialTotals( solver );
    for ( int c = 0; c < 3; ++c )
        CHECK( refined[c] == Catch::Approx( after[c] ).epsilon( 1e-11 ) );
}

TEST_CASE( "Synchronized capillary force cancels Laplace pressure across "
           "coarse fine faces",
           "[multiphase][amr][surface_tension][mpi]" )
{
    using M = ModelType;
    const auto input = interface_test::capillaryInput();
    solver::CompressibleFlow solver( MPI_COMM_WORLD, input );
    solver::CompressibleFlow::FaceFluxes flux( solver.mesh().localGrid() );
    interface_test::setLaplaceFlux<0>( solver, flux );
    interface_test::setLaplaceFlux<1>( solver, flux );
    flux.synchronize();
    ConservedField rhs( "laplace_balance", solver.mesh().localGrid() );
    Kokkos::deep_copy( rhs.view(), 0.0 );
    const auto fx = flux.flux<0>().view(), fy = flux.flux<1>().view();
    const auto r = rhs.view();
    const auto inv_dx = solver.mesh().blockInvCellSizes<MemorySpace>();
    const auto owned = solver.mesh().localGrid()->indexSpace(
        Cabana::Grid::Own(), Cabana::Grid::Cell(), Cabana::Grid::Local() );
    Kokkos::parallel_for(
        "laplace_pressure_gradient",
        Cabana::Grid::createExecutionPolicy( owned,
                                             Kokkos::DefaultExecutionSpace() ),
        KOKKOS_LAMBDA( int b, int i, int j ) {
            r( b, i, j, M::ConservedIndex::rhou ) =
                -( fx( b, i + 1, j, M::ConservedIndex::rhou ) -
                   fx( b, i, j, M::ConservedIndex::rhou ) ) *
                inv_dx( b, 0 );
            r( b, i, j, M::ConservedIndex::rhou + 1 ) =
                -( fy( b, i, j + 1, M::ConservedIndex::rhou + 1 ) -
                   fy( b, i, j, M::ConservedIndex::rhou + 1 ) ) *
                inv_dx( b, 1 );
        } );
    multiphase::addSurfaceTensionRhs( solver.state(), rhs, flux, solver.mesh(),
                                      solver.params() );
    const auto host =
        Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(), r );
    const int ng = solver.mesh().haloWidth();
    for ( int b = 0; b < solver.mesh().numLocalBlocks(); ++b )
        for ( int i = ng; i < ng + solver.mesh().blockCells()[0]; ++i )
            for ( int j = ng; j < ng + solver.mesh().blockCells()[1]; ++j )
                for ( int d = 0; d < 2; ++d )
                    CHECK( std::abs(
                               host( b, i, j, M::ConservedIndex::rhou + d ) ) <
                           1e-11 );
}

TEST_CASE( "Metal surface power and carried deposition are conservative on "
           "both coarse fine crossings",
           "[multiphase][amr][metal_optics][laser][mpi]" )
{
    auto input = interface_test::capillaryInput();
    input.eos_params.surface_tension = 0.0;
    input.eos_params.interface_width = 0.025;
    input.amr.refine_threshold = 1e6;
    input.amr.derefine_threshold = 0.0;
    input.amr.regrid_interval = 0;
    input.periodic.fill( false );
    input.boundaries.types.fill( boundary::Condition::ZeroGradient );
    solver::CompressibleFlow solver( MPI_COMM_WORLD, input );
    initial_conditions::initializeCase( solver.mesh(), solver.state(),
                                        solver.params(),
                                        interface_test::LiquidSlab{} );
    solver.prepareGhosts( solver.state() );
    laser::LaserConfig cfg;
    cfg.enabled = true;
    cfg.metal_optics = { true, 3.92, 8.65, 1.064e-6 };
    laser::Pulse pulse;
    pulse.type = "flat_top";
    pulse.peak_power = 1000.0;
    pulse.end = 1.0;
    cfg.pulses.push_back( pulse );
    laser::Beam beam;
    beam.wavelength = 1.064e-6;
    beam.num_rays = 32;
    beam.lens_position = { -0.1, 0.5 };
    beam.target_position = { 0.5, 0.5 };
    beam.lens_semi_axes = { 0.2 };
    beam.target_semi_axes = { 0.2 };
    cfg.beams.push_back( beam );
    laser::EnergyDeposition heating( cfg );
    const Scalar expected =
        1000.0 * ( 1.0 - laser::metalReflectance( 1.0, 3.92, 8.65 ) );
    for ( int side = 0; side < 2; ++side )
    {
        std::vector<Cabana::Grid::RefineFlag> flags(
            solver.mesh().numLocalBlocks(), Cabana::Grid::RefineFlag::Keep );
        for ( int b = 0; b < solver.mesh().numLocalBlocks(); ++b )
            if ( ( solver.mesh().globalGrid()->localLeaf( b ).coord[0] >= 2 ) ==
                 ( side == 0 ) )
                flags[b] = Cabana::Grid::RefineFlag::Refine;
        REQUIRE( solver.regridWithFlags( flags ) );
        const auto audit = heating.trace( solver.state(), solver.mesh(),
                                          solver.params(), 0.0, 1e-8 );
        CHECK( audit.deposited == Catch::Approx( expected ).epsilon( 1e-11 ) );
        CHECK( audit.relative_error < 1e-12 );
        CHECK( interface_test::depositedPower( solver, heating ) ==
               Catch::Approx( expected ).epsilon( 1e-11 ) );
        flags.assign( solver.mesh().numLocalBlocks(),
                      Cabana::Grid::RefineFlag::Derefine );
        REQUIRE( solver.regridWithFlags( flags ) );
        heating.refresh( solver.state(), solver.mesh(), solver.params() );
        CHECK( interface_test::depositedPower( solver, heating ) ==
               Catch::Approx( expected ).epsilon( 1e-11 ) );
    }
    const auto before = interface_test::materialTotals( solver );
    heating.deposit( solver.state(), solver.mesh(), solver.params(), 0.0, 1e-8,
                     1, [&solver]( auto& state )
                     { solver.prepareGhosts( state ); } );
    const auto after = interface_test::materialTotals( solver );
    for ( int c = 0; c < 2; ++c )
        CHECK( after[c] == Catch::Approx( before[c] ).epsilon( 1e-12 ) );
    CHECK( after[2] - before[2] ==
           Catch::Approx( 1e-8 * expected ).epsilon( 1e-7 ) );
}

#endif // end two-phase 2D

//---------------------------------------------------------------------------//
/*! \file test_axisymmetric.cpp
    \brief Annular balances, viscous stress, material curvature and ray weights.
*/
#if HELIOSK_DIM == 2
#include "../mesh/conserved_integral.hpp"
#include "finite_volume/flux_divergence.hpp"
#include "solver/compressible_flow.hpp"

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <numbers>

namespace heliosk
{
namespace test
{

TEST_CASE( "Coaxial rays integrate a circular aperture",
           "[axisymmetric][laser]" )
{
    laser::Beam beam;
    beam.num_rays = 64;
    beam.lens_position = { 1, 0 };
    beam.target_position = { 0, 0 };
    beam.lens_semi_axes = { 2 };
    beam.target_semi_axes = { 2 };
    const auto rays = laser::incidentRays( beam, 0, 1, true );
    REQUIRE( rays.size() == 64 );
    Scalar total = 0, moment = 0;
    for ( const auto& ray : rays )
    {
        REQUIRE( ray.origin[1] > 0 );
        REQUIRE( ray.origin[1] < 2 );
        total += ray.weight;
        moment += ray.weight * ray.origin[1] * ray.origin[1];
    }
    REQUIRE( total == Catch::Approx( 1 ) );
    REQUIRE( moment == Catch::Approx( 2 ) );
    beam.target_position[1] = 0.2;
    REQUIRE( laser::incidentRays( beam, 0, 1, true ).empty() );
}

#if !defined( HELIOSK_MODEL_TWO_PHASE ) &&                                     \
    !defined( HELIOSK_MODEL_SHARP_INTERFACE )
TEST_CASE( "Radial expansion includes the hoop strain at the axis",
           "[axisymmetric][equation]" )
{
    using Gas = model::NavierStokesModel<model::eos::IdealGas>;
    using Sound = hydro::Adiabatic<Gas>;
    using Flux = riemann::HLLC<Gas, riemann::PVRS<Gas, Sound>>;
    FlowMesh mesh( MPI_COMM_WORLD, { 0, 0 }, { 1, 1 }, { 32, 32 }, {}, 4, 0,
                   { 16, 16 }, { true, true },
                   Cabana::Grid::AdaptiveBlockOrder::Morton, true );
    ConservedField state( "expansion", mesh.localGrid() );
    ConservedField rhs( "dilatation", mesh.localGrid() );
    finite_volume::FaceFlux<ConservedField> faces( mesh.localGrid() );
    Gas::Params params;
    params.gamma = 1.4;
    params.shear_viscosity = 0.03;
    params.bulk_viscosity = 0.01;
    auto u = Kokkos::create_mirror_view( state.view() );
    const auto low = mesh.blockLowCorners<Kokkos::HostSpace>();
    const int ng = mesh.haloWidth();
    constexpr Scalar a = 0.25;
    for ( int b = 0; b < mesh.numLocalBlocks(); ++b )
        for ( int i = 0; i < u.extent_int( 1 ); ++i )
            for ( int j = 0; j < u.extent_int( 2 ); ++j )
            {
                const Scalar r = low( b, 1 ) + ( j - ng + 0.5 ) / 32;
                const Scalar p[4] = { 1, 0, a * r, 1 };
                Scalar q[4];
                Gas::primToCons( p, q, params );
                for ( int m = 0; m < 4; ++m )
                    u( b, i, j, m ) = q[m];
            }
    Kokkos::deep_copy( state.view(), u );
    finite_volume::computeFluxBalance<Gas, hydro::Weno5JS, Flux>(
        rhs, state, faces, mesh, params );
    auto inviscid = Kokkos::create_mirror( rhs.view() );
    Kokkos::deep_copy( inviscid, rhs.view() );
    const auto rate = conservedVolumeIntegral<Gas>( mesh, rhs );
    REQUIRE( rate[0] ==
             Catch::Approx( -2 * std::numbers::pi * a ).margin( 1.e-11 ) );

    params.enabled = true;
    finite_volume::computeFluxBalance<Gas, hydro::Weno5JS, Flux>(
        rhs, state, faces, mesh, params );
    const auto viscous =
        Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(), rhs.view() );
    const Scalar stress =
        2 * a *
        ( Gas::shearViscosity( params ) + Gas::secondViscosity( params ) );
    for ( int b = 0; b < mesh.numLocalBlocks(); ++b )
        for ( int j = ng; j < ng + 16; ++j )
        {
            CAPTURE( b, j );
            REQUIRE( inviscid( b, ng, j, 0 ) ==
                     Catch::Approx( -2 * a ).margin( 1.e-11 ) );
            REQUIRE( viscous( b, ng, j, 2 ) - inviscid( b, ng, j, 2 ) ==
                     Catch::Approx( 0 ).margin( 1.e-11 ) );
            REQUIRE( viscous( b, ng, j, 3 ) - inviscid( b, ng, j, 3 ) ==
                     Catch::Approx( 2 * a * stress ).margin( 1.e-11 ) );
        }
}

TEST_CASE( "Annular mass and energy survive refinement, flux synchronization "
           "and coarsening",
           "[axisymmetric][amr]" )
{
    using Flag = Cabana::Grid::RefineFlag;
    FlowMesh mesh( MPI_COMM_WORLD, { 0, 0 }, { 1, 1 }, { 32, 32 }, {}, 4, 1,
                   { 8, 8 }, { true, true },
                   Cabana::Grid::AdaptiveBlockOrder::Hilbert, true );
    solver::CompressibleFlow::BoundaryConditions wall;
    wall.types.fill( boundary::Condition::Symmetry );
    amr::AmrConfig amr;
    amr.safety_zone = 0;
    amr.regrid_interval = 0;
    amr.cuda_graph = true;
    EOSParams params;
    params.gamma = 1.4;
    solver::CompressibleFlow flow( mesh, params, wall, amr );
    auto u = Kokkos::create_mirror_view( flow.state().view() );
    const auto low = mesh.blockLowCorners<Kokkos::HostSpace>();
    std::vector<Flag> flags( mesh.numLocalBlocks(), Flag::Keep );
    for ( int b = 0; b < mesh.numLocalBlocks(); ++b )
    {
        if ( low( b, 0 ) < 0.25 )
            flags[b] = Flag::Refine;
        for ( int i = 4; i < 12; ++i )
            for ( int j = 4; j < 12; ++j )
            {
                const Scalar r = low( b, 1 ) + ( j - 3.5 ) / 32;
                const Scalar z = low( b, 0 ) + ( i - 3.5 ) / 32;
                const Scalar p[4] = { 1 + r, z * ( 1 - z ) * r, 0, 1 + r };
                Scalar q[4];
                ModelType::primToCons( p, q, params );
                for ( int m = 0; m < 4; ++m )
                    u( b, i, j, m ) = q[m];
            }
    }
    Kokkos::deep_copy( flow.state().view(), u );
    const auto initial =
        conservedVolumeIntegral<ModelType>( mesh, flow.state() );
    const auto conserved = [&]()
    {
        const auto q =
            conservedVolumeIntegral<ModelType>( flow.mesh(), flow.state() );
        REQUIRE( q[0] == Catch::Approx( initial[0] ).epsilon( 1.e-12 ) );
        REQUIRE( q[3] == Catch::Approx( initial[3] ).epsilon( 1.e-12 ) );
    };
    REQUIRE( flow.regridWithFlags( flags ) );
    REQUIRE( flow.mesh().numGlobalBlocks() == 28 );
    conserved();
    flow.evolve( 0.1, 0.15, {}, 4 );
    REQUIRE( flow.stepCount() == 4 );
    conserved();
    flags.assign( flow.mesh().numLocalBlocks(), Flag::Derefine );
    REQUIRE( flow.regridWithFlags( flags ) );
    REQUIRE( flow.mesh().numGlobalBlocks() == 16 );
    conserved();
}

TEST_CASE( "The origin is a stationary symmetry plane",
           "[axisymmetric][input]" )
{
    auto input = io::parseInputString(
        "case: sod\ntime: {max_steps: 2}\nmesh: {coordinates: axisymmetric}" );
    CHECK( input.axisymmetric );
    CHECK( input.boundaries.types[boundary::faceIndex( 1, 0 )] ==
           boundary::Condition::Symmetry );
    REQUIRE_THROWS(
        io::parseInputString( "case: sod\ntime: {max_steps: 2}\nmesh: "
                              "{coordinates: axisymmetric, low: [0,1]}" ) );
    REQUIRE_THROWS( io::parseInputString(
        "case: sod\ntime: {max_steps: 2}\nmesh: {coordinates: "
        "axisymmetric}\nboundary: {y_lo: wall}" ) );
}
#else
TEST_CASE( "Both principal curvatures enter the spherical pressure jump",
           "[axisymmetric][multiphase]" )
{
    io::SimulationInput cfg;
    cfg.axisymmetric = true;
    cfg.case_name = "two_phase_droplet";
    cfg.boundaries.types.fill( boundary::Condition::ZeroGradient );
    cfg.boundaries.setFace( 1, 0, boundary::Condition::Symmetry );
    cfg.num_cells.fill( 32 );
    cfg.two_phase.center = { 0.5, 0 };
    cfg.two_phase.radius = 0.2;
    cfg.eos_params.surface_tension = 0.01;
#ifdef HELIOSK_MODEL_SHARP_INTERFACE
    cfg.amr.block_cells.fill( sharp_halo_width > 8 ? 16 : 8 );
#else
    cfg.amr.block_cells.fill( 8 );
    cfg.eos_params.interface_width = 0.02;
#endif
    const auto& p = cfg.eos_params;
    const auto& drop = cfg.two_phase;
    initial_conditions::TwoPhaseDroplet<ModelType> sphere( drop, true );
    Scalar q[ModelType::ncons()], primitive[ModelType::nprim()];
    sphere( { 0.5, 0 }, {}, q, p );
    ModelType::consToPrim( q, primitive, p );
    REQUIRE(
        primitive[ModelType::PrimitiveIndex::p] ==
        Catch::Approx( drop.pressure + 2 * p.surface_tension / drop.radius )
            .epsilon( 1.e-5 ) );

    constexpr Scalar h = 0.001;
    Kokkos::View<Scalar****, Kokkos::HostSpace> stencil( "sphere", 1, 3, 3,
                                                         ModelType::ncons() );
    for ( int i = 0; i < 3; ++i )
        for ( int j = 0; j < 3; ++j )
        {
            sphere( { 0.5 + ( i - 1 ) * h, drop.radius + ( j - 1 ) * h }, {}, q,
                    p );
            for ( int m = 0; m < ModelType::ncons(); ++m )
                stencil( 0, i, j, m ) = q[m];
        }
#ifdef HELIOSK_MODEL_SHARP_INTERFACE
    const Scalar curvature =
        multiphase::sharp::curvature( stencil, 0, 1, 1, h, h, drop.radius );
    CHECK( multiphase::sharp::liquidAreaFraction( 0, 0, 1, h, h, h / 2 ) ==
           Catch::Approx( 0.75 ) );
    CHECK( multiphase::sharp::liquidAreaFraction( 0, 0, -1, h, h, h / 2 ) ==
           Catch::Approx( 0.25 ) );
#else
    const Scalar curvature = multiphase::curvature2D(
        stencil, 0, 1, 1, h, h, p.interface_width, drop.radius );
#endif
    REQUIRE( curvature == Catch::Approx( 2 / drop.radius ).epsilon( 1.e-5 ) );
    solver::CompressibleFlow flow( MPI_COMM_WORLD, cfg );
    flow.evolve( 1, 0.1, {}, 3 );
    REQUIRE( flow.stepCount() == 3 );
    REQUIRE( flow.time() > 0 );
}
#endif
} // namespace test
} // namespace heliosk
#endif // HELIOSK_DIM == 2

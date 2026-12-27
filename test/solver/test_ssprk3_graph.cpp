//---------------------------------------------------------------------------//
/*!
  \file test_ssprk3_graph.cpp
  \brief Conditional execution and physical time limits on CUDA.
*/
#include <Kokkos_Core.hpp>
#ifdef KOKKOS_ENABLE_CUDA
#include <cuda_runtime.h>
#if CUDART_VERSION >= 12040

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "solver/ssprk3_graph.hpp"

TEST_CASE( "A failed Euler trial suppresses the remaining graph stages",
           "[run][cuda_graph][positivity]" )
{
    using namespace heliosk;
    int ranks = 0;
    MPI_Comm_size( MPI_COMM_WORLD, &ranks );
    if ( ranks != 1 )
        SKIP( "Conditional SSPRK3 replay is single-rank" );

    io::SimulationInput input;
#if defined( HELIOSK_MODEL_TWO_PHASE ) ||                                      \
    defined( HELIOSK_MODEL_SHARP_INTERFACE )
    // A pure liquid keeps the small, negative trial inside the mass and
    // volume fraction bounds before the second launch rejects it.
    input.case_name = "two_phase_droplet";
    input.two_phase.radius = 2;
#else
    input.case_name = "mach3_flow";
#endif
#ifdef HELIOSK_MODEL_SHARP_INTERFACE
    input.num_cells.fill( std::max( 8, sharp_halo_width ) );
#else
    input.num_cells.fill( 8 );
#endif
    input.periodic.fill( true );
    for ( int d = 0; d < static_cast<int>( Dim ); ++d )
        for ( int side = 0; side < 2; ++side )
            input.boundaries.setFace( d, side, boundary::Condition::Periodic );
    // The sharp solver can also reject an invalid ghost fluid before any
    // spatial rate is evaluated.
    constexpr int first = model::SharpInterface<ModelType> ? 0 : 1;
    for ( int reject = first; reject <= 3; ++reject )
    {
        CAPTURE( reject );
        solver::CompressibleFlow flow( MPI_COMM_WORLD, input );
        ConservedField stage( "stage", flow.mesh().localGrid() );
        ConservedField rhs( "rhs", flow.mesh().localGrid() );
#if defined( HELIOSK_MODEL_TWO_PHASE ) ||                                      \
    defined( HELIOSK_MODEL_SHARP_INTERFACE )
        Kokkos::deep_copy( stage.view(), flow.state().view() );
        flow.prepareGhosts( flow.state() );
        flow.prepareGhosts( stage );
#endif
        Kokkos::View<int, MemorySpace> calls( "evaluated_stages" );
        int recorded = 0;
        auto rate = [&]( ConservedField&, ConservedField& result, TimeStep,
                         const Kokkos::Cuda& exec )
        {
            // Fill the synthetic RHS in the counted kernel. On a cold CUDA
            // context, Kokkos' scalar deep_copy may initialize device symbols
            // on the legacy stream and invalidate conditional graph capture.
            auto values = result.view();
            const Scalar sink = ++recorded == reject ? -1.e6 : 0.0;
            Kokkos::parallel_for(
                "count_stage",
                Kokkos::RangePolicy<Kokkos::Cuda>( exec, 0, values.span() ),
                KOKKOS_LAMBDA( int n ) {
                    if ( n == 0 )
                        ++calls();
                    values.data()[n] = sink;
                } );
        };
        solver::SSPRK3Graph graph;
        REQUIRE_FALSE( graph.ready( flow.state() ) );
        REQUIRE( graph.ready( flow.state() ) );
        // The same large sink is admissible for a short clipped step.
        REQUIRE( graph.advance( flow, stage, rhs, rate, 0.4, 1.e-10 ) ==
                 1.e-10 );
#ifdef HELIOSK_MODEL_SHARP_INTERFACE
        if ( reject == 0 )
        {
            // The CFL reduction sees only the physical liquid. A negative
            // density in its inactive gas must stop replay before stage 1.
            const auto gas = Kokkos::subview(
                flow.state().view(), Kokkos::ALL, Kokkos::ALL, Kokkos::ALL,
                static_cast<int>( ModelType::ConservedIndex::gas ) );
            Kokkos::deep_copy( gas, Scalar( -1 ) );
            REQUIRE_THROWS_AS(
                graph.advance( flow, stage, rhs, rate, 0.4, 1.0 ),
                hydro::InadmissibleStep );
            CHECK( Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(),
                                                        calls )() == 3 );
            continue;
        }
#endif
        std::string message;
        try
        {
            graph.advance( flow, stage, rhs, rate, 0.4, 1.0 );
        }
        catch ( const hydro::InadmissibleStep& error )
        {
            message = error.what();
        }
        INFO( message );
        REQUIRE( message.find( "forward Euler step=0 stage=" +
                               std::to_string( reject ) ) !=
                 std::string::npos );
        CHECK( message.find( " cell=(" ) != std::string::npos );
        CHECK( recorded == 3 );
        CHECK( Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(),
                                                    calls )() == 3 + reject );
    }
}

#ifdef HELIOSK_MODEL_SHARP_INTERFACE
TEST_CASE( "SSPRK3 and CUDA replay propagate a negative liquid pressure pulse",
           "[solver][sharp_interface][cuda_graph][positivity]" )
{
    using namespace heliosk;
    int ranks = 0;
    MPI_Comm_size( MPI_COMM_WORLD, &ranks );
    if ( ranks != 1 )
        SKIP( "Conditional SSPRK3 replay is single-rank" );

    io::SimulationInput input;
    input.case_name = "two_phase_droplet";
    input.two_phase.radius = 4;
    input.num_cells.fill( 16 );
    input.amr.block_cells.fill( 16 );
    input.boundaries.types.fill( boundary::Condition::ZeroGradient );
    input.eos_params.liquid.gamma = 4.4;
    input.eos_params.liquid.pressure_offset = 6;
    Scalar reference = 0;
    for ( bool replay : { false, true } )
    {
        CAPTURE( replay );
        input.amr.cuda_graph = replay;
        solver::CompressibleFlow flow( MPI_COMM_WORLD, input );
        // The liquid fills the domain at rest. Change only its energy so
        // the inactive gas retains the positive ambient pressure.
        const auto energy = Kokkos::subview(
            flow.state().view(), Kokkos::ALL, Kokkos::ALL, Kokkos::ALL,
            static_cast<int>( ModelType::ConservedIndex::E ) );
        const int center = flow.mesh().haloWidth() + input.num_cells[0] / 2;
        const auto& liquid = flow.params().liquid;
        const Scalar rho = input.two_phase.liquid_density;
        using Gas = model::eos::StiffenedGas;
        Kokkos::deep_copy( energy, Gas::internalEnergy( rho, -1, liquid ) );
        Kokkos::deep_copy( Kokkos::subview( energy, 0, center, center ),
                           Gas::internalEnergy( rho, -1.25, liquid ) );

        // Warm up the ordinary step, capture, then replay a clipped step.
        constexpr Scalar cfl = 0.15;
        const Scalar stop = 2.5 * flow.computeDt( cfl );
        flow.evolve( stop, cfl, {}, 3 );
        REQUIRE( flow.stepCount() == 3 );
        REQUIRE( flow.time() == stop );

        const auto u = Kokkos::create_mirror_view_and_copy(
            Kokkos::HostSpace{}, flow.state().view() );
        Scalar q[ModelType::ncons()], p[ModelType::nprim()];
        for ( int c = 0; c < ModelType::ncons(); ++c )
            q[c] = u( 0, center, center, c );
        ModelType::consToPrim( q, p, flow.params() );
        using P = ModelType::PrimitiveIndex;
        CHECK( p[P::gas + P::p] == Catch::Approx( input.two_phase.pressure ) );
        CHECK( p[P::p] > -1.25 );
        CHECK( p[P::p] < 0 );
        CHECK( p[P::p] + liquid.pressure_offset > 0 );
        if ( replay )
            CHECK( p[P::p] == Catch::Approx( reference ).epsilon( 1.e-12 ) );
        else
            reference = p[P::p];
    }
}
#endif // end HELIOSK_MODEL_SHARP_INTERFACE

#if defined( HELIOSK_MODEL_TWO_PHASE ) ||                                      \
    defined( HELIOSK_MODEL_SHARP_INTERFACE )
#if HELIOSK_DIM == 2
TEST_CASE(
    "The capillary time limit is independent of the acoustic CFL on replay",
    "[solver][cuda_graph][capillary]" )
{
    using namespace heliosk;
    int ranks = 0;
    MPI_Comm_size( MPI_COMM_WORLD, &ranks );
    if ( ranks != 1 )
        SKIP( "Conditional SSPRK3 replay is single-rank" );

    io::SimulationInput input;
    input.case_name = "two_phase_droplet";
    input.num_cells.fill( 16 );
    input.boundaries.types.fill( boundary::Condition::ZeroGradient );
    input.eos_params.surface_tension = 1;
    input.eos_params.capillary_cfl = 0.01;
    solver::CompressibleFlow flow( MPI_COMM_WORLD, input );
    ConservedField stage( "stage", flow.mesh().localGrid() );
    ConservedField rhs( "rhs", flow.mesh().localGrid() );
    Kokkos::deep_copy( stage.view(), flow.state().view() );
    flow.prepareGhosts( stage );
    const auto stationary = []( ConservedField&, ConservedField& result,
                                TimeStep, const Kokkos::Cuda& exec )
    { Kokkos::deep_copy( exec, result.view(), Scalar( 0 ) ); };
    const Scalar capillary = flow.computeDt( 0.4 );
    REQUIRE( flow.computeDt( 0.2 ) == Catch::Approx( capillary ) );
    solver::SSPRK3Graph graph;
    REQUIRE_FALSE( graph.ready( flow.state() ) );
    for ( Scalar cfl : { 0.4, 0.2 } )
        CHECK( graph.advance( flow, stage, rhs, stationary, cfl, 1 ) ==
               Catch::Approx( capillary ).epsilon( 1.e-12 ) );
}
#endif // end HELIOSK_DIM == 2

TEST_CASE( "Two-material SSPRK3 replay follows an advancing interface across "
           "refinement and a clipped final step",
           "[solver][cuda_graph][amr]" )
{
    using namespace heliosk;
    int ranks = 0;
    MPI_Comm_size( MPI_COMM_WORLD, &ranks );
    if ( ranks != 1 )
        SKIP( "Conditional SSPRK3 replay is single-rank" );

    io::SimulationInput input;
    input.case_name = "two_phase_droplet";
#ifdef HELIOSK_MODEL_SHARP_INTERFACE
    constexpr int block_cells = std::max( 16, 2 * sharp_halo_width );
#else
    constexpr int block_cells = 16;
#endif
    input.num_cells.fill( ( Dim == 2 ? 4 : 2 ) * block_cells );
    input.boundaries.types.fill( boundary::Condition::ZeroGradient );
    input.amr.enabled = true;
    input.amr.block_cells.fill( block_cells );
    input.amr.max_level = 1;
    input.amr.regrid_interval = 4;
    input.amr.refine_threshold = 0.05;
    input.amr.derefine_threshold = 0;
    input.amr.safety_zone = 0;
    input.eos_params.liquid.gamma = 4.4;
    input.eos_params.liquid.pressure_offset = 6;
    if constexpr ( Dim == 2 )
        input.eos_params.surface_tension = 0.01;
#ifdef HELIOSK_MODEL_SHARP_INTERFACE
    // Step 1 warms both fields, step 2 captures, step 3 must reinitialize
    // after replay. Repeat the operation on the new mesh at step 6.
    input.eos_params.reinitialization_interval = 3;
    input.eos_params.reinitialization_steps = 2;
#else
    input.eos_params.interface_width = 0.02;
    input.eos_params.compression_speed = 0.02;
#endif
    input.two_phase.center.fill( 0.25 );
    input.two_phase.pressure = 2;
    input.two_phase.radius = 2;
    solver::CompressibleFlow reference( MPI_COMM_WORLD, input );
    input.amr.cuda_graph = true;
    solver::CompressibleFlow replay( MPI_COMM_WORLD, input );
    const int roots = replay.mesh().numGlobalBlocks();

    // Introduce the drop after construction so the first regrid replaces
    // fields already captured by the graph.
    input.two_phase.radius = 0.15;
    input.two_phase.velocity[0] = 0.2;
    if constexpr ( Dim == 2 )
        input.two_phase.strain_rate = 0.15;
    for ( auto* flow : { &reference, &replay } )
    {
        initial_conditions::initializeCase(
            flow->mesh(), flow->state(), flow->params(),
            initial_conditions::TwoPhaseDroplet<ModelType>{ input.two_phase } );
        flow->prepareGhosts( flow->state() );
    }
    constexpr Scalar cfl = 0.15;
    const Scalar coarse_dt = reference.computeDt( cfl );
    const Scalar stop = 5.75 * coarse_dt;
    reference.evolve( stop, cfl, {}, 16 );
    replay.evolve( stop, cfl, {}, 16 );
    REQUIRE( replay.stepCount() == reference.stepCount() );
    REQUIRE( replay.stepCount() >= 7 );
    REQUIRE( reference.time() == stop );
    REQUIRE( replay.time() == stop );
    REQUIRE( replay.mesh().numGlobalBlocks() > roots );
    REQUIRE( replay.mesh().numGlobalBlocks() ==
             reference.mesh().numGlobalBlocks() );
    CHECK( replay.computeDt( cfl ) < 0.75 * coarse_dt );

    const auto a = Kokkos::create_mirror_view_and_copy(
        Kokkos::HostSpace{}, reference.state().view() );
    const auto b = Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace{},
                                                        replay.state().view() );
    const auto own =
        replay.state().indexSpace( Cabana::Grid::Own(), Cabana::Grid::Local() );
    for ( int block = 0; block < replay.mesh().numLocalBlocks(); ++block )
    {
        REQUIRE( replay.mesh().globalGrid()->localLeaf( block ) ==
                 reference.mesh().globalGrid()->localLeaf( block ) );
        for ( int i = own.min( 1 ); i < own.max( 1 ); ++i )
            for ( int j = own.min( 2 ); j < own.max( 2 ); ++j )
                for ( int k = Dim == 3 ? own.min( 3 ) : 0;
                      k < ( Dim == 3 ? own.max( 3 ) : 1 ); ++k )
                    for ( int c = 0; c < ModelType::ncons(); ++c )
                    {
                        const Scalar expected =
                            mesh::component( a, block, i, j, k, c );
                        const Scalar actual =
                            mesh::component( b, block, i, j, k, c );
                        if ( actual != expected )
                        {
                            CAPTURE( block, i, j, k, c );
                            REQUIRE( actual == Catch::Approx( expected )
                                                   .epsilon( 1.e-12 )
                                                   .margin( 1.e-12 ) );
                        }
                    }
    }
}
#endif // end HELIOSK_MODEL_TWO_PHASE || HELIOSK_MODEL_SHARP_INTERFACE

#endif // end CUDA 12.4
#endif // end KOKKOS_ENABLE_CUDA

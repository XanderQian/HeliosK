//---------------------------------------------------------------------------//
/*!
  \file test_ssprk3_graph.cpp
  \brief Conditional execution and physical time limits on CUDA.
*/
#include <Kokkos_Core.hpp>
#ifdef KOKKOS_ENABLE_CUDA
#include <cuda_runtime.h>
#if CUDART_VERSION >= 12040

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
    input.case_name = "mach3_flow";
    input.num_cells.fill( 8 );
    input.periodic.fill( true );
    for ( int d = 0; d < static_cast<int>( Dim ); ++d )
        for ( int side = 0; side < 2; ++side )
            input.boundaries.setFace( d, side, boundary::Condition::Periodic );
    for ( int reject = 1; reject <= 3; ++reject )
    {
        CAPTURE( reject );
        solver::CompressibleFlow flow( MPI_COMM_WORLD, input );
        ConservedField stage( "stage", flow.mesh().localGrid() );
        ConservedField rhs( "rhs", flow.mesh().localGrid() );
        Kokkos::View<int, MemorySpace> calls( "evaluated_stages" );
        int recorded = 0;
        auto rate = [&]( ConservedField&, ConservedField& result, TimeStep,
                         const Kokkos::Cuda& exec )
        {
            Kokkos::parallel_for(
                "count_stage", Kokkos::RangePolicy<Kokkos::Cuda>( exec, 0, 1 ),
                KOKKOS_LAMBDA( int ) { ++calls(); } );
            Kokkos::deep_copy( exec, result.view(),
                               ++recorded == reject ? -1.e6 : 0.0 );
        };
        solver::SSPRK3Graph graph;
        REQUIRE_FALSE( graph.ready( flow.state() ) );
        REQUIRE( graph.ready( flow.state() ) );
        // The same large sink is admissible for a short clipped step.
        REQUIRE( graph.advance( flow, stage, rhs, rate, 0.4, 1.e-10 ) ==
                 1.e-10 );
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

#endif // end CUDA 12.4
#endif // end KOKKOS_ENABLE_CUDA

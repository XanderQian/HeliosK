// MPI + Kokkos runtime fixture: initialized once around the Catch2 session.
#include <catch2/catch_test_macros.hpp>
#include <catch2/reporters/catch_reporter_event_listener.hpp>
#include <catch2/reporters/catch_reporter_registrars.hpp>

#include <Kokkos_Core.hpp>
#include <mpi.h>

class ParallelExecution : public Catch::EventListenerBase
{
  public:
    using Catch::EventListenerBase::EventListenerBase;

    void testRunStarting( Catch::TestRunInfo const& ) override
    {
        int argc = 0;
        char** argv = nullptr;
        MPI_Init( &argc, &argv );
        Kokkos::initialize();
    }

    void testRunEnded( Catch::TestRunStats const& ) override
    {
        Kokkos::finalize();
        MPI_Finalize();
    }
};

CATCH_REGISTER_LISTENER( ParallelExecution )

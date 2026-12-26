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

    void testRunStarting( const Catch::TestRunInfo& ) override
    {
        int argc = 0;
        char** argv = nullptr;
        int provided = MPI_THREAD_SINGLE;
        MPI_Init_thread( &argc, &argv, MPI_THREAD_FUNNELED, &provided );
        Kokkos::initialize();
    }

    void testRunEnded( const Catch::TestRunStats& ) override
    {
        Kokkos::finalize();
        MPI_Finalize();
    }
};

CATCH_REGISTER_LISTENER( ParallelExecution )

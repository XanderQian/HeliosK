#include <Kokkos_Core.hpp>
#include <mpi.h>

#ifdef HELIOSK_MODEL_INS_VOF
#include "solver/incompressible_vof.hpp"
using Solver = heliosk::solver::IncompressibleVof;
#else
#include "solver/compressible_flow.hpp"
using Solver = heliosk::solver::CompressibleFlow;
#endif

int main( int argc, char** argv )
{
    int provided = MPI_THREAD_SINGLE;
    MPI_Init_thread( &argc, &argv, MPI_THREAD_FUNNELED, &provided );
    Kokkos::initialize( argc, argv );
    {
        if ( argc > 1 )
        {
            Solver solver( MPI_COMM_WORLD, argv[1] );
            solver.run();
        }
    }
    Kokkos::finalize();
    MPI_Finalize();
    return 0;
}

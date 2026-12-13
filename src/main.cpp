#include <Kokkos_Core.hpp>
#include <mpi.h>

#ifdef HELIOSK_MODEL_INS_VOF
#include "run/ins_vof.hpp"
using Solver = heliosk::run::InsVofSolver;
#else
#include "run/solver.hpp"
using Solver = heliosk::run::Solver;
#endif

int main( int argc, char** argv )
{
    MPI_Init( &argc, &argv );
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

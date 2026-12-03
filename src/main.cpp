#include <Kokkos_Core.hpp>
#include <mpi.h>

#include "run/solver.hpp"

int main( int argc, char** argv )
{
    MPI_Init( &argc, &argv );
    Kokkos::initialize( argc, argv );
    {
        if ( argc > 1 )
        {
            heliosk::run::Solver solver( MPI_COMM_WORLD, argv[1] );
            solver.run();
        }
    }
    Kokkos::finalize();
    MPI_Finalize();
    return 0;
}

//---------------------------------------------------------------------------//
/*!
  \file test_distributed_multigrid.cpp
  \brief MPI periodic fluxes, rank contraction and Galerkin correction.
*/
#include <catch2/catch_test_macros.hpp>

#include "linear_solver/distributed_multigrid.hpp"

#ifndef KOKKOS_ENABLE_CUDA
#include <cmath>

namespace heliosk
{
namespace linear
{
//---------------------------------------------------------------------------//
TEST_CASE( "Distributed V-cycle reproduces an exact coarse mode",
           "[linear][multigrid][mpi]" )
{
    int ranks;
    MPI_Comm_size( MPI_COMM_WORLD, &ranks );
    if ( ranks < 2 )
        SKIP( "Distributed multigrid needs at least two MPI ranks" );

    // One or two 2^3 blocks in x. Each periodic seam connects the same
    // pair of aggregates. In the one-block case every seam is internal
    // to one aggregate and all ranks except rank zero have no owned rows.
    for ( const int blocks : { 1, 2 } )
    {
        const mesh::Mesh<Scalar, 3> mesh(
            MPI_COMM_WORLD, { 0, 0, 0 }, { Scalar( blocks ), 1, 1 },
            { 2 * blocks, 2, 2 }, { true, true, false }, 1, 0, { 2, 2, 2 } );
        const int rank = mesh.globalGrid()->commRank();
        const int cells = 8 * mesh.numLocalBlocks();
        const bool linked = cells && blocks == 2;
        EllipticOperator a;
        a.neighbor = Neighbors( "periodic_cells", cells );
        a.weight = Weights( "conductance", cells );
        a.reaction = Values( "reaction", cells );
        std::vector<int> count( ranks ), offset( ranks ), ghost, source;
        if ( linked )
            count[1 - rank] = 8;
        for ( int i = 0; i < cells; ++i )
        {
            if ( linked )
            {
                ghost.push_back( i + 8 );
                source.push_back( i );
            }
            for ( int f = 0; f < 6; ++f )
            {
                const int stride = 4 >> ( f / 2 );
                const bool outer = ( ( i & stride ) != 0 ) == ( f % 2 != 0 );
                if ( outer && f >= 4 )
                    continue;
                const bool remote = linked && outer && f < 2;
                a.neighbor( i, f ) = ( i ^ stride ) + ( remote ? 8 : 0 ) + 1;
                a.weight( i, f ) = 1;
            }
        }
        Values x( "mode", cells + ghost.size() ), b( "image", cells ),
            z( "correction", cells ), r( "residual", cells ),
            v( "second_correction", cells );
        for ( int i = 0; i < cells; ++i )
        {
            x( i ) = rank == 0 ? 1 : -1;
            r( i ) = ( i - 3.5 ) * ( rank + 1 );
        }
        MultigridOptions options;
        options.smoother = Relaxation::Chebyshev;
        options.sweeps = 3;
        DistributedMultigrid mg( mesh, a, options, count, count, offset, offset,
                                 ghost, source );
        for ( int shift : { 1, 2, 0 } )
        {
            // Reaction or Dirichlet anchoring on rank zero only, followed
            // by a return to the all-Neumann/periodic null space.
            for ( int i = 0; i < cells; ++i )
            {
                a.reaction( i ) = shift == 1 && rank == 0 ? 0.25 : 0;
                a.weight( i, 4 + ( i & 1 ) ) =
                    shift == 2 && rank == 0 ? 0.25 : 0;
            }
            mg.update();
            const Scalar energy = mg.energy( x, b );
            const Scalar expected =
                ( blocks == 2 ? 32 : 0 ) + ( shift ? 2 : 0 );
            REQUIRE( energy == expected );
            REQUIRE( std::abs( mg.apply( b, z ) - expected ) < 1.e-10 );
            REQUIRE( mg.apply( r, v ) > 0 );

            Scalar error = 0, skew = 0;
            for ( int i = 0; i < cells; ++i )
            {
                const Scalar exact = expected ? x( i ) : 0;
                error += std::abs( z( i ) - exact );
                skew += r( i ) * z( i ) - v( i ) * b( i );
            }
            MPI_Allreduce( MPI_IN_PLACE, &error, 1, MPI_DOUBLE, MPI_SUM,
                           MPI_COMM_WORLD );
            MPI_Allreduce( MPI_IN_PLACE, &skew, 1, MPI_DOUBLE, MPI_SUM,
                           MPI_COMM_WORLD );
            REQUIRE( error < 1.e-10 );
            REQUIRE( std::abs( skew ) < 1.e-10 );
        }
    }
}

} // namespace linear
} // namespace heliosk
#endif

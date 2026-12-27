//---------------------------------------------------------------------------//
/*!
  \file test_hypre_solver.cpp
  \brief HYPRE assembly for periodic diffusion with a reaction diagonal.
*/
#include <cmath>

#include <catch2/catch_test_macros.hpp>

#include "linear_solver/hypre_solver.hpp"

namespace heliosk
{
namespace linear
{
//---------------------------------------------------------------------------//
TEST_CASE( "HYPRE combines duplicate periodic columns and replaces old weights",
           "[linear][hypre]" )
{
    // A two-cell periodic direction couples the same pair through both faces.
    // The remaining direction has unit conductance and insulated ends.
    constexpr int n = 32;
    EllipticOperator op;
    op.neighbor = Neighbors( "neighbors", n );
    op.weight = Weights( "conductance", n );
    op.reaction = Values( "reaction", n );
    Values rhs( "integrated_source", n );
    auto neighbor = Kokkos::create_mirror_view( op.neighbor );
    for ( int i = 0; i < n; ++i )
    {
        neighbor( i, 0 ) = neighbor( i, 1 ) = ( i ^ 1 ) + 1;
        neighbor( i, 2 ) = i >= 2 ? i - 1 : 0;
        neighbor( i, 3 ) = i + 2 < n ? i + 3 : 0;
    }
    Kokkos::deep_copy( op.neighbor, neighbor );
    HypreSolver solver( MPI_COMM_SELF, 0, n, neighbor, {}, {}, rhs );
    for ( const Scalar scale : { 1., 3. } )
    {
        Kokkos::parallel_for(
            "periodic_helmholtz", n, KOKKOS_LAMBDA( int i ) {
                op.reaction( i ) = 1 + scale;
                op.weight( i, 0 ) = op.weight( i, 1 ) = scale;
                op.weight( i, 2 ) = i >= 2;
                op.weight( i, 3 ) = i + 2 < n;
                // Exact solution alternates between +1 and -1.
                rhs( i ) = ( i % 2 ? -1 : 1 ) * ( 1 + 5 * scale );
            } );
        REQUIRE( solver.solve( op, 1.e-12, 100 ) > 0 );
        const auto x = Kokkos::create_mirror_view_and_copy(
            Kokkos::HostSpace{}, solver.correction() );
        for ( int i = 0; i < n; ++i )
            REQUIRE( std::abs( x( i ) - ( i % 2 ? -1 : 1 ) ) < 1.e-11 );
    }
}

} // namespace linear
} // namespace heliosk

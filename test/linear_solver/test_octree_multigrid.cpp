//---------------------------------------------------------------------------//
/*!
  \file test_octree_multigrid.cpp
  \brief Pressure, reaction and fixed-value boundary corrections on one octant.
*/
#include <bit>
#include <cmath>
#include <utility>

#include <catch2/catch_test_macros.hpp>

#include "linear_solver/octree_multigrid.hpp"

namespace heliosk
{
namespace linear
{
//---------------------------------------------------------------------------//
TEST_CASE(
    "Octree multigrid restricts the diagonal shift and relaxes a checkerboard",
    "[linear][mlmg]" )
{
    // Eight unit cells. Each has three interior faces, one exterior x face
    // and two Neumann faces. The coarse space spans the constant mode.
    EllipticOperator op;
    op.neighbor = Neighbors( "neighbors", 8 );
    op.weight = Weights( "conductance", 8 );
    auto n = Kokkos::create_mirror_view( op.neighbor );
    auto w = Kokkos::create_mirror_view( op.weight );
    for ( int i = 0; i < 8; ++i )
        for ( int d = 0; d < 3; ++d )
        {
            const int stride = 4 >> d;
            const int f = 2 * d + ( ( i & stride ) == 0 );
            n( i, f ) = ( i ^ stride ) + 1;
            w( i, f ) = 1;
        }
    Kokkos::deep_copy( op.neighbor, n );
    OctreeMultigrid mg;
    mg.build( { 2, 2, 2 }, { { 0, 0, 0, 0 } }, n, {}, {} );
    Values rhs( "source", 8 ), z( "correction", 8 );
    auto b = Kokkos::create_mirror_view( rhs );
    Kokkos::View<Scalar> dot( "energy" );
    const auto mode = []( unsigned i )
    { return std::popcount( i ) % 2 ? -1. : 1.; };
    for ( auto [reaction, wall] : { std::pair{ 0., 0. }, std::pair{ 3., 0. },
                                    std::pair{ 0., 2. }, std::pair{ 3., 2. } } )
    {
        const Scalar shift = reaction + wall;
        for ( int i = 0; i < 8; ++i )
        {
            w( i, i / 4 ) = wall;
            b( i ) = shift + mode( i );
        }
        Kokkos::deep_copy( rhs, b );
        Kokkos::deep_copy( op.weight, w );
        op.reaction = reaction ? Values( "reaction", 8 ) : Values{};
        if ( reaction )
            Kokkos::deep_copy( op.reaction, reaction );
        mg.update( op, wall > 0 );
        mg.apply( {}, rhs, z, dot );

        // The bottom solve recovers the mean exactly when the shift is
        // positive. Two Jacobi sweeps act on the checkerboard eigenmode.
        const auto x =
            Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace{}, z );
        const Scalar step = 0.8 / ( 3 + shift );
        const Scalar amplitude = step * ( 2 - step * ( 6 + shift ) );
        for ( int i = 0; i < 8; ++i )
        {
            const Scalar exact = ( shift > 0 ? 1 : 0 ) + amplitude * mode( i );
            REQUIRE( std::abs( x( i ) - exact ) < 1.e-13 );
        }
        Scalar energy;
        Kokkos::deep_copy( energy, dot );
        REQUIRE( std::abs( energy - 8 * ( shift + amplitude ) ) < 1.e-12 );
    }
}

} // namespace linear
} // namespace heliosk

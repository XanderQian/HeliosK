//---------------------------------------------------------------------------//
/*!
  \file test_pressure_multigrid.cpp
  \brief Symmetric geometric pressure transfer across a 2:1 interface.
*/
#include <cmath>

#include <catch2/catch_test_macros.hpp>

#include "vof/pressure_multigrid.hpp"

namespace heliosk
{
namespace vof
{
//---------------------------------------------------------------------------//
TEST_CASE(
    "Pressure multigrid couples coarse and fine aggregates symmetrically",
    "[vof][projection][multigrid]" )
{
    Mesh mesh( MPI_COMM_SELF, { 0, 0, 0 }, { 2, 1, 1 }, { 16, 8, 8 },
               { false, false, false }, 4, 1, { 8, 8, 8 } );
    using Flag = Cabana::Grid::RefineFlag;
    REQUIRE( mesh.adapt( { Flag::Keep, Flag::Refine }, 0 ) );
    constexpr int block = 8 * 8 * 8;
    const int count = block * mesh.numLocalBlocks();
    using Values = PressureProjection::Values;
    PressureProjection::Neighbors::host_mirror_type neighbor( "neighbors",
                                                              count );
    PressureProjection::Weights weight( "conductance", count );
    Values diagonal( "diagonal", count ), residual( "residual", count ),
        z( "preconditioned", count );
    Kokkos::View<Scalar> dot( "inner_product" );
    auto w = Kokkos::create_mirror_view( weight );
    auto d = Kokkos::create_mirror_view( diagonal );
    auto r = Kokkos::create_mirror_view( residual );

    // Unit conductances inside the leaves. Isolate a single coarse face
    // between two leaves to check its exact contribution after restriction.
    int coarse = -1, fine = -1;
    for ( int b = 0; b < mesh.numLocalBlocks(); ++b )
    {
        const auto& leaf = mesh.globalGrid()->localLeaf( b );
        if ( leaf.level == 0 )
            coarse = block * b;
        else if ( leaf.coord[0] == 2 && leaf.coord[1] == 0 &&
                  leaf.coord[2] == 0 )
            fine = block * b;
        for ( int i = block * b; i < block * ( b + 1 ); ++i )
            for ( int axis = 0, stride = 64; axis < 3; ++axis, stride /= 8 )
                if ( i / stride % 8 != 7 )
                {
                    const int j = i + stride;
                    neighbor( i, 2 * axis + 1 ) = j + 1;
                    neighbor( j, 2 * axis ) = i + 1;
                    w( i, 2 * axis + 1 ) = w( j, 2 * axis ) = 1;
                    ++d( i );
                    ++d( j );
                }
    }
    REQUIRE( coarse >= 0 );
    REQUIRE( fine >= 0 );
    const PressureProjection::CoarseFace face{
        coarse + 7 * 64, { fine, fine + 1, fine + 8, fine + 9 } };
    neighbor( face.a, 1 ) = -1;
    for ( int b : face.b )
        neighbor( b, 0 ) = -1;

    PressureMultigrid mg;
    mg.build( mesh, neighbor, { face } );
    const PressureMultigrid::ExecutionSpace exec;
    const auto response = [&]( int source, int target )
    {
        Kokkos::deep_copy( r, Scalar( 0 ) );
        r( source ) = 1;
        Kokkos::deep_copy( residual, r );
        mg.apply( exec, residual, z, dot );
        const auto x =
            Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(), z );
        Scalar rz;
        Kokkos::deep_copy( rz, dot );
        REQUIRE( rz > 0 );
        REQUIRE( rz == x( source ) );
        return x( target );
    };
    // Opposite outer corners can couple only at the coarsest level.
    // Doubling the face conductance halves the pressure correction.
    Scalar previous = 0;
    for ( Scalar g : { 1., 2. } )
    {
        w( face.a, 1 ) = g;
        d( face.a ) += 1;
        for ( int b : face.b )
        {
            w( b, 0 ) = -g / 4;
            d( b ) += 1. / 16;
        }
        Kokkos::deep_copy( weight, w );
        Kokkos::deep_copy( diagonal, d );
        mg.update( exec, diagonal, weight );
        const int end = fine + block - 1;
        const Scalar forward = response( coarse, end );
        REQUIRE( forward > 0 );
        const Scalar reverse = response( end, coarse );
        REQUIRE( std::abs( forward - reverse ) < 1.e-13 );
        if ( g == 2 )
            REQUIRE( std::abs( previous - 2 * forward ) < 1.e-13 );
        previous = forward;
    }
}

} // namespace vof
} // namespace heliosk

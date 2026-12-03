#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "../test_index.hpp"
#include "boundary/boundary.hpp"
#include "boundary/reflective.hpp"
#include "boundary/zero_gradient.hpp"
#include "field/field.hpp"
#include "mesh/mesh.hpp"
#include "model/eos/idealgas.hpp"
#include "model/euler_model.hpp"

using heliosk::Dim;
using heliosk::Scalar;
using heliosk::boundary::mirrorHigh;
using heliosk::boundary::mirrorLow;
using heliosk::field::Field;
using heliosk::mesh::Mesh;
using heliosk::model::EulerModel;
using heliosk::model::eos::IdealGas;
using heliosk::test::at3;
using heliosk::test::kmax3;
using heliosk::test::kmin3;
using Euler = EulerModel<IdealGas>;

TEST_CASE( "mirror index geometry", "[boundary]" )
{
    // Owned cells [2, 8) in local coordinates (halo width 2).
    // First low ghost 1 mirrors onto first owned 2, second ghost 0 onto 3.
    REQUIRE( mirrorLow( 1, 2 ) == 2 );
    REQUIRE( mirrorLow( 0, 2 ) == 3 );
    // High side: last owned is 7; first ghost 8 mirrors onto 7.
    REQUIRE( mirrorHigh( 8, 7 ) == 7 );
    REQUIRE( mirrorHigh( 9, 7 ) == 6 );
}

TEST_CASE( "reflective fill on a non-periodic boundary", "[boundary]" )
{
    std::array<double, Dim> low{};
    std::array<double, Dim> high;
    high.fill( 1.0 );
    std::array<int, Dim> ncells;
    ncells.fill( 8 );
    std::array<bool, Dim> periodic{};

    Mesh<double, Dim> mesh( MPI_COMM_WORLD, low, high, ncells, periodic, 2 );
    Field<double, Dim, 5> U( "conserved", mesh.localGrid() );

    auto view = U.view();
    auto own =
        U.layout()->indexSpace( Cabana::Grid::Own(), Cabana::Grid::Local() );
    // Interior state: rho=1, rhou=(2,0,0) E=5 everywhere.
    {
        auto host = Kokkos::create_mirror_view( view );
        for ( long i = own.min( 0 ); i < own.max( 0 ); ++i )
            for ( long j = own.min( 1 ); j < own.max( 1 ); ++j )
                for ( long k = kmin3( own ); k < kmax3( own ); ++k )
                    for ( int c = 0; c < Euler::CIdx::ncons; ++c )
                    {
                        Scalar v = 0.0;
                        if ( c == Euler::CIdx::rho )
                            v = 1.0;
                        if ( c == Euler::CIdx::rhou )
                            v = 2.0;
                        if ( c == Euler::CIdx::E )
                            v = 5.0;
                        at3( host, i, j, k, c ) = v;
                    }
        Kokkos::deep_copy( view, host );
    }
    Kokkos::fence();

    heliosk::boundary::fillReflective<Euler>( U, 0, 0 );
    Kokkos::fence();

    // Owned x range starts at 2 on the boundary rank(s). Check the low
    // ghost layers where this rank owns the physical boundary.
    auto host =
        Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(), view );
    bool checked = false;
    if ( own.min( 0 ) == 2 )
    {
        checked = true;
        const long j = own.min( 1 ), k = kmin3( own );
        // ghost i=1 mirrors interior i=2: momentum flipped, rest copied.
        REQUIRE( at3( host, 1, j, k, Euler::CIdx::rhou ) == Catch::Approx( -2.0 ) );
        REQUIRE( at3( host, 1, j, k, Euler::CIdx::rho ) == Catch::Approx( 1.0 ) );
        REQUIRE( at3( host, 1, j, k, Euler::CIdx::E ) == Catch::Approx( 5.0 ) );
        // ghost i=0 mirrors interior i=3: same uniform magnitude.
        REQUIRE( at3( host, 0, j, k, Euler::CIdx::rhou ) == Catch::Approx( -2.0 ) );
    }
    // zero gradient on the same face: ghosts copy nearest interior.
    heliosk::boundary::fillZeroGradient<Euler>( U, 0, 0 );
    Kokkos::fence();
    auto host2 =
        Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(), view );
    if ( own.min( 0 ) == 2 )
    {
        const long j = own.min( 1 ), k = kmin3( own );
        REQUIRE( at3( host2, 1, j, k, Euler::CIdx::rhou ) == Catch::Approx( 2.0 ) );
        REQUIRE( at3( host2, 0, j, k, Euler::CIdx::rhou ) == Catch::Approx( 2.0 ) );
    }
    REQUIRE( true );
}

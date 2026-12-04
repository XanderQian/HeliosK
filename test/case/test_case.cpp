#include <stdexcept>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "../test_index.hpp"
#include "case/case_registry.hpp"
#include "field/field.hpp"
#include "mesh/mesh.hpp"
#include "model/eos/idealgas.hpp"
#include "model/euler_model.hpp"

using heliosk::Dim;
using heliosk::Scalar;
using heliosk::cases::initializeCaseByName;
using heliosk::cases::isKnownCase;
using heliosk::field::Field;
using heliosk::mesh::Mesh;
using heliosk::model::EulerModel;
using heliosk::model::eos::IdealGas;
using heliosk::test::blockAt3;
using heliosk::test::kminBlock3;

using Euler = EulerModel<IdealGas>;

TEST_CASE( "Case registry dispatches Sod, KHInstability, and Riemann2D",
           "[case]" )
{
    REQUIRE( isKnownCase( "sod" ) );
    REQUIRE( isKnownCase( "KH-Instability" ) );
    REQUIRE( isKnownCase( "riemann2d" ) );
    REQUIRE_FALSE( isKnownCase( "nonexistent_case" ) );

    constexpr Euler::Params params{ 1.4 };
    std::array<Scalar, Dim> low{};
    std::array<Scalar, Dim> high;
    high.fill( 2.0 );
    std::array<int, Dim> ncells;
    ncells.fill( 16 );
    std::array<bool, Dim> periodic;
    periodic.fill( true );
    std::array<int, Dim> block_hint;
    block_hint.fill( 8 );

    Mesh<Scalar, Dim> mesh( MPI_COMM_WORLD, low, high, ncells, periodic, 1, 0,
                            block_hint );
    Field<Scalar, Dim, Euler::CIdx::ncons> state( "U", mesh.localGrid() );

    initializeCaseByName<Euler>( "sod", mesh, state, params );

    auto own_local = mesh.localGrid()->indexSpace(
        Cabana::Grid::Own(), Cabana::Grid::Cell(), Cabana::Grid::Local() );
    const auto& ggrid = *mesh.globalGrid();
    const int ng = mesh.haloWidth();

    auto h = Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(),
                                                  state.view() );
    for ( int lid = 0; lid < ggrid.numLocalLeaves(); ++lid )
    {
        const auto& blk = ggrid.localLeaf( lid );
        const auto x0 = ggrid.blockLowCorner( blk );
        const Scalar dx = ggrid.cellSize( blk.level, 0 );
        for ( long i = own_local.min( 1 ); i < own_local.max( 1 ); ++i )
        {
            const Scalar x = x0[0] + ( ( i - ng ) + 0.5 ) * dx;
            const Scalar xi_x = ( x - low[0] ) / mesh.globalMesh()->extent( 0 );
            const Scalar expected_rho = ( xi_x < 0.5 ) ? 1.0 : 0.125;
            REQUIRE( blockAt3( h, lid, i, own_local.min( 2 ),
                               kminBlock3( own_local ), Euler::CIdx::rho ) ==
                     Catch::Approx( expected_rho ) );
        }
    }

    // Smoke-initialize the other hard-coded Euler cases and ensure positive p,
    // rho.
    for ( const char* name : { "kh_instability", "riemann2d" } )
    {
        initializeCaseByName<Euler>( name, mesh, state, params );
        auto hm = Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(),
                                                       state.view() );
        if ( ggrid.numLocalLeaves() > 0 )
        {
            Scalar C[Euler::CIdx::ncons], P[Euler::PIdx::nprim];
            for ( int m = 0; m < Euler::CIdx::ncons; ++m )
                C[m] = blockAt3( hm, 0, own_local.min( 1 ), own_local.min( 2 ),
                                 kminBlock3( own_local ), m );
            Euler::consToPrim( C, P, params );
            REQUIRE( P[Euler::PIdx::rho] > 0.0 );
            REQUIRE( P[Euler::PIdx::p] > 0.0 );
        }
    }

    REQUIRE_THROWS_AS(
        initializeCaseByName<Euler>( "unknown", mesh, state, params ),
        std::invalid_argument );
}

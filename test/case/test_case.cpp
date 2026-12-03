#include <stdexcept>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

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

using Euler = EulerModel<IdealGas>;

TEST_CASE( "Case registry dispatches Sod, KHInstability, and Riemann2D",
           "[case]" )
{
    REQUIRE( isKnownCase( "sod" ) );
    REQUIRE( isKnownCase( "KH-Instability" ) );
    REQUIRE( isKnownCase( "riemann2d" ) );
    REQUIRE_FALSE( isKnownCase( "nonexistent_case" ) );

    constexpr Euler::Params params{ 1.4 };
    std::array<Scalar, Dim> low = { 0.0, 0.0, 0.0 };
    std::array<Scalar, Dim> high = { 2.0, 2.0, 2.0 };
    std::array<int, Dim> ncells = { 8, 8, 4 };
    std::array<bool, Dim> periodic = { true, true, true };

    Mesh<Scalar, Dim> mesh( MPI_COMM_WORLD, low, high, ncells, periodic, 1 );
    Field<Scalar, Dim, Euler::CIdx::ncons> state( "U", mesh.localGrid() );

    initializeCaseByName<Euler>( "sod", mesh, state, params );

    auto own_local = mesh.localGrid()->indexSpace(
        Cabana::Grid::Own(), Cabana::Grid::Cell(), Cabana::Grid::Local() );
    auto own_global = mesh.localGrid()->indexSpace(
        Cabana::Grid::Own(), Cabana::Grid::Cell(), Cabana::Grid::Global() );
    const long off_i = own_global.min( 0 ) - own_local.min( 0 );
    const Scalar dx = mesh.cellSize( 0 );

    auto h = Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(),
                                                  state.view() );
    for ( long i = own_local.min( 0 ); i < own_local.max( 0 ); ++i )
    {
        const Scalar xi_x =
            ( ( i + off_i ) + 0.5 ) * dx / mesh.globalMesh()->extent( 0 );
        const Scalar expected_rho = ( xi_x < 0.5 ) ? 1.0 : 0.125;
        REQUIRE( h( i, own_local.min( 1 ), own_local.min( 2 ),
                    Euler::CIdx::rho ) == Catch::Approx( expected_rho ) );
    }

    // Smoke-initialize the other hard-coded Euler cases and ensure positive p,
    // rho.
    for ( const char* name : { "kh_instability", "riemann2d" } )
    {
        initializeCaseByName<Euler>( name, mesh, state, params );
        auto hm = Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(),
                                                       state.view() );
        Scalar C[Euler::CIdx::ncons], P[Euler::PIdx::nprim];
        for ( int m = 0; m < Euler::CIdx::ncons; ++m )
            C[m] = hm( own_local.min( 0 ), own_local.min( 1 ),
                       own_local.min( 2 ), m );
        Euler::consToPrim( C, P, params );
        REQUIRE( P[Euler::PIdx::rho] > 0.0 );
        REQUIRE( P[Euler::PIdx::p] > 0.0 );
    }

    REQUIRE_THROWS_AS(
        initializeCaseByName<Euler>( "unknown", mesh, state, params ),
        std::invalid_argument );
}

#include <cmath>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "../test_index.hpp"
#include "field/field.hpp"
#include "mesh/mesh.hpp"
#include "time_integrator/explicit_euler.hpp"
#include "time_integrator/ssprk3.hpp"

using heliosk::Dim;
using heliosk::Scalar;
using heliosk::field::Field;
using heliosk::mesh::Mesh;
using heliosk::test::at3;
using heliosk::test::kmax3;
using heliosk::test::kmin3;
using heliosk::time_integrator::ExplicitEuler;
using heliosk::time_integrator::SSPRK3;

namespace
{
// Integrate u' = -u from t = 0 to t = 1 with u(0) = 1; exact u(1) = exp(-1).
template <class Integrator>
Scalar solveDecay( const int nsteps )
{
    std::array<Scalar, Dim> low{};
    std::array<Scalar, Dim> high;
    high.fill( 1.0 );
    std::array<int, Dim> ncells;
    ncells.fill( 4 );
    std::array<bool, Dim> periodic;
    periodic.fill( true );

    Mesh<Scalar, Dim> mesh( MPI_COMM_WORLD, low, high, ncells, periodic, 1 );
    using FieldT = Field<Scalar, Dim, 1>;
    FieldT u( "u", mesh.localGrid() );
    FieldT stage( "stage", mesh.localGrid() );
    FieldT rhs( "rhs", mesh.localGrid() );

    auto own = u.indexSpace( Cabana::Grid::Own(), Cabana::Grid::Local() );
    auto uv = u.view();
    {
        auto host = Kokkos::create_mirror_view( uv );
        for ( long i = own.min( 0 ); i < own.max( 0 ); ++i )
            for ( long j = own.min( 1 ); j < own.max( 1 ); ++j )
                for ( long k = kmin3( own ); k < kmax3( own ); ++k )
                    for ( int c = 0; c < 1; ++c )
                        at3( host, i, j, k, c ) = 1.0;
        Kokkos::deep_copy( uv, host );
    }

    auto decay_rhs = [own]( auto& state_in, auto& rhs_out, Scalar )
    {
        auto sv = state_in.view();
        auto rv = rhs_out.view();
        if constexpr ( Dim == 3 )
        {
            Kokkos::parallel_for(
                "decay_rhs",
                Cabana::Grid::createExecutionPolicy(
                    own, Kokkos::DefaultExecutionSpace() ),
                KOKKOS_LAMBDA( const int i, const int j, const int k,
                               const int c ) {
                    rv( i, j, k, c ) = -sv( i, j, k, c );
                } );
        }
        else
        {
            Kokkos::parallel_for(
                "decay_rhs",
                Cabana::Grid::createExecutionPolicy(
                    own, Kokkos::DefaultExecutionSpace() ),
                KOKKOS_LAMBDA( const int i, const int j, const int c ) {
                    rv( i, j, c ) = -sv( i, j, c );
                } );
        }
    };

    const Scalar dt = 1.0 / nsteps;
    Scalar t = 0.0;
    for ( int s = 0; s < nsteps; ++s )
    {
        Integrator::advance( decay_rhs, u, stage, rhs, t, dt );
        t += dt;
    }
    Kokkos::fence();

    auto host =
        Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(), u.view() );
    const Scalar exact = std::exp( -1.0 );
    return std::abs( at3( host, own.min( 0 ), own.min( 1 ), kmin3( own ), 0 ) -
                     exact );
}
} // namespace

TEST_CASE( "ExplicitEuler is first-order accurate", "[time_integrator]" )
{
    const Scalar e1 = solveDecay<ExplicitEuler>( 20 );
    const Scalar e2 = solveDecay<ExplicitEuler>( 40 );
    const Scalar order = std::log2( e1 / e2 );
    REQUIRE( order > 0.95 );
    REQUIRE( order < 1.10 );
}

TEST_CASE( "SSPRK3 achieves third-order accuracy", "[time_integrator]" )
{
    const Scalar e1 = solveDecay<SSPRK3>( 10 );
    const Scalar e2 = solveDecay<SSPRK3>( 20 );
    const Scalar order = std::log2( e1 / e2 );
    REQUIRE( order > 2.95 );
    REQUIRE( order < 3.10 );
}

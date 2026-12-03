#include <cmath>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "field/field.hpp"
#include "mesh/mesh.hpp"
#include "time_integrator/explicit_euler.hpp"
#include "time_integrator/ssprk3.hpp"

using heliosk::Dim;
using heliosk::Scalar;
using heliosk::field::Field;
using heliosk::mesh::Mesh;
using heliosk::time_integrator::ExplicitEuler;
using heliosk::time_integrator::SSPRK3;

namespace
{
// Integrate u' = -u from t = 0 to t = 1 with u(0) = 1; exact u(1) = exp(-1).
template <class Integrator>
Scalar solveDecay( const int nsteps )
{
    std::array<Scalar, Dim> low = { 0.0, 0.0, 0.0 };
    std::array<Scalar, Dim> high = { 1.0, 1.0, 1.0 };
    std::array<int, Dim> ncells = { 4, 4, 4 };
    std::array<bool, Dim> periodic = { true, true, true };

    Mesh<Scalar, Dim> mesh( MPI_COMM_WORLD, low, high, ncells, periodic, 1 );
    using FieldT = Field<Scalar, Dim, 1>;
    FieldT u( "u", mesh.localGrid() );
    FieldT stage( "stage", mesh.localGrid() );
    FieldT rhs( "rhs", mesh.localGrid() );

    auto own = u.indexSpace( Cabana::Grid::Own(), Cabana::Grid::Local() );
    auto uv = u.view();
    Kokkos::parallel_for(
        "init_one",
        Cabana::Grid::createExecutionPolicy( own,
                                             Kokkos::DefaultExecutionSpace() ),
        KOKKOS_LAMBDA( const int i, const int j, const int k, const int c ) {
            uv( i, j, k, c ) = 1.0;
        } );

    auto decay_rhs = [own]( FieldT& state_in, FieldT& rhs_out, Scalar )
    {
        auto sv = state_in.view();
        auto rv = rhs_out.view();
        Kokkos::parallel_for(
            "decay_rhs",
            Cabana::Grid::createExecutionPolicy(
                own, Kokkos::DefaultExecutionSpace() ),
            KOKKOS_LAMBDA( const int i, const int j, const int k,
                           const int c ) {
                rv( i, j, k, c ) = -sv( i, j, k, c );
            } );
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
    return std::abs( host( own.min( 0 ), own.min( 1 ), own.min( 2 ), 0 ) -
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

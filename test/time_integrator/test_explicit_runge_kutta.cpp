#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "../mesh/conserved_integral.hpp"
#include "mesh/field.hpp"
#include "mesh/mesh.hpp"
#include "time_integrator/explicit_runge_kutta.hpp"

using heliosk::Dim;
using heliosk::Scalar;
using heliosk::mesh::component;
using heliosk::mesh::Field;
using heliosk::mesh::Mesh;
using heliosk::test::firstK;
using heliosk::test::pastLastK;
using heliosk::time_integrator::ExplicitEuler;
using heliosk::time_integrator::SSPRK3;

namespace heliosk
{
namespace test
{

// Device-callable linear decay RHS kernel (u' = -u). Kept at named-namespace
// scope rather than a KOKKOS_LAMBDA inside decay_rhs because nvcc forbids
// extended device lambdas inside generic lambdas and internal-linkage types as
// __global__ template arguments.
template <class ViewType>
struct LinearDecayRhs
{
    ViewType _state;
    ViewType _rhs;

    template <class... Indices>
    KOKKOS_INLINE_FUNCTION void operator()( const Indices... idx ) const
    {
        _rhs( idx... ) = -_state( idx... );
    }
};

} // namespace test
} // namespace heliosk

namespace linear_decay
{
// Integrate u' = -u from t = 0 to t = 1 with u(0) = 1; exact u(1) = exp(-1).
template <class Integrator>
Scalar solveDecay( const int nsteps )
{
    std::array<Scalar, Dim> low{};
    std::array<Scalar, Dim> high;
    high.fill( 1.0 );
    std::array<int, Dim> ncells;
    ncells.fill( 8 );
    std::array<bool, Dim> periodic;
    periodic.fill( true );
    std::array<int, Dim> block_hint;
    block_hint.fill( 4 );

    Mesh<Scalar, Dim> mesh( MPI_COMM_WORLD, low, high, ncells, periodic, 1, 0,
                            block_hint );
    using FieldT = Field<Scalar, Dim, 1>;
    FieldT u( "u", mesh.localGrid() );
    FieldT stage( "stage", mesh.localGrid() );
    FieldT rhs( "rhs", mesh.localGrid() );

    auto own = u.indexSpace( Cabana::Grid::Own(), Cabana::Grid::Local() );
    auto uv = u.view();
    {
        auto host = Kokkos::create_mirror_view( uv );
        for ( long b = own.min( 0 ); b < own.max( 0 ); ++b )
            for ( long i = own.min( 1 ); i < own.max( 1 ); ++i )
                for ( long j = own.min( 2 ); j < own.max( 2 ); ++j )
                    for ( long k = firstK( own ); k < pastLastK( own ); ++k )
                        component( host, b, i, j, k, 0 ) = 1.0;
        Kokkos::deep_copy( uv, host );
    }

    auto decay_rhs = [own]( FieldT& state_in, FieldT& rhs_out, Scalar )
    {
        if ( own.size() == 0 )
            return;
        auto sv = state_in.view();
        auto rv = rhs_out.view();
        Kokkos::parallel_for(
            "decay_rhs",
            Cabana::Grid::createExecutionPolicy(
                own, Kokkos::DefaultExecutionSpace() ),
            heliosk::test::LinearDecayRhs<decltype( sv )>{ sv, rv } );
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
    Scalar local_err = 0.0;
    for ( long b = own.min( 0 ); b < own.max( 0 ); ++b )
        for ( long i = own.min( 1 ); i < own.max( 1 ); ++i )
            for ( long j = own.min( 2 ); j < own.max( 2 ); ++j )
                for ( long k = firstK( own ); k < pastLastK( own ); ++k )
                    local_err = std::max(
                        local_err,
                        std::abs( component( host, b, i, j, k, 0 ) - exact ) );

    Scalar global_err = 0.0;
    MPI_Allreduce( &local_err, &global_err, 1, MPI_DOUBLE, MPI_MAX,
                   MPI_COMM_WORLD );
    return global_err;
}
} // namespace linear_decay

using namespace linear_decay;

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

TEST_CASE( "SSPRK3 samples a time-dependent source at the Shu-Osher stages",
           "[time_integrator][mpi]" )
{
    // A single global block leaves empty ranks in MPI runs. They must
    // participate in all three spatial evaluations as well.
    std::array<Scalar, Dim> high;
    std::array<int, Dim> cells;
    high.fill( 1 );
    cells.fill( 4 );
    Mesh<Scalar, Dim> mesh( MPI_COMM_WORLD, {}, high, cells, {}, 1, 0, cells );
    using FieldT = Field<Scalar, Dim, 1>;
    FieldT state( "state", mesh.localGrid() );
    FieldT stage( "stage", mesh.localGrid() );
    FieldT rate( "rate", mesh.localGrid() );

    // u' = 3 t^2 integrates exactly to u(t) = t^3 from a nonzero start.
    constexpr Scalar start = 0.5, dt = 0.25, end = start + dt;
    Kokkos::deep_copy( state.view(), start * start * start );
    std::vector<Scalar> times;
    auto source = [&]( FieldT&, FieldT& rhs, Scalar time )
    {
        times.push_back( time );
        Kokkos::deep_copy( rhs.view(), 3 * time * time );
    };
    SSPRK3::advance( source, state, stage, rate, start, dt );
    const std::vector<Scalar> expected{ start, end, start + dt / 2 };
    REQUIRE( times == expected );

    if ( mesh.numLocalBlocks() > 0 )
    {
        const auto host = Kokkos::create_mirror_view_and_copy(
            Kokkos::HostSpace{}, state.view() );
        const auto own =
            state.indexSpace( Cabana::Grid::Own(), Cabana::Grid::Local() );
        const int i = own.min( 1 ), j = own.min( 2 ), k = firstK( own );
        CHECK( component( host, 0, i, j, k, 0 ) ==
               Catch::Approx( end * end * end ).epsilon( 1.e-14 ) );
        CHECK( component( host, 0, i - 1, j, k, 0 ) == start * start * start );
    }
}

#include <cmath>
#include <type_traits>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_test_macros.hpp>

#include "../mesh/conserved_integral.hpp"
#include "amr/refinement_indicator.hpp"
#include "finite_volume/flux_divergence.hpp"
#include "hydro/acoustics/adiabatic.hpp"
#include "hydro/reconstruction/weno5.hpp"
#include "hydro/reconstruction/weno7.hpp"
#include "hydro/riemann/all_speed_hllc.hpp"
#include "hydro/riemann/hllc.hpp"
#include "hydro/riemann/wave_speed/pvrs.hpp"
#include "initial_conditions/riemann_2d.hpp"
#include "mesh/field.hpp"
#include "mesh/mesh.hpp"
#include "model/eos/ideal_gas.hpp"
#include "model/euler_model.hpp"
#include "model/navier_stokes_model.hpp"

using heliosk::Dim;
using heliosk::Scalar;
using heliosk::finite_volume::computeFluxBalance;
using heliosk::finite_volume::FaceFlux;
using heliosk::hydro::Adiabatic;
using heliosk::hydro::Weno5JS;
using heliosk::mesh::component;
using heliosk::mesh::Field;
using heliosk::mesh::Mesh;
using heliosk::model::EulerModel;
using heliosk::model::eos::IdealGas;
using heliosk::riemann::HLLC;
using heliosk::riemann::PVRS;
using heliosk::test::firstK;
using heliosk::test::pastLastK;

using Euler = EulerModel<IdealGas>;
using Sound = Adiabatic<Euler>;
using Wave = PVRS<Euler, Sound>;
using Riemann = HLLC<Euler, Wave>;

TEST_CASE( "Euler RHS preserves uniform freestream", "[equation]" )
{
    constexpr Euler::Params params{ 1.4 };
    std::array<Scalar, Dim> low{}, high{};
    std::array<int, Dim> ncells{}, block_hint{};
    std::array<bool, Dim> periodic{};
    for ( std::size_t d = 0; d < Dim; ++d )
    {
        low[d] = 0.0;
        high[d] = 1.0;
        ncells[d] = 16;
        block_hint[d] = 8;
        periodic[d] = true;
    }

    Mesh<Scalar, Dim> mesh( MPI_COMM_WORLD, low, high, ncells, periodic,
                            Weno5JS::requiredNumGhost(), 0, block_hint );
    using FieldT = Field<Scalar, Dim, Euler::ConservedIndex::ncons>;
    FieldT U( "U", mesh.localGrid() );
    FieldT rhs( "rhs", mesh.localGrid() );
    FaceFlux<FieldT> flux( mesh.localGrid() );

    Scalar P0[Euler::PrimitiveIndex::nprim]{};
    P0[Euler::PrimitiveIndex::rho] = 1.3;
    P0[Euler::PrimitiveIndex::u] = 0.7;
    P0[Euler::PrimitiveIndex::u + 1] = -0.4;
    P0[Euler::PrimitiveIndex::p] = 1.8;
    Scalar C0[Euler::ConservedIndex::ncons]{};
    Euler::primToCons( P0, C0, params );
    Kokkos::Array<Scalar, Euler::ConservedIndex::ncons> c_init;
    for ( int m = 0; m < Euler::ConservedIndex::ncons; ++m )
        c_init[m] = C0[m];

    auto own = U.indexSpace( Cabana::Grid::Own(), Cabana::Grid::Local() );
    auto u_view = U.view();
    {
        auto host = Kokkos::create_mirror_view( u_view );
        for ( long b = own.min( 0 ); b < own.max( 0 ); ++b )
            for ( long i = own.min( 1 ); i < own.max( 1 ); ++i )
                for ( long j = own.min( 2 ); j < own.max( 2 ); ++j )
                    for ( long k = firstK( own ); k < pastLastK( own ); ++k )
                        for ( int c = 0; c < Euler::ConservedIndex::ncons; ++c )
                            component( host, b, i, j, k, c ) = c_init[c];
        Kokkos::deep_copy( u_view, host );
    }
    Kokkos::fence();

    U.fillGhosts();
    computeFluxBalance<Euler, Weno5JS, Riemann>( rhs, U, flux, mesh, params );
    Kokkos::fence();

    auto r_host =
        Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(), rhs.view() );
    for ( long b = own.min( 0 ); b < own.max( 0 ); ++b )
        for ( long i = own.min( 1 ); i < own.max( 1 ); ++i )
            for ( long j = own.min( 2 ); j < own.max( 2 ); ++j )
                for ( long k = firstK( own ); k < pastLastK( own ); ++k )
                    for ( int m = 0; m < Euler::ConservedIndex::ncons; ++m )
                        REQUIRE( component( r_host, b, i, j, k, m ) ==
                                 Catch::Approx( 0.0 ).margin( 1e-12 ) );
}

TEST_CASE( "Euler RHS flux divergence telescopes to zero on periodic mesh",
           "[equation]" )
{
    constexpr Euler::Params params{ 1.4 };
    std::array<Scalar, Dim> low{}, high{};
    high.fill( 1.0 );
    std::array<int, Dim> ncells{}, block_hint{};
    ncells.fill( 16 );
    block_hint.fill( 8 );
    std::array<bool, Dim> periodic;
    periodic.fill( true );

    Mesh<Scalar, Dim> mesh( MPI_COMM_WORLD, low, high, ncells, periodic,
                            Weno5JS::requiredNumGhost(), 0, block_hint );
    using FieldT = Field<Scalar, Dim, Euler::ConservedIndex::ncons>;
    FieldT U( "U", mesh.localGrid() );
    FieldT rhs( "rhs", mesh.localGrid() );
    FaceFlux<FieldT> flux( mesh.localGrid() );

    auto own_cells = mesh.localGrid()->indexSpace(
        Cabana::Grid::Own(), Cabana::Grid::Cell(), Cabana::Grid::Local() );
    const auto& ggrid = *mesh.globalGrid();
    const int ng = mesh.haloWidth();

    auto u_view = U.view();
    constexpr Scalar two_pi = 6.28318530717958647692;
    {
        auto host = Kokkos::create_mirror_view( u_view );
        for ( long b = own_cells.min( 0 ); b < own_cells.max( 0 ); ++b )
        {
            const auto& blk = ggrid.localLeaf( static_cast<int>( b ) );
            const auto x0 = ggrid.blockLowCorner( blk );
            const Scalar dx = ggrid.cellSize( blk.level, 0 );
            const Scalar dy = ggrid.cellSize( blk.level, 1 );
            for ( long i = own_cells.min( 1 ); i < own_cells.max( 1 ); ++i )
                for ( long j = own_cells.min( 2 ); j < own_cells.max( 2 ); ++j )
                    for ( long k = firstK( own_cells );
                          k < pastLastK( own_cells ); ++k )
                    {
                        const Scalar x = x0[0] + ( ( i - ng ) + 0.5 ) * dx;
                        const Scalar y = x0[1] + ( ( j - ng ) + 0.5 ) * dy;
                        Scalar P[Euler::PrimitiveIndex::nprim]{};
                        P[Euler::PrimitiveIndex::rho] =
                            1.0 + 0.2 * std::sin( two_pi * x ) *
                                      std::cos( two_pi * y );
                        P[Euler::PrimitiveIndex::u] = 0.4;
                        P[Euler::PrimitiveIndex::u + 1] = -0.3;
                        P[Euler::PrimitiveIndex::p] =
                            1.0 + 0.1 * std::cos( two_pi * x );
                        Scalar C[Euler::ConservedIndex::ncons];
                        Euler::primToCons( P, C, params );
                        for ( int m = 0; m < Euler::ConservedIndex::ncons; ++m )
                            component( host, b, i, j, k, m ) = C[m];
                    }
        }
        Kokkos::deep_copy( u_view, host );
    }
    Kokkos::fence();

    U.fillGhosts();
    computeFluxBalance<Euler, Weno5JS, Riemann>( rhs, U, flux, mesh, params );
    Kokkos::fence();

    auto own = rhs.indexSpace( Cabana::Grid::Own(), Cabana::Grid::Local() );
    auto r_host =
        Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(), rhs.view() );
    Scalar local_sum[Euler::ConservedIndex::ncons]{};
    for ( long b = own.min( 0 ); b < own.max( 0 ); ++b )
        for ( long i = own.min( 1 ); i < own.max( 1 ); ++i )
            for ( long j = own.min( 2 ); j < own.max( 2 ); ++j )
                for ( long k = firstK( own ); k < pastLastK( own ); ++k )
                    for ( int m = 0; m < Euler::ConservedIndex::ncons; ++m )
                        local_sum[m] += component( r_host, b, i, j, k, m );

    Scalar global_sum[Euler::ConservedIndex::ncons]{};
    MPI_Allreduce( local_sum, global_sum, Euler::ConservedIndex::ncons,
                   MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD );
    for ( int m = 0; m < Euler::ConservedIndex::ncons; ++m )
        REQUIRE( global_sum[m] == Catch::Approx( 0.0 ).margin( 1e-11 ) );
}

TEMPLATE_TEST_CASE(
    "Overlapped WENO faces match a complete halo followed by one flux pass",
    "[amr][equation][overlap]", heliosk::hydro::Weno7JS,
    heliosk::hydro::HybridCentralWeno )
{
    using FieldT = Field<Scalar, Dim, Euler::ConservedIndex::ncons>;
    using Region = heliosk::finite_volume::FaceRegion;
    using Solver = std::conditional_t<
        std::same_as<TestType, heliosk::hydro::HybridCentralWeno>,
        heliosk::riemann::AllSpeedHLLC<Euler>, Riemann>;
    using Order = Cabana::Grid::AdaptiveBlockOrder;
    constexpr Euler::Params params{ 1.4 };
    std::array<Scalar, Dim> low{}, high{};
    std::array<int, Dim> cells{}, blocks{};
    std::array<bool, Dim> periodic{};
    high.fill( 1 );
    periodic.fill( true );
    cells.fill( 16 );
    blocks.fill( 8 );
    cells[0] = 32;
    blocks[0] = 16;
    // Exercise both a degenerate periodic axis and a full 3D interior
    // bounded by the two transverse slabs of the hybrid shock sensor.
    if constexpr ( Dim == 3 && std::same_as<TestType, heliosk::hydro::Weno7JS> )
    {
        cells[2] = 1;
        blocks[2] = 1;
    }
    Mesh<Scalar, Dim> mesh( MPI_COMM_WORLD, low, high, cells, periodic, 4, 0,
                            blocks, Mesh<Scalar, Dim>::defaultRefineDim(),
                            Order::Hilbert );
    FieldT state( "state", mesh.localGrid() );
    heliosk::initial_conditions::initializeCase(
        mesh, state, params, heliosk::initial_conditions::Riemann2D<Euler>{} );
    FaceFlux<FieldT> split( mesh.localGrid() ), complete( mesh.localGrid() );
    using heliosk::finite_volume::computeEulerFlux;
    int launched = 0;
    const auto interior = [&]
    {
        ++launched;
        computeEulerFlux<Euler, TestType, Solver>( split, state, params,
                                                   Region::Interior );
    };
    state.fillGhosts(
        heliosk::amr::AdmissibleProlongation<Euler>{ params }, []( int ) {},
        interior );
    int ranks = 0;
    MPI_Comm_size( MPI_COMM_WORLD, &ranks );
    REQUIRE( launched == int( ranks > 1 && mesh.numLocalBlocks() > 0 ) );
    if ( !launched )
        interior();
    computeEulerFlux<Euler, TestType, Solver>( split, state, params,
                                               Region::Boundary );
    computeEulerFlux<Euler, TestType, Solver>( complete, state, params );
    auto check = [&]( const auto& actual, const auto& expected )
    {
        auto a = Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(),
                                                      actual.view() );
        auto e = Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(),
                                                      expected.view() );
        auto own =
            actual.indexSpace( Cabana::Grid::Own(), Cabana::Grid::Local() );
        for ( long b = own.min( 0 ); b < own.max( 0 ); ++b )
            for ( long i = own.min( 1 ); i < own.max( 1 ); ++i )
                for ( long j = own.min( 2 ); j < own.max( 2 ); ++j )
                    for ( long k = firstK( own ); k < pastLastK( own ); ++k )
                        for ( int m = 0; m < Euler::ncons(); ++m )
                            CHECK( component( a, b, i, j, k, m ) ==
                                   component( e, b, i, j, k, m ) );
    };
    check( split.flux<0>(), complete.flux<0>() );
    check( split.flux<1>(), complete.flux<1>() );
    // Keep the third direction dependent on the field type in 2D builds.
    auto checkZ = [&]( const auto& a, const auto& b )
    {
        if constexpr ( Dim == 3 )
            check( a.template flux<2>(), b.template flux<2>() );
    };
    checkZ( split, complete );
}

TEST_CASE( "Total face flux matches separate WENO, stress and limiter passes",
           "[equation][viscous][positivity]" )
{
    using NS = heliosk::model::NavierStokesModel<IdealGas>;
    using Solver = HLLC<NS, PVRS<NS, Adiabatic<NS>>>;
    using FieldT = Field<Scalar, Dim, NS::ncons()>;
    namespace fv = heliosk::finite_volume;

    std::array<Scalar, Dim> low{}, high{};
    std::array<int, Dim> cells{}, blocks{};
    std::array<bool, Dim> periodic{};
    high.fill( 1 );
    periodic.fill( true );
    cells.fill( 16 );
    blocks.fill( 8 );
    if constexpr ( Dim == 3 )
        cells[2] = blocks[2] = 1;
    Mesh<Scalar, Dim> mesh( MPI_COMM_WORLD, low, high, cells, periodic,
                            Weno5JS::requiredNumGhost(), 0, blocks );
    NS::Params params;
    params.shear_viscosity = 0.01;
    params.bulk_viscosity = 0.002;
    FieldT state( "state", mesh.localGrid() );
    heliosk::initial_conditions::initializeCase(
        mesh, state, params, heliosk::initial_conditions::Riemann2D<NS>{} );
    state.fillGhosts();

    const auto compare = []( const auto& actual, const auto& expected )
    {
        const auto a = Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(),
                                                            actual.view() );
        const auto e = Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(),
                                                            expected.view() );
        const auto own =
            actual.indexSpace( Cabana::Grid::Own(), Cabana::Grid::Local() );
        Scalar error = 0;
        for ( long b = own.min( 0 ); b < own.max( 0 ); ++b )
            for ( long i = own.min( 1 ); i < own.max( 1 ); ++i )
                for ( long j = own.min( 2 ); j < own.max( 2 ); ++j )
                    for ( long k = firstK( own ); k < pastLastK( own ); ++k )
                        for ( int c = 0; c < NS::ncons(); ++c )
                            error += std::abs( component( a, b, i, j, k, c ) -
                                               component( e, b, i, j, k, c ) );
        CHECK( error < 1e-10 );
    };

    const FieldT::ExecutionSpace exec;
#ifdef KOKKOS_ENABLE_CUDA
    Kokkos::View<Scalar, FieldT::FieldMemory> duration( "duration" );
#endif
    for ( bool viscous : { false, true } )
        for ( Scalar dt : { 0., 0.001, 0.1 } )
        {
            CAPTURE( viscous, dt );
            params.enabled = viscous;
            FaceFlux<FieldT> split( mesh.localGrid() ),
                total( mesh.localGrid() );
            fv::computeEulerFlux<NS, Weno5JS, Solver>( split, state, params );
            fv::addViscousFlux<NS>( split, state, mesh, params );
            fv::limitFaceFluxes<NS>( state, split, mesh, params, dt );

            heliosk::TimeStep step = dt;
#ifdef KOKKOS_ENABLE_CUDA
            if constexpr ( std::is_same_v<FieldT::ExecutionSpace,
                                          Kokkos::Cuda> )
            {
                Kokkos::deep_copy( exec, duration, dt );
                step = heliosk::TimeStep::fromDevice( duration.data() );
            }
#endif
            fv::computeFaceFluxes<NS, Weno5JS, Solver>( total, state, mesh,
                                                        params, step, exec );
            exec.fence();
            compare( total.flux<0>(), split.flux<0>() );
            compare( total.flux<1>(), split.flux<1>() );
            const auto compare_z = [&]( const auto& a, const auto& b )
            {
                if constexpr ( Dim == 3 )
                    compare( a.template flux<2>(), b.template flux<2>() );
            };
            compare_z( total, split );

            const auto a = Kokkos::create_mirror_view_and_copy(
                Kokkos::HostSpace(), total.limitCounts() );
            const auto e = Kokkos::create_mirror_view_and_copy(
                Kokkos::HostSpace(), split.limitCounts() );
            for ( int c = 0; c < 3; ++c )
                CHECK( a( c ) == e( c ) );
            // The long step deliberately triggers the limiter without
            // attempting to advance the solution.
            if ( dt > 0.01 )
            {
                unsigned long long limited = 0;
                MPI_Allreduce( &a( 1 ), &limited, 1, MPI_UNSIGNED_LONG_LONG,
                               MPI_SUM, MPI_COMM_WORLD );
                CHECK( limited > 0 );
            }
        }
}

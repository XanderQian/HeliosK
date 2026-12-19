#include <cmath>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "../test_index.hpp"
#include "amr/refinement_indicator.hpp"
#include "case/riemann2d.hpp"
#include "equation/rhs.hpp"
#include "field/field.hpp"
#include "hydro/reconstruction/weno5.hpp"
#include "hydro/reconstruction/weno7.hpp"
#include "hydro/riemann/hllc.hpp"
#include "hydro/riemann/wavespeed/pvrs.hpp"
#include "hydro/soundspeed/adiabatic.hpp"
#include "mesh/mesh.hpp"
#include "model/eos/idealgas.hpp"
#include "model/euler_model.hpp"

using heliosk::Dim;
using heliosk::Scalar;
using heliosk::equation::computeRHS;
using heliosk::equation::FaceFlux;
using heliosk::field::Field;
using heliosk::hydro::Adiabatic;
using heliosk::hydro::Weno5JS;
using heliosk::mesh::Mesh;
using heliosk::model::EulerModel;
using heliosk::model::eos::IdealGas;
using heliosk::riemann::HLLC;
using heliosk::riemann::PVRS;
using heliosk::test::blockAt3;
using heliosk::test::kmaxBlock3;
using heliosk::test::kminBlock3;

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
    using FieldT = Field<Scalar, Dim, Euler::CIdx::ncons>;
    FieldT U( "U", mesh.localGrid() );
    FieldT rhs( "rhs", mesh.localGrid() );
    FaceFlux<FieldT> flux( mesh.localGrid() );

    Scalar P0[Euler::PIdx::nprim]{};
    P0[Euler::PIdx::rho] = 1.3;
    P0[Euler::PIdx::u] = 0.7;
    P0[Euler::PIdx::u + 1] = -0.4;
    P0[Euler::PIdx::p] = 1.8;
    Scalar C0[Euler::CIdx::ncons]{};
    Euler::primToCons( P0, C0, params );
    Kokkos::Array<Scalar, Euler::CIdx::ncons> c_init;
    for ( int m = 0; m < Euler::CIdx::ncons; ++m )
        c_init[m] = C0[m];

    auto own = U.indexSpace( Cabana::Grid::Own(), Cabana::Grid::Local() );
    auto u_view = U.view();
    {
        auto host = Kokkos::create_mirror_view( u_view );
        for ( long b = own.min( 0 ); b < own.max( 0 ); ++b )
            for ( long i = own.min( 1 ); i < own.max( 1 ); ++i )
                for ( long j = own.min( 2 ); j < own.max( 2 ); ++j )
                    for ( long k = kminBlock3( own ); k < kmaxBlock3( own );
                          ++k )
                        for ( int c = 0; c < Euler::CIdx::ncons; ++c )
                            blockAt3( host, b, i, j, k, c ) = c_init[c];
        Kokkos::deep_copy( u_view, host );
    }
    Kokkos::fence();

    U.fillGhosts();
    computeRHS<Euler, Weno5JS, Riemann>( rhs, U, flux, mesh, params );
    Kokkos::fence();

    auto r_host =
        Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(), rhs.view() );
    for ( long b = own.min( 0 ); b < own.max( 0 ); ++b )
        for ( long i = own.min( 1 ); i < own.max( 1 ); ++i )
            for ( long j = own.min( 2 ); j < own.max( 2 ); ++j )
                for ( long k = kminBlock3( own ); k < kmaxBlock3( own ); ++k )
                    for ( int m = 0; m < Euler::CIdx::ncons; ++m )
                        REQUIRE( blockAt3( r_host, b, i, j, k, m ) ==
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
    using FieldT = Field<Scalar, Dim, Euler::CIdx::ncons>;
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
                    for ( long k = kminBlock3( own_cells );
                          k < kmaxBlock3( own_cells ); ++k )
                    {
                        const Scalar x = x0[0] + ( ( i - ng ) + 0.5 ) * dx;
                        const Scalar y = x0[1] + ( ( j - ng ) + 0.5 ) * dy;
                        Scalar P[Euler::PIdx::nprim]{};
                        P[Euler::PIdx::rho] = 1.0 + 0.2 *
                                                        std::sin( two_pi * x ) *
                                                        std::cos( two_pi * y );
                        P[Euler::PIdx::u] = 0.4;
                        P[Euler::PIdx::u + 1] = -0.3;
                        P[Euler::PIdx::p] = 1.0 + 0.1 * std::cos( two_pi * x );
                        Scalar C[Euler::CIdx::ncons];
                        Euler::primToCons( P, C, params );
                        for ( int m = 0; m < Euler::CIdx::ncons; ++m )
                            blockAt3( host, b, i, j, k, m ) = C[m];
                    }
        }
        Kokkos::deep_copy( u_view, host );
    }
    Kokkos::fence();

    U.fillGhosts();
    computeRHS<Euler, Weno5JS, Riemann>( rhs, U, flux, mesh, params );
    Kokkos::fence();

    auto own = rhs.indexSpace( Cabana::Grid::Own(), Cabana::Grid::Local() );
    auto r_host =
        Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(), rhs.view() );
    Scalar local_sum[Euler::CIdx::ncons]{};
    for ( long b = own.min( 0 ); b < own.max( 0 ); ++b )
        for ( long i = own.min( 1 ); i < own.max( 1 ); ++i )
            for ( long j = own.min( 2 ); j < own.max( 2 ); ++j )
                for ( long k = kminBlock3( own ); k < kmaxBlock3( own ); ++k )
                    for ( int m = 0; m < Euler::CIdx::ncons; ++m )
                        local_sum[m] += blockAt3( r_host, b, i, j, k, m );

    Scalar global_sum[Euler::CIdx::ncons]{};
    MPI_Allreduce( local_sum, global_sum, Euler::CIdx::ncons, MPI_DOUBLE,
                   MPI_SUM, MPI_COMM_WORLD );
    for ( int m = 0; m < Euler::CIdx::ncons; ++m )
        REQUIRE( global_sum[m] == Catch::Approx( 0.0 ).margin( 1e-11 ) );
}

TEST_CASE(
    "Overlapped WENO faces match a complete halo followed by one flux pass",
    "[amr][equation][overlap]" )
{
    using FieldT = Field<Scalar, Dim, Euler::CIdx::ncons>;
    using Region = heliosk::equation::FaceRegion;
    using Recon = heliosk::hydro::Weno7JS;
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
    if constexpr ( Dim == 3 )
    {
        cells[2] = 1;
        blocks[2] = 1;
    }
    Mesh<Scalar, Dim> mesh( MPI_COMM_WORLD, low, high, cells, periodic, 4, 0,
                            blocks, Mesh<Scalar, Dim>::defaultRefineDim(),
                            Order::Hilbert );
    FieldT state( "state", mesh.localGrid() );
    heliosk::cases::initializeCase( mesh, state, params,
                                    heliosk::cases::Riemann2D<Euler>{} );
    FaceFlux<FieldT> split( mesh.localGrid() ), complete( mesh.localGrid() );
    using heliosk::equation::computeEulerFlux;
    int launched = 0;
    const auto interior = [&]
    {
        ++launched;
        computeEulerFlux<Euler, Recon, Riemann>( split, state, params,
                                                 Region::Interior );
    };
    state.fillGhosts(
        heliosk::amr::AdmissibleStatePred<Euler>{ params }, []( int ) {},
        interior );
    int ranks = 0;
    MPI_Comm_size( MPI_COMM_WORLD, &ranks );
    REQUIRE( launched == int( ranks > 1 && mesh.numLocalBlocks() > 0 ) );
    if ( !launched )
        interior();
    computeEulerFlux<Euler, Recon, Riemann>( split, state, params,
                                             Region::Boundary );
    computeEulerFlux<Euler, Recon, Riemann>( complete, state, params );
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
                    for ( long k = kminBlock3( own ); k < kmaxBlock3( own );
                          ++k )
                        for ( int m = 0; m < Euler::ncons(); ++m )
                            CHECK( blockAt3( a, b, i, j, k, m ) ==
                                   blockAt3( e, b, i, j, k, m ) );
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

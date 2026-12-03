#include <cmath>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "equation/rhs.hpp"
#include "field/field.hpp"
#include "hydro/reconstruction/weno.hpp"
#include "hydro/riemann/hllc.hpp"
#include "hydro/riemann/wavespeed/pvrs.hpp"
#include "hydro/soundspeed/adiabatic.hpp"
#include "mesh/mesh.hpp"
#include "model/eos/idealgas.hpp"
#include "model/euler_model.hpp"

using heliosk::Dim;
using heliosk::Scalar;
using heliosk::equation::computeRHS;
using heliosk::equation::FaceFluxWorkspace;
using heliosk::field::Field;
using heliosk::hydro::Adiabatic;
using heliosk::hydro::Weno5;
using heliosk::mesh::Mesh;
using heliosk::model::EulerModel;
using heliosk::model::eos::IdealGas;
using heliosk::riemann::HLLC;
using heliosk::riemann::PVRS;

using Euler = EulerModel<IdealGas>;
using Sound = Adiabatic<Euler>;
using Wave = PVRS<Euler, Sound>;
using Riemann = HLLC<Euler, Wave>;

TEST_CASE( "Euler RHS preserves uniform freestream", "[equation]" )
{
    constexpr Euler::Params params{ 1.4 };
    std::array<Scalar, Dim> low{}, high{};
    std::array<int, Dim> ncells{};
    std::array<bool, Dim> periodic{};
    for ( std::size_t d = 0; d < Dim; ++d )
    {
        low[d] = 0.0;
        high[d] = 1.0;
        ncells[d] = 8;
        periodic[d] = true;
    }

    Mesh<Scalar, Dim> mesh( MPI_COMM_WORLD, low, high, ncells, periodic,
                            Weno5::requiredNumGhost() );
    using FieldT = Field<Scalar, Dim, Euler::CIdx::ncons>;
    FieldT U( "U", mesh.localGrid() );
    FieldT rhs( "rhs", mesh.localGrid() );
    FaceFluxWorkspace<FieldT> ws( mesh.localGrid() );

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
    Kokkos::parallel_for(
        "init_freestream",
        Cabana::Grid::createExecutionPolicy( own,
                                             Kokkos::DefaultExecutionSpace() ),
        KOKKOS_LAMBDA( const int i, const int j, const int k, const int c ) {
            u_view( i, j, k, c ) = c_init[c];
        } );
    Kokkos::fence();

    U.fillGhosts();
    computeRHS<Euler, Weno5, Riemann>( rhs, U, ws, mesh, params );
    Kokkos::fence();

    auto r_host =
        Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(), rhs.view() );
    for ( long i = own.min( 0 ); i < own.max( 0 ); ++i )
        for ( long j = own.min( 1 ); j < own.max( 1 ); ++j )
            for ( long k = own.min( 2 ); k < own.max( 2 ); ++k )
                for ( int m = 0; m < Euler::CIdx::ncons; ++m )
                    REQUIRE( r_host( i, j, k, m ) ==
                             Catch::Approx( 0.0 ).margin( 1e-12 ) );
}

TEST_CASE( "Euler RHS flux divergence telescopes to zero on periodic mesh",
           "[equation]" )
{
    constexpr Euler::Params params{ 1.4 };
    std::array<Scalar, Dim> low = { 0.0, 0.0, 0.0 };
    std::array<Scalar, Dim> high = { 1.0, 1.0, 1.0 };
    std::array<int, Dim> ncells = { 8, 8, 4 };
    std::array<bool, Dim> periodic = { true, true, true };

    Mesh<Scalar, Dim> mesh( MPI_COMM_WORLD, low, high, ncells, periodic,
                            Weno5::requiredNumGhost() );
    using FieldT = Field<Scalar, Dim, Euler::CIdx::ncons>;
    FieldT U( "U", mesh.localGrid() );
    FieldT rhs( "rhs", mesh.localGrid() );
    FaceFluxWorkspace<FieldT> ws( mesh.localGrid() );

    auto own_cells = mesh.localGrid()->indexSpace(
        Cabana::Grid::Own(), Cabana::Grid::Cell(), Cabana::Grid::Local() );
    auto global_cells = mesh.localGrid()->indexSpace(
        Cabana::Grid::Own(), Cabana::Grid::Cell(), Cabana::Grid::Global() );
    const long off_i = global_cells.min( 0 ) - own_cells.min( 0 );
    const long off_j = global_cells.min( 1 ) - own_cells.min( 1 );
    const Scalar dx = mesh.cellSize( 0 );
    const Scalar dy = mesh.cellSize( 1 );

    auto u_view = U.view();
    constexpr Scalar two_pi = 6.28318530717958647692;
    Kokkos::parallel_for(
        "init_periodic_wave",
        Cabana::Grid::createExecutionPolicy( own_cells,
                                             Kokkos::DefaultExecutionSpace() ),
        KOKKOS_LAMBDA( const int i, const int j, const int k ) {
            const Scalar x = ( ( i + off_i ) + 0.5 ) * dx;
            const Scalar y = ( ( j + off_j ) + 0.5 ) * dy;
            Scalar P[Euler::PIdx::nprim]{};
            P[Euler::PIdx::rho] = 1.0 + 0.2 * Kokkos::sin( two_pi * x ) *
                                            Kokkos::cos( two_pi * y );
            P[Euler::PIdx::u] = 0.4;
            P[Euler::PIdx::u + 1] = -0.3;
            P[Euler::PIdx::p] = 1.0 + 0.1 * Kokkos::cos( two_pi * x );
            Scalar C[Euler::CIdx::ncons];
            Euler::primToCons( P, C, params );
            for ( int m = 0; m < Euler::CIdx::ncons; ++m )
                u_view( i, j, k, m ) = C[m];
        } );
    Kokkos::fence();

    U.fillGhosts();
    computeRHS<Euler, Weno5, Riemann>( rhs, U, ws, mesh, params );
    Kokkos::fence();

    auto own = rhs.indexSpace( Cabana::Grid::Own(), Cabana::Grid::Local() );
    auto r_host =
        Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(), rhs.view() );
    Scalar local_sum[Euler::CIdx::ncons]{};
    for ( long i = own.min( 0 ); i < own.max( 0 ); ++i )
        for ( long j = own.min( 1 ); j < own.max( 1 ); ++j )
            for ( long k = own.min( 2 ); k < own.max( 2 ); ++k )
                for ( int m = 0; m < Euler::CIdx::ncons; ++m )
                    local_sum[m] += r_host( i, j, k, m );

    Scalar global_sum[Euler::CIdx::ncons]{};
    MPI_Allreduce( local_sum, global_sum, Euler::CIdx::ncons, MPI_DOUBLE,
                   MPI_SUM, MPI_COMM_WORLD );
    for ( int m = 0; m < Euler::CIdx::ncons; ++m )
        REQUIRE( global_sum[m] == Catch::Approx( 0.0 ).margin( 1e-11 ) );
}

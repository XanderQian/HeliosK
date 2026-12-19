#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "../test_index.hpp"
#include "amr/refinement_indicator.hpp"
#include "boundary/boundary_set.hpp"
#include "config.hpp"
#include "field/field.hpp"
#include "mesh/mesh.hpp"

using heliosk::Dim;
using heliosk::EOSParams;
using heliosk::LayoutType;
using heliosk::MemorySpace;
using heliosk::ModelType;
using heliosk::Scalar;
using heliosk::amr::isAdmissibleState;
using heliosk::boundary::BoundarySet;
using heliosk::field::Field;
using heliosk::mesh::Mesh;
using heliosk::test::blockAt3;
using heliosk::test::kmaxBlock3;
using heliosk::test::kminBlock3;

TEST_CASE( "AdaptiveMesh Halo reproduces smooth linear profiles across 3 "
           "periodic levels and preserves positivity at strong jumps",
           "[amr][halo]" )
{
    constexpr int ng = 3;
    constexpr EOSParams params{ 1.4 };

    std::array<Scalar, Dim> low{}, high{};
    high.fill( Scalar( 4.0 ) );
    std::array<int, Dim> ncells{}, block_hint{};
    ncells.fill( 32 );
    block_hint.fill( 8 );
    if constexpr ( Dim == 3 )
    {
        ncells[2] = 1;
        block_hint[2] = 1;
    }
    std::array<bool, Dim> periodic{};
    periodic.fill( true );

    using Order = Cabana::Grid::AdaptiveBlockOrder;
    auto order = Order::Morton;
    SECTION( "Morton partitions" ) {}
    SECTION( "Hilbert partitions" ) { order = Order::Hilbert; }
    Mesh<Scalar, Dim> mesh( MPI_COMM_WORLD, low, high, ncells, periodic, ng, 2,
                            block_hint, Mesh<Scalar, Dim>::defaultRefineDim(),
                            order );

    // Refine center blocks twice -> levels 0, 1, 2.
    for ( int pass = 0; pass < 2; ++pass )
    {
        const auto& ggrid = *mesh.globalGrid();
        std::vector<Cabana::Grid::RefineFlag> flags(
            ggrid.numLocalLeaves(), Cabana::Grid::RefineFlag::Keep );
        for ( int lid = 0; lid < ggrid.numLocalLeaves(); ++lid )
        {
            const auto x0 = ggrid.blockLowCorner( ggrid.localLeaf( lid ) );
            if ( x0[0] >= Scalar( 1.5 ) && x0[0] < Scalar( 2.5 ) &&
                 x0[1] >= Scalar( 1.5 ) && x0[1] < Scalar( 2.5 ) )
            {
                flags[lid] = Cabana::Grid::RefineFlag::Refine;
            }
        }
        mesh.adapt( flags, 0 );
    }
    REQUIRE( mesh.globalGrid()->checkBalanceInvariant() );

    using FieldT = Field<Scalar, Dim, ModelType::CIdx::ncons,
                         Cabana::Grid::Cell, LayoutType, MemorySpace>;
    FieldT field( "u", mesh.localGrid() );
    BoundarySet<ModelType, Dim> bc;

    const heliosk::amr::AdmissibleStatePred<ModelType> is_admissible{ params };
    auto fill_level_bc = [&]( const int level )
    { bc.fillPhysicalBoundaries( mesh, field, params, level ); };

    auto exactCons = [&]( const Scalar x, const Scalar y, Scalar* C )
    {
        Scalar P[ModelType::PIdx::nprim]{};
        P[ModelType::PIdx::rho] =
            Scalar( 2.0 ) + Scalar( 0.25 ) * x + Scalar( 0.15 ) * y;
        P[ModelType::PIdx::u] = Scalar( 0.3 );
        P[ModelType::PIdx::u + 1] = Scalar( -0.2 );
        P[ModelType::PIdx::p] =
            Scalar( 1.5 ) + Scalar( 0.1 ) * x + Scalar( 0.2 ) * y;
        ModelType::primToCons( P, C, params );
    };

    const auto& ggrid = *mesh.globalGrid();
    const auto& shape = ggrid.shape();
    auto own = field.indexSpace( Cabana::Grid::Own(), Cabana::Grid::Local() );
    auto ghost =
        field.indexSpace( Cabana::Grid::Ghost(), Cabana::Grid::Local() );

    // Populate owned cells with the linear profile.
    {
        auto h = Kokkos::create_mirror_view( field.view() );
        Kokkos::deep_copy( h, Scalar( -999.0 ) );
        for ( long lid = own.min( 0 ); lid < own.max( 0 ); ++lid )
        {
            const auto& blk = ggrid.localLeaf( static_cast<int>( lid ) );
            const auto x0 = ggrid.blockLowCorner( blk );
            const Scalar dx = ggrid.cellSize( blk.level, 0 );
            const Scalar dy = ggrid.cellSize( blk.level, 1 );
            for ( long k = kminBlock3( own ); k < kmaxBlock3( own ); ++k )
                for ( long j = own.min( 2 ); j < own.max( 2 ); ++j )
                    for ( long i = own.min( 1 ); i < own.max( 1 ); ++i )
                    {
                        Scalar C[ModelType::CIdx::ncons];
                        exactCons( x0[0] + ( ( i - ng ) + Scalar( 0.5 ) ) * dx,
                                   x0[1] + ( ( j - ng ) + Scalar( 0.5 ) ) * dy,
                                   C );
                        for ( int m = 0; m < ModelType::CIdx::ncons; ++m )
                            blockAt3( h, lid, i, j, k, m ) = C[m];
                    }
        }
        Kokkos::deep_copy( field.view(), h );
    }

    field.fillGhosts( is_admissible, fill_level_bc );

    // Every ghost cell away from the periodic wrap jump at 0 / 4 must match
    // the exact linear profile to machine precision.
    {
        auto h = Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(),
                                                      field.view() );
        Scalar local_max_err = Scalar( 0.0 );
        for ( long lid = ghost.min( 0 ); lid < ghost.max( 0 ); ++lid )
        {
            const auto& blk = ggrid.localLeaf( static_cast<int>( lid ) );
            const auto x0 = ggrid.blockLowCorner( blk );
            const Scalar dx = ggrid.cellSize( blk.level, 0 );
            const Scalar dy = ggrid.cellSize( blk.level, 1 );

            if ( x0[0] < Scalar( 0.6 ) || x0[0] > Scalar( 2.8 ) ||
                 x0[1] < Scalar( 0.6 ) || x0[1] > Scalar( 2.8 ) )
            {
                continue;
            }

            for ( long k = kminBlock3( ghost ); k < kmaxBlock3( ghost ); ++k )
                for ( long j = ghost.min( 2 ); j < ghost.max( 2 ); ++j )
                    for ( long i = ghost.min( 1 ); i < ghost.max( 1 ); ++i )
                    {
                        const Scalar x =
                            x0[0] + ( ( i - ng ) + Scalar( 0.5 ) ) * dx;
                        const Scalar y =
                            x0[1] + ( ( j - ng ) + Scalar( 0.5 ) ) * dy;
                        Scalar Cex[ModelType::CIdx::ncons];
                        exactCons( x, y, Cex );
                        for ( int m = 0; m < ModelType::CIdx::ncons; ++m )
                        {
                            local_max_err = std::max(
                                local_max_err,
                                std::abs( blockAt3( h, lid, i, j, k, m ) -
                                          Cex[m] ) );
                        }
                    }
        }

        Scalar global_max_err = Scalar( 0.0 );
        MPI_Allreduce( &local_max_err, &global_max_err, 1, MPI_DOUBLE, MPI_MAX,
                       MPI_COMM_WORLD );
        REQUIRE( global_max_err < 1.0e-13 );
    }

    // Extreme blast-wave pressure jump (10^6 : 1) with supersonic kinetic
    // energy must remain strictly positive in every ghost cell after C->F fill.
    {
        auto h = Kokkos::create_mirror_view( field.view() );
        for ( long lid = own.min( 0 ); lid < own.max( 0 ); ++lid )
        {
            const auto& blk = ggrid.localLeaf( static_cast<int>( lid ) );
            const auto x0 = ggrid.blockLowCorner( blk );
            const Scalar dx = ggrid.cellSize( blk.level, 0 );
            for ( long k = kminBlock3( own ); k < kmaxBlock3( own ); ++k )
                for ( long j = own.min( 2 ); j < own.max( 2 ); ++j )
                    for ( long i = own.min( 1 ); i < own.max( 1 ); ++i )
                    {
                        const Scalar x =
                            x0[0] + ( ( i - ng ) + Scalar( 0.5 ) ) * dx;
                        Scalar P[ModelType::PIdx::nprim]{};
                        P[ModelType::PIdx::rho] =
                            ( x < Scalar( 2.0 ) ) ? 10.0 : 0.01;
                        P[ModelType::PIdx::u] =
                            ( x < Scalar( 2.0 ) ) ? 25.0 : -15.0;
                        P[ModelType::PIdx::p] =
                            ( x < Scalar( 2.0 ) ) ? 1.0e4 : 1.0e-2;
                        Scalar C[ModelType::CIdx::ncons];
                        ModelType::primToCons( P, C, params );
                        for ( int m = 0; m < ModelType::CIdx::ncons; ++m )
                            blockAt3( h, lid, i, j, k, m ) = C[m];
                    }
        }
        Kokkos::deep_copy( field.view(), h );
        field.fillGhosts( is_admissible, fill_level_bc );

        auto hafter = Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(),
                                                           field.view() );
        int bad = 0;
        for ( long lid = ghost.min( 0 ); lid < ghost.max( 0 ); ++lid )
        {
            for ( long k = kminBlock3( ghost ); k < kmaxBlock3( ghost ); ++k )
                for ( long j = ghost.min( 2 ); j < ghost.max( 2 ); ++j )
                    for ( long i = ghost.min( 1 ); i < ghost.max( 1 ); ++i )
                    {
                        Scalar C[ModelType::CIdx::ncons];
                        Scalar P[ModelType::PIdx::nprim];
                        for ( int m = 0; m < ModelType::CIdx::ncons; ++m )
                            C[m] = blockAt3( hafter, lid, i, j, k, m );
                        ModelType::consToPrim( C, P, params );
                        if ( !( P[ModelType::PIdx::rho] > 0.0 &&
                                P[ModelType::PIdx::p] > 0.0 ) )
                        {
                            ++bad;
                        }
                    }
        }
        int global_bad = 0;
        MPI_Allreduce( &bad, &global_bad, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD );
        REQUIRE( global_bad == 0 );
    }
    (void)shape;
}

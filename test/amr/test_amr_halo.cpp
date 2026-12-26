#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <vector>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "../mesh/conserved_integral.hpp"
#include "amr/refinement_indicator.hpp"
#include "boundary/physical_boundary.hpp"
#include "mesh/field.hpp"
#include "mesh/mesh.hpp"
#include "solver/compressible_scheme.hpp"

using heliosk::Dim;
using heliosk::EOSParams;
using heliosk::LayoutType;
using heliosk::MemorySpace;
using heliosk::ModelType;
using heliosk::Scalar;
using heliosk::amr::isAdmissibleState;
using heliosk::boundary::DomainBoundary;
using heliosk::mesh::component;
using heliosk::mesh::Field;
using heliosk::mesh::Mesh;
using heliosk::test::firstK;
using heliosk::test::pastLastK;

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

    using FieldT = Field<Scalar, Dim, ModelType::ConservedIndex::ncons,
                         Cabana::Grid::Cell, LayoutType, MemorySpace>;
    FieldT field( "u", mesh.localGrid() );
    DomainBoundary<ModelType, Dim> bc;

    const heliosk::amr::AdmissibleProlongation<ModelType> is_admissible{
        params };
    auto fill_level_bc = [&]( const int level )
    { bc.fillPhysicalBoundaries( mesh, field, params, level ); };

    auto exactCons = [&]( const Scalar x, const Scalar y, Scalar* C )
    {
        Scalar P[ModelType::PrimitiveIndex::nprim]{};
        P[ModelType::PrimitiveIndex::rho] =
            Scalar( 2.0 ) + Scalar( 0.25 ) * x + Scalar( 0.15 ) * y;
        P[ModelType::PrimitiveIndex::u] = Scalar( 0.3 );
        P[ModelType::PrimitiveIndex::u + 1] = Scalar( -0.2 );
        P[ModelType::PrimitiveIndex::p] =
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
            for ( long k = firstK( own ); k < pastLastK( own ); ++k )
                for ( long j = own.min( 2 ); j < own.max( 2 ); ++j )
                    for ( long i = own.min( 1 ); i < own.max( 1 ); ++i )
                    {
                        Scalar C[ModelType::ConservedIndex::ncons];
                        exactCons( x0[0] + ( ( i - ng ) + Scalar( 0.5 ) ) * dx,
                                   x0[1] + ( ( j - ng ) + Scalar( 0.5 ) ) * dy,
                                   C );
                        for ( int m = 0; m < ModelType::ConservedIndex::ncons;
                              ++m )
                            component( h, lid, i, j, k, m ) = C[m];
                    }
        }
        Kokkos::deep_copy( field.view(), h );
    }

    // Changing stencil width must preserve the allocation offset. Compare
    // faces, edges and corners to a full unconstrained exchange on all levels,
    // including periodic seams. Leave unrequested outer layers untouched.
    {
        REQUIRE_THROWS_AS( field.fillGhosts( -1 ), std::invalid_argument );
        REQUIRE_THROWS_AS( field.fillGhosts( ng + 1 ), std::invalid_argument );
        auto initial = Kokkos::create_mirror( field.view() );
        Kokkos::deep_copy( initial, field.view() );
        field.fillGhosts();
        auto full = Kokkos::create_mirror( field.view() );
        Kokkos::deep_copy( full, field.view() );
        for ( const int width : { 1, 0, 2, 1 } )
        {
            CAPTURE( width );
            Kokkos::deep_copy( field.view(), initial );
            field.fillGhosts( width );
            const auto actual = Kokkos::create_mirror_view_and_copy(
                Kokkos::HostSpace(), field.view() );
            int bad = 0;
            for ( long b = ghost.min( 0 ); b < ghost.max( 0 ); ++b )
                for ( long k = firstK( ghost ); k < pastLastK( ghost ); ++k )
                    for ( long j = ghost.min( 2 ); j < ghost.max( 2 ); ++j )
                        for ( long i = ghost.min( 1 ); i < ghost.max( 1 ); ++i )
                        {
                            const bool active = i >= own.min( 1 ) - width &&
                                                i < own.max( 1 ) + width &&
                                                j >= own.min( 2 ) - width &&
                                                j < own.max( 2 ) + width &&
                                                k >= firstK( own ) - width &&
                                                k < pastLastK( own ) + width;
                            const auto& expected = active ? full : initial;
                            for ( int m = 0; m < FieldT::num_components; ++m )
                                bad += component( actual, b, i, j, k, m ) !=
                                       component( expected, b, i, j, k, m );
                        }
            int global_bad = 0;
            MPI_Allreduce( &bad, &global_bad, 1, MPI_INT, MPI_SUM,
                           MPI_COMM_WORLD );
            REQUIRE( global_bad == 0 );
        }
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

            for ( long k = firstK( ghost ); k < pastLastK( ghost ); ++k )
                for ( long j = ghost.min( 2 ); j < ghost.max( 2 ); ++j )
                    for ( long i = ghost.min( 1 ); i < ghost.max( 1 ); ++i )
                    {
                        const Scalar x =
                            x0[0] + ( ( i - ng ) + Scalar( 0.5 ) ) * dx;
                        const Scalar y =
                            x0[1] + ( ( j - ng ) + Scalar( 0.5 ) ) * dy;
                        Scalar Cex[ModelType::ConservedIndex::ncons];
                        exactCons( x, y, Cex );
                        for ( int m = 0; m < ModelType::ConservedIndex::ncons;
                              ++m )
                        {
                            local_max_err = std::max(
                                local_max_err,
                                std::abs( component( h, lid, i, j, k, m ) -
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
            for ( long k = firstK( own ); k < pastLastK( own ); ++k )
                for ( long j = own.min( 2 ); j < own.max( 2 ); ++j )
                    for ( long i = own.min( 1 ); i < own.max( 1 ); ++i )
                    {
                        const Scalar x =
                            x0[0] + ( ( i - ng ) + Scalar( 0.5 ) ) * dx;
                        Scalar P[ModelType::PrimitiveIndex::nprim]{};
                        P[ModelType::PrimitiveIndex::rho] =
                            ( x < Scalar( 2.0 ) ) ? 10.0 : 0.01;
                        P[ModelType::PrimitiveIndex::u] =
                            ( x < Scalar( 2.0 ) ) ? 25.0 : -15.0;
                        P[ModelType::PrimitiveIndex::p] =
                            ( x < Scalar( 2.0 ) ) ? 1.0e4 : 1.0e-2;
                        Scalar C[ModelType::ConservedIndex::ncons];
                        ModelType::primToCons( P, C, params );
                        for ( int m = 0; m < ModelType::ConservedIndex::ncons;
                              ++m )
                            component( h, lid, i, j, k, m ) = C[m];
                    }
        }
        Kokkos::deep_copy( field.view(), h );
        field.fillGhosts( is_admissible, fill_level_bc );

        auto hafter = Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(),
                                                           field.view() );
        int bad = 0;
        for ( long lid = ghost.min( 0 ); lid < ghost.max( 0 ); ++lid )
        {
            for ( long k = firstK( ghost ); k < pastLastK( ghost ); ++k )
                for ( long j = ghost.min( 2 ); j < ghost.max( 2 ); ++j )
                    for ( long i = ghost.min( 1 ); i < ghost.max( 1 ); ++i )
                    {
                        Scalar C[ModelType::ConservedIndex::ncons];
                        Scalar P[ModelType::PrimitiveIndex::nprim];
                        for ( int m = 0; m < ModelType::ConservedIndex::ncons;
                              ++m )
                            C[m] = component( hafter, lid, i, j, k, m );
                        ModelType::consToPrim( C, P, params );
                        if ( !( P[ModelType::PrimitiveIndex::rho] > 0.0 &&
                                P[ModelType::PrimitiveIndex::p] > 0.0 ) )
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

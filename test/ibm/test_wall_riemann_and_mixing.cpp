#include "initial_conditions/mach3_flow.hpp"
#include "solver/compressible_flow.hpp"
#include <array>
#include <cmath>
#include <mpi.h>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "../mesh/conserved_integral.hpp"
#include "boundary/physical_boundary.hpp"
#include "finite_volume/face_flux.hpp"
#include "ibm/conservative_mixing.hpp"
#include "ibm/cut_cell_flux_balance.hpp"
#include "ibm/cut_cell_mesh.hpp"
#include "ibm/ghost_extrapolation.hpp"
#include "ibm/solid_geometry.hpp"
#include "ibm/wall_riemann.hpp"
#include "mesh/field.hpp"
#include "mesh/mesh.hpp"
#include "solver/compressible_scheme.hpp"

using heliosk::Dim;
using heliosk::EOSParams;
using heliosk::LayoutType;
using heliosk::MemorySpace;
using heliosk::ModelType;
using heliosk::ReconstructorType;
using heliosk::RiemannType;
using heliosk::Scalar;
using heliosk::SoundSpeedType;
using heliosk::boundary::DomainBoundary;
using heliosk::finite_volume::FaceFlux;
using heliosk::ibm::applyConservativeMixing;
using heliosk::ibm::CutCellMesh;
using heliosk::ibm::ExactWallRiemann;
using heliosk::ibm::extrapolateSolidGhosts;
using heliosk::ibm::ExtrapolationOrder;
using heliosk::ibm::prepareMixingNeighborhoods;
using heliosk::ibm::SolidGeometry;
using heliosk::ibm::SphereConfig;
using heliosk::mesh::component;
using heliosk::mesh::Field;
using heliosk::mesh::Mesh;
using heliosk::test::firstK;
using heliosk::test::pastLastK;

namespace wall_test
{

inline constexpr auto cutAlphaAt = []( const auto& v, const int cb,
                                       const long i, const long j,
                                       const long k ) -> decltype( auto )
{
    if constexpr ( std::decay_t<decltype( v )>::rank == 4 )
        return v( cb, i, j, k );
    else
        return v( cb, i, j );
};

} // namespace wall_test

using WallRiemann = ExactWallRiemann<ModelType, SoundSpeedType>;

TEST_CASE( "ExactWallRiemann matches analytical asymptotic limits",
           "[ibm][riemann]" )
{
    constexpr EOSParams params{ 1.4 };
    constexpr int nprim = ModelType::PrimitiveIndex::nprim;
    constexpr int ncons = ModelType::ConservedIndex::ncons;

    Scalar n_wall[Dim]{};
    n_wall[0] = Scalar( 1.0 ); // solid -> fluid along +x

    Scalar P[nprim]{};
    P[ModelType::PrimitiveIndex::rho] = Scalar( 1.4 );
    P[ModelType::PrimitiveIndex::p] = Scalar( 1.0 );
    const Scalar c = SoundSpeedType::evaluate( P, params ); // 1.0

    // 1. Zero normal velocity: p* == p, wall flux momentum = p * n_wall.
    P[ModelType::PrimitiveIndex::u] = Scalar( 0.0 );
    P[ModelType::PrimitiveIndex::u + 1] =
        Scalar( 3.5 ); // purely tangential slip
    REQUIRE( WallRiemann::wallPressure<Dim>( P, n_wall, params ) ==
             Catch::Approx( Scalar( 1.0 ) ).margin( 1.0e-14 ) );
    Scalar Fw[ncons]{};
    WallRiemann::wallFlux<Dim>( P, n_wall, params, Fw );
    REQUIRE( Fw[ModelType::ConservedIndex::rho] == Scalar( 0.0 ) );
    REQUIRE( Fw[ModelType::ConservedIndex::rhou] ==
             Catch::Approx( Scalar( 1.0 ) ) );
    REQUIRE( Fw[ModelType::ConservedIndex::rhou + 1] == Scalar( 0.0 ) );
    REQUIRE( Fw[ModelType::ConservedIndex::E] == Scalar( 0.0 ) );

    // 2. Weak acoustic compression and expansion: p* = p - rho * c * u_n.
    const Scalar eps_u = Scalar( 1.0e-4 ) * c;
    P[ModelType::PrimitiveIndex::u] = -eps_u;
    const Scalar p_ac_comp =
        WallRiemann::wallPressure<Dim>( P, n_wall, params );
    REQUIRE( p_ac_comp ==
             Catch::Approx( Scalar( 1.0 ) +
                            P[ModelType::PrimitiveIndex::rho] * c * eps_u )
                 .margin( 1.0e-8 ) );

    P[ModelType::PrimitiveIndex::u] = eps_u;
    const Scalar p_ac_exp = WallRiemann::wallPressure<Dim>( P, n_wall, params );
    REQUIRE( p_ac_exp ==
             Catch::Approx( Scalar( 1.0 ) -
                            P[ModelType::PrimitiveIndex::rho] * c * eps_u )
                 .margin( 1.0e-8 ) );

    // 3. Strong shock limit: p* ~ 0.5 * (gamma + 1) * rho * u_n^2.
    const Scalar u_strong = Scalar( -20.0 ) * c;
    P[ModelType::PrimitiveIndex::u] = u_strong;
    const Scalar p_shock = WallRiemann::wallPressure<Dim>( P, n_wall, params );
    const Scalar p_asym = Scalar( 0.5 ) * ( params.gamma + Scalar( 1.0 ) ) *
                          P[ModelType::PrimitiveIndex::rho] * u_strong *
                          u_strong;
    REQUIRE( p_shock == Catch::Approx( p_asym ).epsilon( 1.0e-2 ) );

    // 4. Vacuum floor under extreme rarefaction.
    P[ModelType::PrimitiveIndex::u] = Scalar( 50.0 ) * c;
    const Scalar p_vac = WallRiemann::wallPressure<Dim>( P, n_wall, params );
    REQUIRE( p_vac >= Scalar( 1.0e-13 ) );
}

TEST_CASE( "ConservativeMixing conserves mass/momentum/energy across small "
           "cut cells and MPI",
           "[ibm][mixing]" )
{
    constexpr EOSParams params{ 1.4 };
    constexpr int ncons = ModelType::ConservedIndex::ncons;
    constexpr int nprim = ModelType::PrimitiveIndex::nprim;
    const int ng = ReconstructorType::requiredNumGhost();

    std::array<Scalar, Dim> low{}, high{};
    high.fill( Scalar( 1.0 ) );
    std::array<int, Dim> ncells{}, block_hint{};
    ncells.fill( 16 );
    block_hint.fill( 8 );
    std::array<bool, Dim> periodic{};
    periodic.fill( false );

    Mesh<Scalar, Dim> mesh( MPI_COMM_WORLD, low, high, ncells, periodic, ng, 0,
                            block_hint );

    SolidGeometry<Dim> scene;
    SphereConfig sp;
    sp.center.fill( Scalar( 0.5 ) );
    // Radius chosen off-grid so multiple tiny cut cells appear naturally.
    sp.radius = Scalar( 0.2137 );
    scene.addSphere( sp );
    scene.build();

    CutCellMesh<Scalar, Dim, MemorySpace> cut_mesh;
    cut_mesh.rebuild( mesh, scene, ng );

    using FieldT =
        Field<Scalar, Dim, ncons, Cabana::Grid::Cell, LayoutType, MemorySpace>;
    FieldT state( "state", mesh.localGrid() );
    FieldT tentative( "tentative", mesh.localGrid() );
    FieldT rhs( "rhs", mesh.localGrid() );
    Kokkos::deep_copy( state.view(), Scalar( 0.0 ) );
    Kokkos::deep_copy( tentative.view(), Scalar( 0.0 ) );
    Kokkos::deep_copy( rhs.view(), Scalar( 0.0 ) );

    // Verify exact discrete conservation of sum(alpha_i * (U_i + dt*R_i)) ==
    // sum(W_hat_i) across MPI ranks.
    const Scalar dt = Scalar( 1.0e-3 );
    auto own = state.indexSpace( Cabana::Grid::Own(), Cabana::Grid::Local() );
    const auto& ggrid = *mesh.globalGrid();
    const int nlocal = ggrid.numLocalLeaves();

    auto h_blk_cls = Kokkos::create_mirror_view_and_copy(
        Kokkos::HostSpace(), cut_mesh.blockClasses() );
    auto h_to_cut = Kokkos::create_mirror_view_and_copy(
        Kokkos::HostSpace(), cut_mesh.blockToCutIndex() );
    typename CutCellMesh<Scalar, Dim,
                         MemorySpace>::CellScalars::host_mirror_type h_alpha;
    if ( cut_mesh.numCutBlocks() > 0 )
    {
        h_alpha = Kokkos::create_mirror_view_and_copy(
            Kokkos::HostSpace(), cut_mesh.volumeFraction() );
    }

    auto h_u = Kokkos::create_mirror_view( state.view() );
    auto h_w = Kokkos::create_mirror( tentative.view() );
    Kokkos::deep_copy( h_w, Scalar( -123 ) );
    int negative_donors = 0;
    std::array<Scalar, ncons> local_w_sum{};

    for ( int b = 0; b < nlocal; ++b )
    {
        const auto& blk = ggrid.localLeaf( b );
        const auto x0 = ggrid.blockLowCorner( blk );
        Scalar cell_vol = Scalar( 1.0 );
        for ( std::size_t d = 0; d < Dim; ++d )
            cell_vol *= ggrid.cellSize( blk.level, d );

        const int cb = h_to_cut( b );
        const bool pure_solid =
            ( h_blk_cls( b ) ==
              static_cast<int>( heliosk::ibm::BlockClass::PureSolid ) );

        for ( long k = firstK( own ); k < pastLastK( own ); ++k )
            for ( long j = own.min( 2 ); j < own.max( 2 ); ++j )
                for ( long i = own.min( 1 ); i < own.max( 1 ); ++i )
                {
                    const Scalar x = x0[0] + ( static_cast<Scalar>( i - ng ) +
                                               Scalar( 0.5 ) ) *
                                                 ggrid.cellSize( blk.level, 0 );
                    const Scalar y = x0[1] + ( static_cast<Scalar>( j - ng ) +
                                               Scalar( 0.5 ) ) *
                                                 ggrid.cellSize( blk.level, 1 );
                    Scalar alpha = pure_solid ? Scalar( 0.0 ) : Scalar( 1.0 );
                    if ( cb >= 0 )
                        alpha = wall_test::cutAlphaAt( h_alpha, cb, i, j, k );

                    Scalar P[nprim]{};
                    P[ModelType::PrimitiveIndex::rho] =
                        Scalar( 1.2 ) + Scalar( 0.2 ) * std::sin( 3.0 * x );
                    P[ModelType::PrimitiveIndex::u] =
                        Scalar( 0.4 ) * std::cos( 2.0 * y );
                    P[ModelType::PrimitiveIndex::u + 1] = Scalar( -0.3 );
                    P[ModelType::PrimitiveIndex::p] =
                        Scalar( 1.1 ) + Scalar( 0.25 ) * std::cos( 4.0 * x );
                    Scalar C[ncons]{};
                    ModelType::primToCons( P, C, params );

                    // Small tentative perturbation W_hat = alpha * (C + delta)
                    Scalar dC[ncons]{};
                    dC[ModelType::ConservedIndex::rho] =
                        Scalar( 0.01 ) * std::sin( x + y );
                    dC[ModelType::ConservedIndex::E] =
                        Scalar( 0.02 ) * std::cos( x - y );

                    // A tiny donor can have negative tentative energy.
                    // Redistribute its complete extensive deficit.
                    if ( alpha > 0 && alpha < 0.2 )
                    {
                        dC[ModelType::ConservedIndex::E] =
                            -1.01 * C[ModelType::ConservedIndex::E];
                        ++negative_donors;
                    }
                    for ( int c = 0; c < ncons; ++c )
                    {
                        component( h_u, b, i, j, k, c ) = C[c];
                        const Scalar wval = ( alpha > Scalar( 0.0 ) )
                                                ? alpha * ( C[c] + dC[c] )
                                                : Scalar( 0.0 );
                        component( h_w, b, i, j, k, c ) = wval;
                        if ( cb >= 0 && alpha > Scalar( 0.0 ) )
                            local_w_sum[c] += wval * cell_vol;
                    }
                }
    }

    int total_negative = 0;
    MPI_Allreduce( &negative_donors, &total_negative, 1, MPI_INT, MPI_SUM,
                   MPI_COMM_WORLD );
    REQUIRE( total_negative > 0 );
    Kokkos::deep_copy( state.view(), h_u );
    const auto mix = [&]( Scalar threshold, Scalar stage_dt )
    {
        const typename FieldT::ExecutionSpace exec;
        prepareMixingNeighborhoods( rhs, mesh, cut_mesh, threshold, exec );
        // As in the cut-cell divergence, initialize the unmixed rates.
        // Poison every halo so a missing cross-block read is visible.
        auto h_unmixed = Kokkos::create_mirror_view( rhs.view() );
        Kokkos::deep_copy( h_unmixed, Scalar( -123 ) );
        for ( int b = 0; b < nlocal; ++b )
        {
            const int cb = h_to_cut( b );
            if ( cb < 0 )
                continue;
            for ( long k = firstK( own ); k < pastLastK( own ); ++k )
                for ( long j = own.min( 2 ); j < own.max( 2 ); ++j )
                    for ( long i = own.min( 1 ); i < own.max( 1 ); ++i )
                    {
                        const Scalar a =
                            wall_test::cutAlphaAt( h_alpha, cb, i, j, k );
                        if ( a > 0 )
                            for ( int c = 0; c < ncons; ++c )
                                component( h_unmixed, b, i, j, k, c ) =
                                    ( component( h_w, b, i, j, k, c ) / a -
                                      component( h_u, b, i, j, k, c ) ) /
                                    stage_dt;
                    }
        }
        Kokkos::deep_copy( rhs.view(), h_unmixed );
        Kokkos::deep_copy( tentative.view(), h_w );
        applyConservativeMixing( rhs, state, tentative, cut_mesh, stage_dt,
                                 exec );
    };
    REQUIRE( cut_mesh.mixingFractions( 0.5 ) == nullptr );
    mix( 0.5, 2 * dt );
    REQUIRE( cut_mesh.mixingFractions( 0.5 ) != nullptr );
    const auto fractions = *cut_mesh.mixingFractions( 0.5 );
    const auto neighborhoods = cut_mesh.mixingNeighborhoods();
    CHECK( neighborhoods.needs_exchange == ( ggrid.commSize() > 1 ) );
    if ( ggrid.commSize() == 1 )
    {
        CHECK( neighborhoods.num_donors >= total_negative );
        CHECK( neighborhoods.num_donors < neighborhoods.rows.extent_int( 0 ) );
        CHECK( neighborhoods.rows.extent_int( 0 ) <
               cut_mesh.numCutBlocks() * ( own.max( 1 ) - own.min( 1 ) ) *
                   ( own.max( 2 ) - own.min( 2 ) ) *
                   ( pastLastK( own ) - firstK( own ) ) );
    }
    const auto first_rhs = Kokkos::create_mirror( rhs.view() );
    Kokkos::deep_copy( first_rhs, rhs.view() );

    // The geometry remains fixed across stages. Poison the old RHS so
    // returning the original donor weights must use the stored fractions.
    Kokkos::deep_copy( rhs.view(), Scalar( -123 ) );
    mix( 0.5, dt );
    REQUIRE( cut_mesh.mixingFractions( 0.5 ) != nullptr );
    CHECK( cut_mesh.mixingFractions( 0.5 )->data() == fractions.data() );
    CHECK( cut_mesh.mixingNeighborhoods().rows.data() ==
           neighborhoods.rows.data() );
    CHECK( cut_mesh.mixingNeighborhoods().neighbors.data() ==
           neighborhoods.neighbors.data() );

    auto h_r =
        Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(), rhs.view() );
    std::array<Scalar, ncons> local_mixed_sum{};
    for ( int b = 0; b < nlocal; ++b )
    {
        const int cb = h_to_cut( b );
        if ( cb < 0 )
            continue;
        const auto& blk = ggrid.localLeaf( b );
        Scalar cell_vol = Scalar( 1.0 );
        for ( std::size_t d = 0; d < Dim; ++d )
            cell_vol *= ggrid.cellSize( blk.level, d );

        for ( long k = firstK( own ); k < pastLastK( own ); ++k )
            for ( long j = own.min( 2 ); j < own.max( 2 ); ++j )
                for ( long i = own.min( 1 ); i < own.max( 1 ); ++i )
                {
                    Scalar alpha =
                        wall_test::cutAlphaAt( h_alpha, cb, i, j, k );
                    if ( alpha <= Scalar( 0.0 ) )
                        continue;

                    Scalar mixed[ncons];
                    for ( int c = 0; c < ncons; ++c )
                    {
                        const Scalar u_mixed =
                            component( h_u, b, i, j, k, c ) +
                            dt * component( h_r, b, i, j, k, c );
                        CHECK( component( h_r, b, i, j, k, c ) ==
                               2 * component( first_rhs, b, i, j, k, c ) );
                        mixed[c] = u_mixed;
                        local_mixed_sum[c] += alpha * u_mixed * cell_vol;
                    }
                    CHECK( heliosk::hydro::isAdmissibleState<ModelType>(
                        mixed, params ) );
                }
    }

    std::array<Scalar, ncons> global_w{}, global_mixed{};
    MPI_Allreduce( local_w_sum.data(), global_w.data(), ncons, MPI_DOUBLE,
                   MPI_SUM, MPI_COMM_WORLD );
    MPI_Allreduce( local_mixed_sum.data(), global_mixed.data(), ncons,
                   MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD );

    for ( int c = 0; c < ncons; ++c )
    {
        REQUIRE( global_mixed[c] ==
                 Catch::Approx( global_w[c] ).margin( 1.0e-13 ) );
    }

    mix( 0.25, dt );
    CHECK( cut_mesh.mixingFractions( 0.5 ) == nullptr );
    REQUIRE( cut_mesh.mixingFractions( 0.25 ) != nullptr );
    if ( cut_mesh.numCutBlocks() > 0 )
        CHECK( cut_mesh.mixingFractions( 0.25 )->data() != fractions.data() );
    cut_mesh.rebuild( mesh, scene, ng );
    CHECK( cut_mesh.mixingFractions( 0.25 ) == nullptr );
    CHECK( cut_mesh.mixingNeighborhoods().rows.extent( 0 ) == 0 );

    // Force a diagonal fallback from (7,7[,7]) to (8,8[,8]) across
    // the common block corner. A second sliver at (5,5[,5]) is isolated.
    h_alpha = Kokkos::create_mirror_view( cut_mesh.volumeFraction() );
    Kokkos::deep_copy( h_alpha, Scalar( 0 ) );
    Kokkos::deep_copy( h_w, Scalar( -123 ) );
    Kokkos::deep_copy( state.view(), Scalar( 0 ) );
    Kokkos::deep_copy( h_u, Scalar( 0 ) );
    const auto diagonal = [&]( int b, int x )
    {
        std::array<int, 3> cell{};
        for ( std::size_t d = 0; d < Dim; ++d )
            cell[d] = ng + x - ggrid.localLeaf( b ).coord[d] * block_hint[d];
        return cell;
    };
    const auto owns = [&]( const std::array<int, 3>& cell )
    {
        for ( std::size_t d = 0; d < Dim; ++d )
            if ( cell[d] < ng || cell[d] >= ng + block_hint[d] )
                return false;
        return true;
    };
    for ( int b = 0; b < nlocal; ++b )
        for ( int x : { 5, 7, 8 } )
        {
            const auto cell = diagonal( b, x );
            if ( x == 5 && !owns( cell ) )
                continue;
            const auto [i, j, k] = cell;
            const Scalar a = x == 8 ? 1 : 0.25;
            wall_test::cutAlphaAt( h_alpha, h_to_cut( b ), i, j, k ) = a;
            if ( owns( cell ) )
                for ( int c = 0; c < ncons; ++c )
                    component( h_w, b, i, j, k, c ) = a * ( x == 8 ? 4 : 3 );
        }
    Kokkos::deep_copy( cut_mesh.volumeFraction(), h_alpha );
    mix( 0.5, 1 );
    CHECK( cut_mesh.mixingNeighborhoods().needs_exchange ==
           ( ggrid.commSize() > 1 ) );
    h_r =
        Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(), rhs.view() );
    for ( int b = 0; b < nlocal; ++b )
        for ( int x : { 5, 7, 8 } )
        {
            const auto cell = diagonal( b, x );
            if ( !owns( cell ) )
                continue;
            const auto [i, j, k] = cell;
            for ( int c = 0; c < ncons; ++c )
                CHECK( component( h_r, b, i, j, k, c ) ==
                       Catch::Approx( x == 5 ? 3 : ( 4 + 0.25 * 3 ) / 1.25 ) );
        }
}

#if HELIOSK_DIM == 2
TEST_CASE( "An impulsive Mach 5 cylinder expansion stays admissible",
           "[ibm][positivity][mach5]" )
{
    using namespace heliosk;
    const EOSParams params{ 1.4 };
    std::array<int, 2> shape{ 128, 64 }, block{ 16, 16 };
    mesh::Mesh<Scalar, Dim> grid(
        MPI_COMM_WORLD, { -2, -2 }, { 6, 2 }, shape, { false, false },
        ReconstructorType::requiredNumGhost(), 0, block );
    auto scene = std::make_shared<ibm::SolidGeometry<Dim, MemorySpace>>();
    ibm::SphereConfig cylinder;
    cylinder.radius = 0.5;
    scene->addSphere( cylinder );
    scene->build();
    ibm::IbmConfig ibm_cfg;
    ibm_cfg.enable = true;
    ibm_cfg.extrapolation_order = ibm::ExtrapolationOrder::Linear;
    boundary::DomainBoundary<ModelType> boundaries;
    boundaries.types.fill( boundary::Condition::ZeroGradient );
    const Scalar primitive[] = { 1.4, 5.0, 0.0, 1.0 };
    std::array<Scalar, ModelType::ncons()> inflow{};
    ModelType::primToCons( primitive, inflow.data(), params );
    boundaries.setFixedFace( 0, 0, inflow );
    solver::CompressibleFlow solver( grid, params, boundaries, {}, ibm_cfg,
                                     scene );
    initial_conditions::Mach3Flow<ModelType> initial;
    initial.mach_inf = 5;
    initial_conditions::initializeCase( grid, solver.state(), params, initial );
    solver.evolve( 0.2, 0.4, {}, 500 );
    CHECK( solver.time() == Catch::Approx( 0.2 ) );
    CHECK( solver.stepCount() < 500 );
    CHECK( solver.computeDt( 0.4 ) > 0 );
    const auto limits = solver.positivityCounts();
    CHECK( limits.fluxes > 0 );
    CHECK( limits.inconclusive_splits <= limits.fluxes );
}
#endif

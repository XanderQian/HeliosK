#include "case/mach3_flow.hpp"
#include "run/solver.hpp"
#include <array>
#include <cmath>
#include <mpi.h>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "../test_index.hpp"
#include "boundary/boundary_set.hpp"
#include "config.hpp"
#include "equation/face_flux.hpp"
#include "field/field.hpp"
#include "ibm/conservative_mixing.hpp"
#include "ibm/cut_cell_mesh.hpp"
#include "ibm/cut_cell_rhs.hpp"
#include "ibm/geometry_scene.hpp"
#include "ibm/ghost_extrapolation.hpp"
#include "ibm/wall_riemann.hpp"
#include "mesh/mesh.hpp"

using heliosk::Dim;
using heliosk::EOSParams;
using heliosk::LayoutType;
using heliosk::MemorySpace;
using heliosk::ModelType;
using heliosk::ReconstructorType;
using heliosk::RiemannType;
using heliosk::Scalar;
using heliosk::SoundSpeedType;
using heliosk::boundary::BoundarySet;
using heliosk::equation::FaceFlux;
using heliosk::field::Field;
using heliosk::ibm::applyConservativeMixing;
using heliosk::ibm::CutCellMesh;
using heliosk::ibm::ExactWallRiemann;
using heliosk::ibm::extrapolateSolidGhosts;
using heliosk::ibm::ExtrapolationOrder;
using heliosk::ibm::GeometryScene;
using heliosk::ibm::SphereConfig;
using heliosk::mesh::Mesh;
using heliosk::test::blockAt3;
using heliosk::test::kmaxBlock3;
using heliosk::test::kminBlock3;

namespace wall_test
{

inline constexpr auto cutAlphaAt = []( const auto& v, const int cb,
                                       const long i, const long j,
                                       const long k ) -> Scalar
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
    constexpr int nprim = ModelType::PIdx::nprim;
    constexpr int ncons = ModelType::CIdx::ncons;

    Scalar n_wall[Dim]{};
    n_wall[0] = Scalar( 1.0 ); // solid -> fluid along +x

    Scalar P[nprim]{};
    P[ModelType::PIdx::rho] = Scalar( 1.4 );
    P[ModelType::PIdx::p] = Scalar( 1.0 );
    const Scalar c = SoundSpeedType::evaluate( P, params ); // 1.0

    // 1. Zero normal velocity: p* == p, wall flux momentum = p * n_wall.
    P[ModelType::PIdx::u] = Scalar( 0.0 );
    P[ModelType::PIdx::u + 1] = Scalar( 3.5 ); // purely tangential slip
    REQUIRE( WallRiemann::wallPressure<Dim>( P, n_wall, params ) ==
             Catch::Approx( Scalar( 1.0 ) ).margin( 1.0e-14 ) );
    Scalar Fw[ncons]{};
    WallRiemann::wallFlux<Dim>( P, n_wall, params, Fw );
    REQUIRE( Fw[ModelType::CIdx::rho] == Scalar( 0.0 ) );
    REQUIRE( Fw[ModelType::CIdx::rhou] == Catch::Approx( Scalar( 1.0 ) ) );
    REQUIRE( Fw[ModelType::CIdx::rhou + 1] == Scalar( 0.0 ) );
    REQUIRE( Fw[ModelType::CIdx::E] == Scalar( 0.0 ) );

    // 2. Weak acoustic compression and expansion: p* = p - rho * c * u_n.
    const Scalar eps_u = Scalar( 1.0e-4 ) * c;
    P[ModelType::PIdx::u] = -eps_u;
    const Scalar p_ac_comp =
        WallRiemann::wallPressure<Dim>( P, n_wall, params );
    REQUIRE( p_ac_comp == Catch::Approx( Scalar( 1.0 ) +
                                         P[ModelType::PIdx::rho] * c * eps_u )
                              .margin( 1.0e-8 ) );

    P[ModelType::PIdx::u] = eps_u;
    const Scalar p_ac_exp = WallRiemann::wallPressure<Dim>( P, n_wall, params );
    REQUIRE( p_ac_exp == Catch::Approx( Scalar( 1.0 ) -
                                        P[ModelType::PIdx::rho] * c * eps_u )
                             .margin( 1.0e-8 ) );

    // 3. Strong shock limit: p* ~ 0.5 * (gamma + 1) * rho * u_n^2.
    const Scalar u_strong = Scalar( -20.0 ) * c;
    P[ModelType::PIdx::u] = u_strong;
    const Scalar p_shock = WallRiemann::wallPressure<Dim>( P, n_wall, params );
    const Scalar p_asym = Scalar( 0.5 ) * ( params.gamma + Scalar( 1.0 ) ) *
                          P[ModelType::PIdx::rho] * u_strong * u_strong;
    REQUIRE( p_shock == Catch::Approx( p_asym ).epsilon( 1.0e-2 ) );

    // 4. Vacuum floor under extreme rarefaction.
    P[ModelType::PIdx::u] = Scalar( 50.0 ) * c;
    const Scalar p_vac = WallRiemann::wallPressure<Dim>( P, n_wall, params );
    REQUIRE( p_vac >= Scalar( 1.0e-13 ) );
}

TEST_CASE( "ConservativeMixing conserves mass/momentum/energy across small "
           "cut cells and MPI",
           "[ibm][mixing]" )
{
    constexpr EOSParams params{ 1.4 };
    constexpr int ncons = ModelType::CIdx::ncons;
    constexpr int nprim = ModelType::PIdx::nprim;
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

    GeometryScene<Dim> scene;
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
    typename CutCellMesh<
        Scalar, Dim, MemorySpace>::scalar_cell_view::host_mirror_type h_alpha;
    if ( cut_mesh.numCutBlocks() > 0 )
    {
        h_alpha = Kokkos::create_mirror_view_and_copy(
            Kokkos::HostSpace(), cut_mesh.volumeFraction() );
    }

    auto h_u = Kokkos::create_mirror_view( state.view() );
    auto h_w = Kokkos::create_mirror_view( tentative.view() );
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

        for ( long k = kminBlock3( own ); k < kmaxBlock3( own ); ++k )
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
                    P[ModelType::PIdx::rho] =
                        Scalar( 1.2 ) + Scalar( 0.2 ) * std::sin( 3.0 * x );
                    P[ModelType::PIdx::u] = Scalar( 0.4 ) * std::cos( 2.0 * y );
                    P[ModelType::PIdx::u + 1] = Scalar( -0.3 );
                    P[ModelType::PIdx::p] =
                        Scalar( 1.1 ) + Scalar( 0.25 ) * std::cos( 4.0 * x );
                    Scalar C[ncons]{};
                    ModelType::primToCons( P, C, params );

                    // Small tentative perturbation W_hat = alpha * (C + delta)
                    Scalar dC[ncons]{};
                    dC[ModelType::CIdx::rho] =
                        Scalar( 0.01 ) * std::sin( x + y );
                    dC[ModelType::CIdx::E] = Scalar( 0.02 ) * std::cos( x - y );

                    // A tiny donor can have negative tentative energy.
                    // Redistribute its complete extensive deficit.
                    if ( alpha > 0 && alpha < 0.2 )
                    {
                        dC[ModelType::CIdx::E] = -1.01 * C[ModelType::CIdx::E];
                        ++negative_donors;
                    }
                    for ( int c = 0; c < ncons; ++c )
                    {
                        blockAt3( h_u, b, i, j, k, c ) = C[c];
                        const Scalar wval = ( alpha > Scalar( 0.0 ) )
                                                ? alpha * ( C[c] + dC[c] )
                                                : Scalar( 0.0 );
                        blockAt3( h_w, b, i, j, k, c ) = wval;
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
    Kokkos::deep_copy( tentative.view(), h_w );
    tentative.fillGhosts();

    applyConservativeMixing<ModelType>( rhs, state, tentative, mesh, cut_mesh,
                                        params, dt, Scalar( 0.5 ) );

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

        for ( long k = kminBlock3( own ); k < kmaxBlock3( own ); ++k )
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
                            blockAt3( h_u, b, i, j, k, c ) +
                            dt * blockAt3( h_r, b, i, j, k, c );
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
    auto scene = std::make_shared<ibm::GeometryScene<Dim, MemorySpace>>();
    ibm::SphereConfig cylinder;
    cylinder.radius = 0.5;
    scene->addSphere( cylinder );
    scene->build();
    ibm::IbmConfig ibm_cfg;
    ibm_cfg.enable = true;
    ibm_cfg.extrapolation_order = ibm::ExtrapolationOrder::Linear;
    boundary::BoundarySet<ModelType> boundaries;
    boundaries.types.fill( boundary::Type::ZeroGradient );
    const Scalar primitive[] = { 1.4, 5.0, 0.0, 1.0 };
    std::array<Scalar, ModelType::ncons()> inflow{};
    ModelType::primToCons( primitive, inflow.data(), params );
    boundaries.setFixedFace( 0, 0, inflow );
    run::Solver solver( grid, params, boundaries, {}, ibm_cfg, scene );
    cases::Mach3Flow<ModelType> initial;
    initial.mach_inf = 5;
    cases::initializeCase( grid, solver.state(), params, initial );
    solver.evolve( 0.2, 0.4, {}, 500 );
    CHECK( solver.time() == Catch::Approx( 0.2 ) );
    CHECK( solver.stepCount() < 500 );
    CHECK( solver.computeDt( 0.4 ) > 0 );
    const auto limits = solver.positivityCounts();
    CHECK( limits.fluxes > 0 );
    CHECK( limits.inconclusive_splits <= limits.fluxes );
}
#endif

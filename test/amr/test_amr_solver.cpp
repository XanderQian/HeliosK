#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <vector>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <silo.h>

#include "../mesh/conserved_integral.hpp"
#include "initial_conditions/sod_shock_tube.hpp"
#include "io/simulation_input.hpp"
#include "solver/compressible_flow.hpp"

using heliosk::Dim;
using heliosk::ModelType;
using heliosk::Scalar;
using heliosk::boundary::Condition;
using heliosk::io::SimulationInput;
using heliosk::mesh::component;
using heliosk::solver::CompressibleFlow;

TEST_CASE( "Fixed small-block tiling at max_level=0 is block-size invariant to "
           "machine precision",
           "[amr][solver]" )
{
    SimulationInput fine_tile_in;
    fine_tile_in.case_name = "riemann2d";
    fine_tile_in.low_corner.fill( Scalar( 0.0 ) );
    fine_tile_in.high_corner.fill( Scalar( 1.0 ) );
    fine_tile_in.num_cells[0] = 32;
    fine_tile_in.num_cells[1] = 16;
    if constexpr ( Dim == 3 )
        fine_tile_in.num_cells[2] = 1;
    fine_tile_in.periodic[0] = false;
    fine_tile_in.periodic[1] = false;
    if constexpr ( Dim == 3 )
        fine_tile_in.periodic[2] = true;

    fine_tile_in.boundaries.setFace( 0, 0, Condition::ZeroGradient );
    fine_tile_in.boundaries.setFace( 0, 1, Condition::ZeroGradient );
    fine_tile_in.boundaries.setFace( 1, 0, Condition::ZeroGradient );
    fine_tile_in.boundaries.setFace( 1, 1, Condition::ZeroGradient );
    if constexpr ( Dim == 3 )
    {
        fine_tile_in.boundaries.setFace( 2, 0, Condition::Periodic );
        fine_tile_in.boundaries.setFace( 2, 1, Condition::Periodic );
    }
    fine_tile_in.cfl = Scalar( 0.35 );
    fine_tile_in.max_time = Scalar( 0.04 );
    fine_tile_in.max_steps = 8;
    fine_tile_in.amr.enabled = false;
    fine_tile_in.amr.block_cells[0] = 8;
    fine_tile_in.amr.block_cells[1] = 8;
    if constexpr ( Dim == 3 )
        fine_tile_in.amr.block_cells[2] = 1;

    SimulationInput coarse_tile_in = fine_tile_in;
    coarse_tile_in.amr.block_cells[0] = 16;
    coarse_tile_in.amr.block_cells[1] = 16;

    CompressibleFlow fine_tile_solver( MPI_COMM_WORLD, fine_tile_in );
    CompressibleFlow coarse_tile_solver( MPI_COMM_WORLD, coarse_tile_in );

    REQUIRE( fine_tile_solver.mesh().maxLevel() == 0 );
    REQUIRE( fine_tile_solver.mesh().numGlobalBlocks() == 8 );
    REQUIRE( coarse_tile_solver.mesh().numGlobalBlocks() == 2 );

    fine_tile_solver.run();
    coarse_tile_solver.run();

    REQUIRE( fine_tile_solver.stepCount() == coarse_tile_solver.stepCount() );
    REQUIRE( fine_tile_solver.time() ==
             Catch::Approx( coarse_tile_solver.time() ) );

    constexpr int nx = 32;
    constexpr int ny = 16;
    constexpr int ncons = ModelType::ConservedIndex::ncons;
    std::vector<Scalar> loc_a( nx * ny * ncons, Scalar( 0.0 ) );
    std::vector<Scalar> glob_a( nx * ny * ncons, Scalar( 0.0 ) );
    std::vector<Scalar> loc_b( nx * ny * ncons, Scalar( 0.0 ) );
    std::vector<Scalar> glob_b( nx * ny * ncons, Scalar( 0.0 ) );

    auto gatherFullPlane =
        []( const CompressibleFlow& s, std::vector<Scalar>& out )
    {
        const auto& m = s.mesh();
        const auto& ggrid = *m.globalGrid();
        const auto& bc = m.blockCells();
        const int ng = m.haloWidth();
        auto h = Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(),
                                                      s.state().view() );
        for ( int lid = 0; lid < ggrid.numLocalLeaves(); ++lid )
        {
            const auto& blk = ggrid.localLeaf( lid );
            const int bx0 = static_cast<int>( blk.coord[0] ) * bc[0];
            const int by0 = static_cast<int>( blk.coord[1] ) * bc[1];
            for ( int jj = 0; jj < bc[1]; ++jj )
                for ( int ii = 0; ii < bc[0]; ++ii )
                {
                    const int gi = bx0 + ii;
                    const int gj = by0 + jj;
                    for ( int c = 0; c < ncons; ++c )
                    {
                        out[( gj * nx + gi ) * ncons + c] =
                            component( h, lid, ng + ii, ng + jj, ng, c );
                    }
                }
        }
    };

    gatherFullPlane( fine_tile_solver, loc_a );
    gatherFullPlane( coarse_tile_solver, loc_b );

    MPI_Allreduce( loc_a.data(), glob_a.data(),
                   static_cast<int>( loc_a.size() ), MPI_DOUBLE, MPI_SUM,
                   MPI_COMM_WORLD );
    MPI_Allreduce( loc_b.data(), glob_b.data(),
                   static_cast<int>( loc_b.size() ), MPI_DOUBLE, MPI_SUM,
                   MPI_COMM_WORLD );

    Scalar max_diff = Scalar( 0.0 );
    for ( std::size_t idx = 0; idx < glob_a.size(); ++idx )
        max_diff = std::max( max_diff, std::abs( glob_a[idx] - glob_b[idx] ) );

    REQUIRE( max_diff < 1.0e-13 );
}

TEST_CASE( "Dynamic multi-level AMR conserves mass and energy across coarse-"
           "fine interfaces and regrids",
           "[amr][solver][conservation]" )
{
    int rank = 0;
    int size = 1;
    MPI_Comm_rank( MPI_COMM_WORLD, &rank );
    MPI_Comm_size( MPI_COMM_WORLD, &size );

    const std::string out_dir = "/tmp/heliosk_amr_sod_" +
                                std::to_string( Dim ) + "d_" +
                                std::to_string( size ) + "ranks";
    if ( rank == 0 )
        std::filesystem::remove_all( out_dir );
    MPI_Barrier( MPI_COMM_WORLD );

    SimulationInput in;
    in.case_name = "sod";
    in.low_corner.fill( Scalar( 0.0 ) );
    in.high_corner.fill( Scalar( 1.0 ) );
    in.num_cells.fill( 1 );
    in.num_cells[0] = 32;
    in.num_cells[1] = 8;
    in.periodic.fill( true );
    in.periodic[0] = false;

    in.boundaries.setFace( 0, 0, Condition::Symmetry );
    in.boundaries.setFace( 0, 1, Condition::Symmetry );
    in.boundaries.setFace( 1, 0, Condition::Periodic );
    in.boundaries.setFace( 1, 1, Condition::Periodic );
    if constexpr ( Dim == 3 )
    {
        in.boundaries.setFace( 2, 0, Condition::Periodic );
        in.boundaries.setFace( 2, 1, Condition::Periodic );
    }

    in.cfl = Scalar( 0.35 );
    in.max_time = Scalar( 0.12 );
    in.max_steps = 500;
    in.output.output_dir = out_dir;
    in.output.prefix = "amr_sod";
    in.output.plot_interval = 20;

    in.amr.enabled = true;
    in.amr.max_level = 2;
    in.amr.block_cells.fill( 1 );
    in.amr.block_cells[0] = 8;
    in.amr.block_cells[1] = 8;
    in.amr.regrid_interval = 3;
    in.amr.refine_threshold = Scalar( 0.15 );
    in.amr.derefine_threshold = Scalar( 0.03 );
    in.amr.safety_zone = 1;

    CompressibleFlow solver( MPI_COMM_WORLD, in );
    REQUIRE( solver.mesh().maxLevel() == 2 );

    const auto& ggrid = *solver.mesh().globalGrid();
    // Initial t=0 refinement around the x=0.5 Sod diaphragm must
    // create multi-level leaves while leaving far ends coarse.
    int local_max_lvl = 0;
    int local_min_lvl = 99;
    for ( int lid = 0; lid < ggrid.numLocalLeaves(); ++lid )
    {
        const int lvl = ggrid.localLeaf( lid ).level;
        local_max_lvl = std::max( local_max_lvl, lvl );
        local_min_lvl = std::min( local_min_lvl, lvl );
    }
    int global_max_lvl = 0, global_min_lvl = 0;
    MPI_Allreduce( &local_max_lvl, &global_max_lvl, 1, MPI_INT, MPI_MAX,
                   MPI_COMM_WORLD );
    MPI_Allreduce( &local_min_lvl, &global_min_lvl, 1, MPI_INT, MPI_MIN,
                   MPI_COMM_WORLD );
    REQUIRE( global_max_lvl == 2 );
    REQUIRE( global_min_lvl < 2 );

    const auto total0 = heliosk::test::conservedVolumeIntegral<ModelType>(
        solver.mesh(), solver.state() );

    solver.run();

    REQUIRE( solver.time() == Catch::Approx( 0.12 ) );
    REQUIRE( solver.stepCount() > 10 );
    REQUIRE( solver.mesh().globalGrid()->checkBalanceInvariant() );

    const auto total1 = heliosk::test::conservedVolumeIntegral<ModelType>(
        solver.mesh(), solver.state() );
    REQUIRE( total1[ModelType::ConservedIndex::rho] ==
             Catch::Approx( total0[ModelType::ConservedIndex::rho] )
                 .epsilon( 1e-13 ) );
    REQUIRE( total1[ModelType::ConservedIndex::E] ==
             Catch::Approx( total0[ModelType::ConservedIndex::E] )
                 .epsilon( 1e-13 ) );

    if ( rank == 0 )
    {
        const std::string root_silo = out_dir + "/amr_sod00000.silo";
        REQUIRE( std::filesystem::exists( root_silo ) );
        REQUIRE( std::filesystem::exists( out_dir + "/amr_sod.visit" ) );

        DBfile* db = DBOpen( root_silo.c_str(), DB_PDB, DB_READ );
        REQUIRE( db != nullptr );
        DBmultimesh* mm = DBGetMultimesh( db, "mesh" );
        REQUIRE( mm != nullptr );
        REQUIRE( mm->nblocks > 4 );
        DBFreeMultimesh( mm );
        DBmultivar* mv = DBGetMultivar( db, "amr_level" );
        REQUIRE( mv != nullptr );
        DBFreeMultivar( mv );
        DBClose( db );

        std::filesystem::remove_all( out_dir );
    }
    MPI_Barrier( MPI_COMM_WORLD );
}

TEST_CASE( "Full SSPRK3 replay follows the evolving mesh and both RK fields",
           "[amr][solver][cuda_graph]" )
{
    SimulationInput input;
    input.case_name = "mach3_flow";
    input.num_cells.fill( 8 );
    input.num_cells[0] = 64;
    input.amr.enabled = true;
    input.amr.max_level = 2;
    input.amr.block_cells.fill( 8 );
    input.amr.regrid_interval = 4;
    input.amr.safety_zone = 0;
    input.periodic.fill( true );
    input.periodic[0] = false;
    for ( int side = 0; side < 2; ++side )
    {
        input.boundaries.setFace( 0, side, Condition::ZeroGradient );
        for ( std::size_t d = 1; d < Dim; ++d )
            input.boundaries.setFace( d, side, Condition::Periodic );
    }

    SECTION( "shock tube" ) {}
    SECTION( "immersed wall" )
    {
        input.num_cells.fill( 16 );
        input.amr.max_level = 1;
        input.ibm.enable = true;
        input.ibm.extrapolation_order =
            heliosk::ibm::ExtrapolationOrder::Linear;
        auto& sphere = input.ibm.spheres.emplace_back();
        sphere.center.fill( 0.5 );
        sphere.radius = 0.12;
    }

    // Both runs include changing CFL steps and dynamic adaptation. CPU and
    // multi-rank builds exercise the ordinary exchange with the flag set.
    CompressibleFlow reference( MPI_COMM_WORLD, input );
    input.amr.cuda_graph = true;
    CompressibleFlow replay( MPI_COMM_WORLD, input );
    // Introduce the jump after constructing the uniform mesh. The graph
    // must already be in use when the first adaptation replaces the fields.
    const int before = replay.mesh().numGlobalBlocks();
    if ( !input.ibm.enable )
        for ( auto* flow : { &reference, &replay } )
            heliosk::initial_conditions::initializeCase(
                flow->mesh(), flow->state(), flow->params(),
                heliosk::initial_conditions::SodShockTube<ModelType>{} );

    reference.evolve( 1.0, 0.3, {}, 10 );
    replay.evolve( 1.0, 0.3, {}, 10 );
    REQUIRE( replay.stepCount() == 10 );
    if ( !input.ibm.enable )
        REQUIRE( replay.mesh().numGlobalBlocks() > before );
    REQUIRE( replay.time() == reference.time() );
    REQUIRE( replay.mesh().numGlobalBlocks() ==
             reference.mesh().numGlobalBlocks() );
    REQUIRE( replay.mesh().numLocalBlocks() ==
             reference.mesh().numLocalBlocks() );
    const auto a = Kokkos::create_mirror_view_and_copy(
        Kokkos::HostSpace(), reference.state().view() );
    const auto b = Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(),
                                                        replay.state().view() );
    const auto own =
        replay.state().indexSpace( Cabana::Grid::Own(), Cabana::Grid::Local() );
    bool equal = true;
    for ( int block = 0; block < replay.mesh().numLocalBlocks(); ++block )
    {
        REQUIRE( replay.mesh().globalGrid()->localLeaf( block ) ==
                 reference.mesh().globalGrid()->localLeaf( block ) );
        for ( int i = own.min( 1 ); i < own.max( 1 ); ++i )
            for ( int j = own.min( 2 ); j < own.max( 2 ); ++j )
                for ( int k = heliosk::test::firstK( own );
                      k < heliosk::test::pastLastK( own ); ++k )
                    for ( int c = 0; c < ModelType::ncons(); ++c )
                        equal &= component( a, block, i, j, k, c ) ==
                                 component( b, block, i, j, k, c );
    }
    REQUIRE( equal );
}

TEST_CASE( "SSPRK3 clips replayed steps to the next plot and final time",
           "[solver][cuda_graph][io]" )
{
    SimulationInput input;
    input.case_name = "mach3_flow";
    input.num_cells.fill( 16 );
    input.amr.block_cells.fill( 8 );
    input.amr.cuda_graph = true;
    input.periodic.fill( true );
    for ( int d = 0; d < static_cast<int>( Dim ); ++d )
        for ( int side = 0; side < 2; ++side )
            input.boundaries.setFace( d, side, Condition::Periodic );

    CompressibleFlow flow( MPI_COMM_WORLD, input );
    const auto& grid = *flow.mesh().globalGrid();
    const Scalar dt = flow.computeDt( 0.3 );
    const auto dir = std::filesystem::temp_directory_path() /
                     ( "heliosk_rk_plots_" + std::to_string( Dim ) + "d_" +
                       std::to_string( grid.commSize() ) );
    if ( grid.commRank() == 0 )
        std::filesystem::remove_all( dir );
    MPI_Barrier( MPI_COMM_WORLD );

    input.output.output_dir = dir.string();
    input.output.prefix = "rk";
    input.output.plot_time_interval = 1.5 * dt;
    flow.evolve( 3.25 * dt, 0.3, input.output, 10 );
    CHECK( flow.stepCount() == 5 );
    CHECK( flow.time() == 3.25 * dt );
    if ( grid.commRank() == 0 )
    {
        for ( const auto& [name, time] :
              { std::pair{ "rk00002.silo", 1.5 * dt },
                std::pair{ "rk00004.silo", 3.0 * dt },
                std::pair{ "rk00005.silo", 3.25 * dt } } )
        {
            auto* file = DBOpen( ( dir / name ).c_str(), DB_PDB, DB_READ );
            REQUIRE( file != nullptr );
            auto* block = DBGetQuadmesh( file, "/block_0/mesh" );
            REQUIRE( block != nullptr );
            CHECK( block->dtime == Catch::Approx( time ) );
            DBFreeQuadmesh( block );
            DBClose( file );
        }
        std::filesystem::remove_all( dir );
    }
    MPI_Barrier( MPI_COMM_WORLD );
}

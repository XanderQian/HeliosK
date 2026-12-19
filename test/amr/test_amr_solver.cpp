#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <vector>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <silo.h>

#include "../mesh/conserved_integral.hpp"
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

    const std::string out_dir =
        "/tmp/heliosk_amr_sod_" + std::to_string( size ) + "ranks";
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

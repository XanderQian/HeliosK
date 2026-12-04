#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mpi.h>
#include <string>
#include <vector>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <silo.h>

#include "../test_index.hpp"
#include "amr/amr_config.hpp"
#include "boundary/boundary_set.hpp"
#include "config.hpp"
#include "ibm/cut_cell_mesh.hpp"
#include "ibm/geometry_scene.hpp"
#include "ibm/ibm_config.hpp"
#include "io/input.hpp"
#include "mesh/mesh.hpp"
#include "run/solver.hpp"

using heliosk::Dim;
using heliosk::EOSParams;
using heliosk::ModelType;
using heliosk::ReconstructorType;
using heliosk::Scalar;
using heliosk::amr::AmrConfig;
using heliosk::boundary::BoundarySet;
using heliosk::boundary::Type;
using heliosk::ibm::BlockClass;
using heliosk::ibm::CutCellMesh;
using heliosk::ibm::ExtrapolationOrder;
using heliosk::ibm::GeometryScene;
using heliosk::ibm::IbmConfig;
using heliosk::ibm::SphereConfig;
using heliosk::mesh::Mesh;
using heliosk::run::Solver;
using heliosk::test::blockAt3;
using heliosk::test::kmaxBlock3;
using heliosk::test::kminBlock3;

namespace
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

std::vector<Scalar> computeFluidConservedTotals( const Solver& solver )
{
    constexpr int ncons = ModelType::CIdx::ncons;
    const auto& mesh = solver.mesh();
    const auto& ggrid = *mesh.globalGrid();
    const auto* cut = solver.cutCellMesh();
    const int nlocal = ggrid.numLocalLeaves();
    auto own =
        solver.state().indexSpace( Cabana::Grid::Own(), Cabana::Grid::Local() );

    auto h_u = Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(),
                                                    solver.state().view() );
    auto h_blk_cls = Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(),
                                                          cut->blockClasses() );
    auto h_to_cut = Kokkos::create_mirror_view_and_copy(
        Kokkos::HostSpace(), cut->blockToCutIndex() );
    CutCellMesh<Scalar, Dim>::scalar_cell_view::host_mirror_type h_alpha;
    if ( cut->numCutBlocks() > 0 )
    {
        h_alpha = Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(),
                                                       cut->volumeFraction() );
    }

    std::vector<Scalar> local_sum( ncons, Scalar( 0.0 ) );
    for ( int b = 0; b < nlocal; ++b )
    {
        if ( h_blk_cls( b ) == static_cast<int>( BlockClass::PureSolid ) )
            continue;
        const int cb = h_to_cut( b );
        const auto& blk = ggrid.localLeaf( b );
        Scalar cell_vol = Scalar( 1.0 );
        for ( std::size_t d = 0; d < Dim; ++d )
            cell_vol *= ggrid.cellSize( blk.level, d );

        for ( long k = kminBlock3( own ); k < kmaxBlock3( own ); ++k )
            for ( long j = own.min( 2 ); j < own.max( 2 ); ++j )
                for ( long i = own.min( 1 ); i < own.max( 1 ); ++i )
                {
                    Scalar alpha = Scalar( 1.0 );
                    if ( cb >= 0 )
                        alpha = cutAlphaAt( h_alpha, cb, i, j, k );
                    if ( alpha <= Scalar( 0.0 ) )
                        continue;

                    for ( int m = 0; m < ncons; ++m )
                    {
                        local_sum[m] +=
                            alpha * cell_vol * blockAt3( h_u, b, i, j, k, m );
                    }
                }
    }

    std::vector<Scalar> global_sum( ncons, Scalar( 0.0 ) );
    MPI_Allreduce( local_sum.data(), global_sum.data(), ncons, MPI_DOUBLE,
                   MPI_SUM, ggrid.comm() );
    return global_sum;
}

void writeCubeAsciiStl( const std::string& path, const Scalar x0,
                        const Scalar x1, const Scalar y0, const Scalar y1,
                        const Scalar z0, const Scalar z1 )
{
    const std::array<Scalar, 3> p[8] = {
        { x0, y0, z0 }, { x1, y0, z0 }, { x0, y1, z0 }, { x1, y1, z0 },
        { x0, y0, z1 }, { x1, y0, z1 }, { x0, y1, z1 }, { x1, y1, z1 } };
    const int tris[12][3] = {
        { 0, 2, 3 }, { 0, 3, 1 }, // -z
        { 4, 5, 7 }, { 4, 7, 6 }, // +z
        { 0, 1, 5 }, { 0, 5, 4 }, // -y
        { 2, 6, 7 }, { 2, 7, 3 }, // +y
        { 0, 4, 6 }, { 0, 6, 2 }, // -x
        { 1, 3, 7 }, { 1, 7, 5 }  // +x
    };
    std::ofstream out( path );
    out << "solid block\n";
    for ( const auto& t : tris )
    {
        out << "  facet normal 0 0 0\n    outer loop\n";
        for ( int v = 0; v < 3; ++v )
        {
            out << "      vertex " << p[t[v]][0] << " " << p[t[v]][1] << " "
                << p[t[v]][2] << "\n";
        }
        out << "    endloop\n  endfacet\n";
    }
    out << "endsolid block\n";
}

} // namespace

TEST_CASE( "IBM Euler preserves quiescent hydrostatic flow around embedded "
           "sphere",
           "[ibm][solver]" )
{
    constexpr EOSParams params{ 1.4 };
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

    BoundarySet<ModelType> bc;
    for ( std::size_t d = 0; d < Dim; ++d )
    {
        bc.setFace( static_cast<int>( d ), 0, Type::Symmetry );
        bc.setFace( static_cast<int>( d ), 1, Type::Symmetry );
    }

    IbmConfig ibm_cfg;
    ibm_cfg.enable = true;
    ibm_cfg.mix_threshold = Scalar( 0.5 );

    auto scene = std::make_shared<GeometryScene<Dim>>();
    SphereConfig sp;
    sp.center.fill( Scalar( 0.5 ) );
    sp.radius = Scalar( 0.21 );
    scene->addSphere( sp );
    scene->build();

    Solver solver( mesh, params, bc, AmrConfig{}, ibm_cfg, scene );

    constexpr int ncons = ModelType::CIdx::ncons;
    constexpr int nprim = ModelType::PIdx::nprim;
    Scalar P[nprim]{};
    P[ModelType::PIdx::rho] = Scalar( 1.4 );
    P[ModelType::PIdx::p] = Scalar( 1.0 );
    Scalar C[ncons]{};
    ModelType::primToCons( P, C, params );

    auto own =
        solver.state().indexSpace( Cabana::Grid::Own(), Cabana::Grid::Local() );
    {
        auto h = Kokkos::create_mirror_view( solver.state().view() );
        for ( long b = own.min( 0 ); b < own.max( 0 ); ++b )
            for ( long k = kminBlock3( own ); k < kmaxBlock3( own ); ++k )
                for ( long j = own.min( 2 ); j < own.max( 2 ); ++j )
                    for ( long i = own.min( 1 ); i < own.max( 1 ); ++i )
                        for ( int m = 0; m < ncons; ++m )
                            blockAt3( h, b, i, j, k, m ) = C[m];
        Kokkos::deep_copy( solver.state().view(), h );
    }

    solver.evolve( Scalar( 10.0 ), Scalar( 0.4 ), {}, 20 );

    const auto* cut = solver.cutCellMesh();
    auto h_u = Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(),
                                                    solver.state().view() );
    auto h_blk_cls = Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(),
                                                          cut->blockClasses() );
    auto h_to_cut = Kokkos::create_mirror_view_and_copy(
        Kokkos::HostSpace(), cut->blockToCutIndex() );
    CutCellMesh<Scalar, Dim>::scalar_cell_view::host_mirror_type h_alpha;
    if ( cut->numCutBlocks() > 0 )
    {
        h_alpha = Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(),
                                                       cut->volumeFraction() );
    }

    Scalar max_vel = Scalar( 0.0 );
    Scalar max_rho_err = Scalar( 0.0 );
    Scalar max_p_err = Scalar( 0.0 );
    for ( long b = own.min( 0 ); b < own.max( 0 ); ++b )
    {
        if ( h_blk_cls( b ) == static_cast<int>( BlockClass::PureSolid ) )
            continue;
        const int cb = h_to_cut( b );
        for ( long k = kminBlock3( own ); k < kmaxBlock3( own ); ++k )
            for ( long j = own.min( 2 ); j < own.max( 2 ); ++j )
                for ( long i = own.min( 1 ); i < own.max( 1 ); ++i )
                {
                    Scalar alpha = Scalar( 1.0 );
                    if ( cb >= 0 )
                        alpha = cutAlphaAt( h_alpha, cb, i, j, k );
                    if ( alpha <= Scalar( 0.0 ) )
                        continue;

                    Scalar C_cell[ncons], P_cell[nprim];
                    for ( int m = 0; m < ncons; ++m )
                        C_cell[m] = blockAt3( h_u, b, i, j, k, m );
                    ModelType::consToPrim( C_cell, P_cell, params );

                    Scalar v2 = Scalar( 0.0 );
                    for ( std::size_t d = 0; d < Dim; ++d )
                        v2 += P_cell[ModelType::PIdx::u + d] *
                              P_cell[ModelType::PIdx::u + d];
                    max_vel = std::max( max_vel, std::sqrt( v2 ) );
                    max_rho_err = std::max(
                        max_rho_err, std::abs( P_cell[ModelType::PIdx::rho] -
                                               Scalar( 1.4 ) ) );
                    max_p_err = std::max( max_p_err,
                                          std::abs( P_cell[ModelType::PIdx::p] -
                                                    Scalar( 1.0 ) ) );
                }
    }

    Scalar g_vel = 0.0, g_rho = 0.0, g_p = 0.0;
    MPI_Allreduce( &max_vel, &g_vel, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD );
    MPI_Allreduce( &max_rho_err, &g_rho, 1, MPI_DOUBLE, MPI_MAX,
                   MPI_COMM_WORLD );
    MPI_Allreduce( &max_p_err, &g_p, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD );

    REQUIRE( g_vel < Scalar( 1.0e-12 ) );
    REQUIRE( g_rho < Scalar( 1.0e-12 ) );
    REQUIRE( g_p < Scalar( 1.0e-12 ) );
}

TEST_CASE( "IBM Euler conserves fluid mass and total energy in closed "
           "reflective container",
           "[ibm][solver]" )
{
    constexpr EOSParams params{ 1.4 };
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

    BoundarySet<ModelType> bc;
    for ( std::size_t d = 0; d < Dim; ++d )
    {
        bc.setFace( static_cast<int>( d ), 0, Type::Symmetry );
        bc.setFace( static_cast<int>( d ), 1, Type::Symmetry );
    }

    IbmConfig ibm_cfg;
    ibm_cfg.enable = true;
    ibm_cfg.mix_threshold = Scalar( 0.5 );

    auto scene = std::make_shared<GeometryScene<Dim>>();
    SphereConfig sp;
    sp.center.fill( Scalar( 0.5 ) );
    sp.center[0] = Scalar( 0.62 );
    sp.radius = Scalar( 0.17 );
    scene->addSphere( sp );
    scene->build();

    Solver solver( mesh, params, bc, AmrConfig{}, ibm_cfg, scene );

    constexpr int ncons = ModelType::CIdx::ncons;
    constexpr int nprim = ModelType::PIdx::nprim;
    auto own =
        solver.state().indexSpace( Cabana::Grid::Own(), Cabana::Grid::Local() );
    const auto& ggrid = *mesh.globalGrid();
    {
        auto h = Kokkos::create_mirror_view( solver.state().view() );
        for ( long b = own.min( 0 ); b < own.max( 0 ); ++b )
        {
            const auto& blk = ggrid.localLeaf( static_cast<int>( b ) );
            const auto x0 = ggrid.blockLowCorner( blk );
            const Scalar dx = ggrid.cellSize( blk.level, 0 );
            for ( long k = kminBlock3( own ); k < kmaxBlock3( own ); ++k )
                for ( long j = own.min( 2 ); j < own.max( 2 ); ++j )
                    for ( long i = own.min( 1 ); i < own.max( 1 ); ++i )
                    {
                        const Scalar x =
                            x0[0] +
                            ( static_cast<Scalar>( i - ng ) + Scalar( 0.5 ) ) *
                                dx;
                        Scalar P[nprim]{};
                        P[ModelType::PIdx::rho] = ( x < Scalar( 0.35 ) )
                                                      ? Scalar( 1.5 )
                                                      : Scalar( 1.0 );
                        P[ModelType::PIdx::p] = ( x < Scalar( 0.35 ) )
                                                    ? Scalar( 2.2 )
                                                    : Scalar( 1.0 );
                        Scalar C[ncons]{};
                        ModelType::primToCons( P, C, params );
                        for ( int m = 0; m < ncons; ++m )
                            blockAt3( h, b, i, j, k, m ) = C[m];
                    }
        }
        Kokkos::deep_copy( solver.state().view(), h );
    }

    const auto initial_totals = computeFluidConservedTotals( solver );
    solver.evolve( Scalar( 10.0 ), Scalar( 0.35 ), {}, 30 );
    const auto final_totals = computeFluidConservedTotals( solver );

    REQUIRE( final_totals[ModelType::CIdx::rho] ==
             Catch::Approx( initial_totals[ModelType::CIdx::rho] )
                 .epsilon( 1.0e-11 ) );
    REQUIRE( final_totals[ModelType::CIdx::E] ==
             Catch::Approx( initial_totals[ModelType::CIdx::E] )
                 .epsilon( 1.0e-11 ) );
}

TEST_CASE( "YAML IBM with STL, sphere, AMR locking, and Silo output runs "
           "shock interaction cleanly",
           "[ibm][solver][amr][io]" )
{
    int rank = 0;
    MPI_Comm_rank( MPI_COMM_WORLD, &rank );

    const auto tmp_dir =
        std::filesystem::temp_directory_path() / "heliosk_test_ibm_euler_amr";
    const std::string stl_path = ( tmp_dir / "obstacle.stl" ).string();
    const std::string out_dir = ( tmp_dir / "plots" ).string();

    if ( rank == 0 )
    {
        std::filesystem::create_directories( tmp_dir );
        std::filesystem::remove_all( out_dir );
        writeCubeAsciiStl( stl_path, Scalar( 0.62 ), Scalar( 0.78 ),
                           Scalar( 0.38 ), Scalar( 0.62 ), Scalar( 0.35 ),
                           Scalar( 0.65 ) );
    }
    MPI_Barrier( MPI_COMM_WORLD );

    const std::string yaml =
        "case: sod\n"
        "mesh:\n"
        "  low: " +
        std::string( Dim == 3 ? "[0.0, 0.0, 0.0]" : "[0.0, 0.0]" ) +
        "\n"
        "  high: " +
        std::string( Dim == 3 ? "[1.0, 1.0, 1.0]" : "[1.0, 1.0]" ) +
        "\n"
        "  ncells: " +
        std::string( Dim == 3 ? "[24, 24, 24]" : "[24, 24]" ) +
        "\n"
        "  periodic: " +
        std::string( Dim == 3 ? "[false, false, false]" : "[false, false]" ) +
        "\n"
        "boundary:\n"
        "  lo: " +
        std::string( Dim == 3 ? "[zero_gradient, symmetry, symmetry]"
                              : "[zero_gradient, symmetry]" ) +
        "\n"
        "  hi: " +
        std::string( Dim == 3 ? "[zero_gradient, symmetry, symmetry]"
                              : "[zero_gradient, symmetry]" ) +
        "\n"
        "eos:\n"
        "  gamma: 1.4\n"
        "time:\n"
        "  cfl: 0.35\n"
        "  max_time: 0.25\n"
        "  max_steps: 20\n"
        "output:\n"
        "  dir: " +
        out_dir +
        "\n"
        "  prefix: shock_ibm\n"
        "  plot_interval: 10\n"
        "  num_groups: 1\n"
        "amr:\n"
        "  enable: true\n"
        "  max_level: 1\n"
        "  block_cells: " +
        std::string( Dim == 3 ? "[6, 6, 6]" : "[6, 6]" ) +
        "\n"
        "  regrid_interval: 5\n"
        "  refine_threshold: 0.2\n"
        "  derefine_threshold: 0.05\n"
        "ibm:\n"
        "  enable: true\n"
        "  mix_threshold: 0.5\n"
        "  extrapolation_order: constant\n"
        "  stl_surfaces:\n"
        "    - path: " +
        stl_path +
        "\n"
        "      slice_z: 0.5\n"
        "  spheres:\n"
        "    - center: " +
        std::string( Dim == 3 ? "[0.58, 0.25, 0.50]" : "[0.58, 0.25]" ) +
        "\n"
        "      radius: 0.08\n";

    const auto parsed = heliosk::io::parseInputString( yaml );
    REQUIRE( parsed.ibm.hasGeometry() );
    REQUIRE( parsed.ibm.stl_surfaces.size() == 1 );
    REQUIRE( parsed.ibm.spheres.size() == 1 );

    Solver solver( MPI_COMM_WORLD, parsed );
    REQUIRE( solver.hasIbm() );
    REQUIRE( solver.stepCount() == 0 );

    solver.run();
    REQUIRE( solver.stepCount() == 20 );

    // Verify all CutBlocks stayed locked at max_level == 1.
    const auto* cut = solver.cutCellMesh();
    REQUIRE( cut != nullptr );
    auto h_cls = Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(),
                                                      cut->blockClasses() );
    const auto& ggrid = *solver.mesh().globalGrid();
    for ( int b = 0; b < solver.mesh().numLocalBlocks(); ++b )
    {
        if ( h_cls( b ) == static_cast<int>( BlockClass::CutBlock ) )
            REQUIRE( ggrid.localLeaf( b ).level == 1 );
    }

    // Verify Silo root file contains volume_fraction, signed_distance, and
    // ibm_cell_type multivars.
    if ( rank == 0 )
    {
        const std::string root_silo = out_dir + "/shock_ibm00020.silo";
        CHECK( std::filesystem::exists( root_silo ) );
        DBfile* db = DBOpen( root_silo.c_str(), DB_PDB, DB_READ );
        CHECK( db != nullptr );
        if ( db != nullptr )
        {
            const int nglob = solver.mesh().numGlobalBlocks();
            for ( const char* vname :
                  { "volume_fraction", "signed_distance", "ibm_cell_type" } )
            {
                DBmultivar* mv = DBGetMultivar( db, vname );
                CHECK( mv != nullptr );
                if ( mv != nullptr )
                {
                    CHECK( mv->nvars == nglob );
                    DBFreeMultivar( mv );
                }
            }
            DBClose( db );
        }
    }

    MPI_Barrier( MPI_COMM_WORLD );
    if ( rank == 0 )
        std::filesystem::remove_all( tmp_dir );
}

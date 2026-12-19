#include <filesystem>
#include <fstream>
#include <string>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <silo.h>

#include "../mesh/conserved_integral.hpp"
#include "hydro/acoustics/adiabatic.hpp"
#include "io/flow_variables.hpp"
#include "io/silo_writer.hpp"
#include "mesh/field.hpp"
#include "mesh/mesh.hpp"
#include "model/eos/ideal_gas.hpp"
#include "model/euler_model.hpp"

using heliosk::Dim;
using heliosk::Scalar;
using heliosk::hydro::Adiabatic;
using heliosk::io::AcousticDiagnostics;
using heliosk::io::Conservative;
using heliosk::io::Primitive;
using heliosk::io::SelectedVariables;
using heliosk::io::SiloConfig;
using heliosk::io::writeSiloPlotfile;
using heliosk::mesh::component;
using heliosk::mesh::Field;
using heliosk::mesh::Mesh;
using heliosk::model::EulerModel;
using heliosk::model::eos::IdealGas;
using heliosk::test::firstK;
using heliosk::test::pastLastK;

using Euler = EulerModel<IdealGas>;
using Sound = Adiabatic<Euler>;

TEST_CASE( "WritePolicy evaluates conservative, primitive, and Mach bundles",
           "[io]" )
{
    constexpr Euler::Params params{ 1.4 };

    // rho = 1.4, u = (1.5, -2.0, 0.0), p = 1.0 => c = 1.0, |u| = 2.5 => Ma
    // = 2.5
    Scalar P[Euler::PrimitiveIndex::nprim]{};
    P[Euler::PrimitiveIndex::rho] = 1.4;
    P[Euler::PrimitiveIndex::u] = 1.5;
    P[Euler::PrimitiveIndex::u + 1] = -2.0;
    P[Euler::PrimitiveIndex::p] = 1.0;

    Scalar U[Euler::ConservedIndex::ncons]{};
    Euler::primToCons( P, U, params );

    Scalar qc[Conservative<Euler>::ncomp()]{};
    Conservative<Euler>::evaluate( U, qc, params );
    for ( int m = 0; m < Euler::ConservedIndex::ncons; ++m )
        REQUIRE( qc[m] == Catch::Approx( U[m] ) );

    Scalar qp[Primitive<Euler>::ncomp()]{};
    Primitive<Euler>::evaluate( U, qp, params );
    for ( int m = 0; m < Euler::PrimitiveIndex::nprim; ++m )
        REQUIRE( qp[m] == Catch::Approx( P[m] ) );

    using DiagPolicy = AcousticDiagnostics<Euler, Sound>;
    static_assert( DiagPolicy::needs_primitive );
    const auto names = DiagPolicy::names();
    REQUIRE( names.size() == 4 );
    REQUIRE( names[0] == "rho" );
    REQUIRE( names[1] == "p" );
    REQUIRE( names[2] == "sound_speed" );
    REQUIRE( names[3] == "Mach" );

    Scalar qd[DiagPolicy::ncomp()]{};
    DiagPolicy::evaluate( U, qd, params );
    REQUIRE( qd[0] == Catch::Approx( 1.4 ) );
    REQUIRE( qd[1] == Catch::Approx( 1.0 ) );
    REQUIRE( qd[2] == Catch::Approx( 1.0 ) );
    REQUIRE( qd[3] == Catch::Approx( 2.5 ) );
}

TEST_CASE(
    "Silo writer outputs valid multimesh and unghosted Fortran-ordered fields",
    "[io]" )
{
    constexpr Euler::Params params{ 1.4 };
    std::array<Scalar, Dim> low{};
    std::array<Scalar, Dim> high;
    const Scalar hi3[3] = { 1.0, 2.0, 3.0 };
    for ( std::size_t d = 0; d < Dim; ++d )
        high[d] = hi3[d];
    std::array<int, Dim> ncells;
    const int nc3[3] = { 6, 4, 5 };
    for ( std::size_t d = 0; d < Dim; ++d )
        ncells[d] = nc3[d];
    std::array<bool, Dim> periodic{};

    Mesh<Scalar, Dim> mesh( MPI_COMM_WORLD, low, high, ncells, periodic, 2 );
    Field<Scalar, Dim, Euler::ConservedIndex::ncons> state( "U",
                                                            mesh.localGrid() );

    // Poison ghosts first so any ghost leak into Silo output fails immediately.
    auto ghost =
        state.indexSpace( Cabana::Grid::Ghost(), Cabana::Grid::Local() );
    auto uv = state.view();
    {
        auto host = Kokkos::create_mirror_view( uv );
        for ( long b = ghost.min( 0 ); b < ghost.max( 0 ); ++b )
            for ( long i = ghost.min( 1 ); i < ghost.max( 1 ); ++i )
                for ( long j = ghost.min( 2 ); j < ghost.max( 2 ); ++j )
                    for ( long k = firstK( ghost ); k < pastLastK( ghost );
                          ++k )
                        for ( int c = 0; c < Euler::ConservedIndex::ncons; ++c )
                            component( host, b, i, j, k, c ) = -999.0;
        Kokkos::deep_copy( uv, host );
    }

    // Fill owned cells with an anisotropic linear field rho = 1 + 2x + 3y + 5z
    // so transposed i/j/k strides would be caught immediately on readback.
    auto own_local = mesh.localGrid()->indexSpace(
        Cabana::Grid::Own(), Cabana::Grid::Cell(), Cabana::Grid::Local() );
    const auto& ggrid = *mesh.globalGrid();
    const int ng = mesh.haloWidth();

    {
        auto host = Kokkos::create_mirror_view( uv );
        for ( long b = own_local.min( 0 ); b < own_local.max( 0 ); ++b )
        {
            const auto& blk = ggrid.localLeaf( static_cast<int>( b ) );
            const auto x0 = ggrid.blockLowCorner( blk );
            const Scalar dx = ggrid.cellSize( blk.level, 0 );
            const Scalar dy = ggrid.cellSize( blk.level, 1 );
            const Scalar dz =
                ( Dim == 3 ) ? ggrid.cellSize( blk.level, 2 ) : 0.0;
            for ( long i = own_local.min( 1 ); i < own_local.max( 1 ); ++i )
                for ( long j = own_local.min( 2 ); j < own_local.max( 2 ); ++j )
                    for ( long k = firstK( own_local );
                          k < pastLastK( own_local ); ++k )
                    {
                        const Scalar x = x0[0] + ( ( i - ng ) + 0.5 ) * dx;
                        const Scalar y = x0[1] + ( ( j - ng ) + 0.5 ) * dy;
                        const Scalar z =
                            ( Dim == 3 ) ? ( x0[2] + ( ( k - ng ) + 0.5 ) * dz )
                                         : 0.0;
                        Scalar P[Euler::PrimitiveIndex::nprim]{};
                        P[Euler::PrimitiveIndex::rho] =
                            1.0 + 2.0 * x + 3.0 * y + 5.0 * z;
                        P[Euler::PrimitiveIndex::u] = 0.5;
                        P[Euler::PrimitiveIndex::p] = 1.2 + 0.3 * x;
                        Scalar C[Euler::ConservedIndex::ncons];
                        Euler::primToCons( P, C, params );
                        for ( int m = 0; m < Euler::ConservedIndex::ncons; ++m )
                            component( host, b, i, j, k, m ) = C[m];
                    }
        }
        Kokkos::deep_copy( uv, host );
    }
    Kokkos::fence();

    int comm_rank = 0;
    int comm_size = 1;
    MPI_Comm_rank( MPI_COMM_WORLD, &comm_rank );
    MPI_Comm_size( MPI_COMM_WORLD, &comm_size );

    SiloConfig cfg;
    cfg.output_dir =
        "/tmp/heliosk_silo_test_" + std::to_string( comm_size ) + "ranks";
    cfg.prefix = "sod";
    cfg.num_groups = 1;

    if ( comm_rank == 0 )
        std::filesystem::remove_all( cfg.output_dir );
    MPI_Barrier( MPI_COMM_WORLD );

    using Policy = SelectedVariables<Euler, heliosk::io::fields::Density<Euler>,
                                     heliosk::io::fields::Pressure<Euler>,
                                     heliosk::io::fields::Mach<Euler, Sound>>;
    const std::string root_path =
        writeSiloPlotfile<Policy>( mesh, state, params, 7, 0.25, cfg );

    if ( comm_rank == 0 )
    {
        REQUIRE( std::filesystem::exists( root_path ) );
        REQUIRE( std::filesystem::exists( cfg.output_dir + "/sod.visit" ) );

        DBfile* db = DBOpen( root_path.c_str(), DB_PDB, DB_READ );
        REQUIRE( db != nullptr );

        const int nglob = mesh.numGlobalBlocks();
        DBmultimesh* mm = DBGetMultimesh( db, "mesh" );
        REQUIRE( mm != nullptr );
        REQUIRE( mm->nblocks == nglob );
        DBFreeMultimesh( mm );

        DBmultivar* mv = DBGetMultivar( db, "rho" );
        REQUIRE( mv != nullptr );
        REQUIRE( mv->nvars == nglob );
        DBFreeMultivar( mv );

        DBmultivar* ml = DBGetMultivar( db, "amr_level" );
        REQUIRE( ml != nullptr );
        REQUIRE( ml->nvars == nglob );
        DBFreeMultivar( ml );

        long total_zones = 0;
        for ( int g = 0; g < nglob; ++g )
        {
            const std::string bdir = "/block_" + std::to_string( g );
            REQUIRE( DBSetDir( db, bdir.c_str() ) == 0 );

            DBquadmesh* qm = DBGetQuadmesh( db, "mesh" );
            REQUIRE( qm != nullptr );
            REQUIRE( qm->ndims == static_cast<int>( Dim ) );
            REQUIRE( qm->dtime == Catch::Approx( 0.25 ) );

            const auto* xnodes = static_cast<const double*>( qm->coords[0] );
            const auto* ynodes = static_cast<const double*>( qm->coords[1] );
            const double* znodes =
                ( Dim == 3 ) ? static_cast<const double*>( qm->coords[2] )
                             : nullptr;

            DBquadvar* qv = DBGetQuadvar( db, "rho" );
            REQUIRE( qv != nullptr );
            REQUIRE( qv->centering == DB_ZONECENT );
            const int nx = qv->dims[0];
            const int ny = qv->dims[1];
            const int nz = ( Dim == 3 ) ? qv->dims[2] : 1;
            REQUIRE( qm->dims[0] == nx + 1 );
            REQUIRE( qm->dims[1] == ny + 1 );
            if constexpr ( Dim == 3 )
                REQUIRE( qm->dims[2] == nz + 1 );

            const auto* rho_vals = static_cast<const double*>( qv->vals[0] );
            for ( int kk = 0; kk < nz; ++kk )
                for ( int jj = 0; jj < ny; ++jj )
                    for ( int ii = 0; ii < nx; ++ii )
                    {
                        const double xc = 0.5 * ( xnodes[ii] + xnodes[ii + 1] );
                        const double yc = 0.5 * ( ynodes[jj] + ynodes[jj + 1] );
                        const double zc =
                            ( Dim == 3 ) ? 0.5 * ( znodes[kk] + znodes[kk + 1] )
                                         : 0.0;
                        const double expected =
                            1.0 + 2.0 * xc + 3.0 * yc + 5.0 * zc;
                        const int flat = ii + nx * ( jj + ny * kk );
                        REQUIRE( rho_vals[flat] == Catch::Approx( expected ) );
                    }

            total_zones += static_cast<long>( nx ) * ny * nz;
            DBFreeQuadvar( qv );
            DBFreeQuadmesh( qm );
        }
        REQUIRE( total_zones == ( Dim == 3 ? 6L * 4L * 5L : 6L * 4L ) );

        DBClose( db );
        std::filesystem::remove_all( cfg.output_dir );
    }
    MPI_Barrier( MPI_COMM_WORLD );
}

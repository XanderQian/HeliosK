//---------------------------------------------------------------------------//
/*!
  \file silo_writer.hpp
  \brief Parallel multi-block Silo plotfile writer (PMPIO / MIF).

  Writes every local leaf block /block_<gid>/mesh, /block_<gid>/<var>, and
  /block_<gid>/amr_level via PMPIO baton-passing, then registers all global
  leaf blocks in the root multimesh (/mesh) and multivars (/<var>, /amr_level)
  plus <prefix>.visit for VisIt and ParaView playback.
*/
#ifndef HELIOSK_IO_SILO_WRITER_HPP
#define HELIOSK_IO_SILO_WRITER_HPP

#include <algorithm>
#include <array>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <locale>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <Kokkos_Core.hpp>
#include <mpi.h>
#include <pmpio.h>
#include <silo.h>

#include "ibm/cut_cell_mesh.hpp"
#include "io/flow_variables.hpp"
#include "io/plot_schedule.hpp"
#include "laser/diagnostics.hpp"
#include "math/precision.hpp"

namespace heliosk
{
namespace io
{
namespace silo
{

inline std::string formatStepTag( const std::string& prefix, const int step,
                                  const int digits )
{
    std::ostringstream oss;
    oss << prefix << std::setw( digits ) << std::setfill( '0' ) << step;
    return oss.str();
}

inline std::string formatTimeTag( const std::string& prefix, const double time,
                                  const int digits )
{
    std::ostringstream oss;
    oss.imbue( std::locale::classic() );
    oss << prefix << "_t" << std::fixed << std::setprecision( digits ) << time;
    return oss.str();
}

inline std::string groupRelativeFilename( const std::string& base_tag,
                                          const int group_id )
{
    if ( group_id == 0 )
        return base_tag + ".silo";
    return base_tag + "_group_" + std::to_string( group_id ) + ".silo";
}

inline void* createSiloFile( const char* filename, const char* dirname,
                             void* /*user_data*/ )
{
    DBfile* db =
        DBCreate( filename, DB_CLOBBER, DB_LOCAL, "HeliosK plotfile", DB_PDB );
    if ( db != nullptr && dirname != nullptr && dirname[0] != '\0' )
    {
        DBMkDir( db, dirname );
        DBSetDir( db, dirname );
    }
    return static_cast<void*>( db );
}

inline void* openSiloFile( const char* filename, const char* dirname,
                           PMPIO_iomode_t /*io_mode*/, void* /*user_data*/ )
{
    DBfile* db = DBOpen( filename, DB_PDB, DB_APPEND );
    if ( db != nullptr && dirname != nullptr && dirname[0] != '\0' )
    {
        DBMkDir( db, dirname );
        DBSetDir( db, dirname );
    }
    return static_cast<void*>( db );
}

inline void closeSiloFile( void* file, void* /*user_data*/ )
{
    DBfile* db = static_cast<DBfile*>( file );
    if ( db != nullptr )
        DBClose( db );
}

inline void validateVarNames( const std::vector<std::string>& names,
                              const int expected_count,
                              const bool reserve_ibm = false )
{
    if ( static_cast<int>( names.size() ) != expected_count )
    {
        throw std::runtime_error(
            "writeSiloPlotfile: WritePolicy::names() size mismatch" );
    }
    std::set<std::string> unique;
    for ( const auto& name : names )
    {
        if ( name.empty() || !unique.insert( name ).second )
        {
            throw std::runtime_error(
                "writeSiloPlotfile: variable names must be non-empty and "
                "unique" );
        }
        if ( name == "mesh" || name == "amr_level" ||
             ( reserve_ibm &&
               ( name == "volume_fraction" || name == "signed_distance" ||
                 name == "ibm_cell_type" ) ) )
        {
            throw std::runtime_error( "writeSiloPlotfile: variable name '" +
                                      name +
                                      "' collides with reserved object" );
        }
    }
}

} // namespace silo

//---------------------------------------------------------------------------//
/*!
  \brief Write one synchronized multi-block plotfile snapshot using WritePolicy.
  \return Path to the root .silo file written for this step.
*/
template <class WritePolicy, class MeshType, class FieldType>
    requires OutputPolicy<WritePolicy, typename WritePolicy::ModelType> ||
             requires( const FieldType& field,
                       const typename WritePolicy::Params& params ) {
                 WritePolicy::sampleOwned( field, params );
             }
std::string writeSiloPlotfile(
    const MeshType& mesh, const FieldType& state,
    const typename WritePolicy::Params& params, const int step,
    const Scalar time, const SiloConfig& cfg = {},
    const ibm::CutCellMesh<Scalar, MeshType::num_space_dim,
                           typename FieldType::FieldMemory>* cut_mesh = nullptr,
    const laser::DiagnosticView* laser_fields = nullptr )
{
    constexpr std::size_t NSD = MeshType::num_space_dim;
    constexpr int nout = WritePolicy::ncomp();
    using Precision = typename FieldType::ScalarValue;
    static_assert( std::same_as<Precision, float> ||
                   std::same_as<Precision, double> );
    constexpr int silo_dtype =
        std::same_as<Precision, float> ? DB_FLOAT : DB_DOUBLE;
    const bool has_ibm = ( cut_mesh != nullptr && cut_mesh->isActive() );
    const bool has_laser = laser_fields != nullptr;
    laser::DiagnosticView::host_mirror_type h_laser;
    if ( has_laser )
        h_laser = Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(),
                                                       *laser_fields );

    const auto var_names = WritePolicy::names();
    silo::validateVarNames( var_names, nout, has_ibm );
    if ( has_laser )
        for ( const auto& name : var_names )
            if ( std::ranges::find( laser::diagnostic_names, name ) !=
                 laser::diagnostic_names.end() )
                throw std::runtime_error(
                    "Silo variable collides with laser diagnostic: " + name );

    using CutCells =
        ibm::CutCellMesh<Scalar, NSD, typename FieldType::FieldMemory>;
    Kokkos::View<int*, Kokkos::HostSpace> h_blk_cls;
    Kokkos::View<int*, Kokkos::HostSpace> h_to_cut;
    typename CutCells::CellScalars::host_mirror_type h_alpha;
    typename CutCells::CellScalars::host_mirror_type h_phi;
    typename CutCells::CellLabels::host_mirror_type h_ccls;
    if ( has_ibm )
    {
        h_blk_cls = Kokkos::create_mirror_view_and_copy(
            Kokkos::HostSpace(), cut_mesh->blockClasses() );
        h_to_cut = Kokkos::create_mirror_view_and_copy(
            Kokkos::HostSpace(), cut_mesh->blockToCutIndex() );
        if ( cut_mesh->numCutBlocks() > 0 )
        {
            h_alpha = Kokkos::create_mirror_view_and_copy(
                Kokkos::HostSpace(), cut_mesh->volumeFraction() );
            h_phi = Kokkos::create_mirror_view_and_copy(
                Kokkos::HostSpace(), cut_mesh->signedDistance() );
            h_ccls = Kokkos::create_mirror_view_and_copy(
                Kokkos::HostSpace(), cut_mesh->cellClass() );
        }
    }

    const auto& ggrid = *mesh.globalGrid();
    MPI_Comm comm = ggrid.comm();
    const int comm_rank = ggrid.commRank();
    const int comm_size = ggrid.commSize();
    const int num_groups = std::clamp( cfg.num_groups, 1, comm_size );

    if ( comm_rank == 0 && !cfg.output_dir.empty() )
        std::filesystem::create_directories( cfg.output_dir );
    MPI_Barrier( comm );

    // 1. Sample owned diagnostics on device and copy to host.
    // Projection schemes also need face and auxiliary cell fields. They
    // supply their own sampling pass with the same unghosted LayoutLeft.
    auto dev_sampled = [&]()
    {
        if constexpr ( requires { WritePolicy::sampleOwned( state, params ); } )
            return WritePolicy::sampleOwned( state, params );
        else
            return sampleOwnedOutput<WritePolicy>( state, params );
    }();
    auto host_sampled =
        Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(), dev_sampled );

    const std::string base_tag =
        cfg.filename_by_time
            ? silo::formatTimeTag( cfg.prefix, static_cast<double>( time ),
                                   cfg.time_digits )
            : silo::formatStepTag( cfg.prefix, step, cfg.step_digits );
    const std::filesystem::path out_dir( cfg.output_dir );
    const std::string root_filepath =
        ( out_dir / silo::groupRelativeFilename( base_tag, 0 ) ).string();

    // The initial frame starts a new series. Later frames must have distinct
    // time labels, even when the final step is close to a scheduled output.
    int repeated_time_label = 0;
    if ( cfg.filename_by_time && step != 0 && comm_rank == 0 )
    {
        std::ifstream manifest( out_dir / ( cfg.prefix + ".visit" ) );
        const auto filename = silo::groupRelativeFilename( base_tag, 0 );
        for ( std::string entry; std::getline( manifest, entry ); )
            if ( entry == filename )
            {
                repeated_time_label = 1;
                break;
            }
    }
    if ( cfg.filename_by_time )
    {
        MPI_Bcast( &repeated_time_label, 1, MPI_INT, 0, comm );
        if ( repeated_time_label )
            throw std::runtime_error(
                "Silo time filename already occurs in the current .visit "
                "series; increase output.time_digits or change output.prefix" );
    }

    // 2. Baton-passed per-block write via PMPIO.
    PMPIO_baton_t* baton =
        PMPIO_Init( num_groups, PMPIO_WRITE, comm, 17421, silo::createSiloFile,
                    silo::openSiloFile, silo::closeSiloFile, nullptr );

    const int my_group = PMPIO_GroupRank( baton, comm_rank );
    const std::string my_filepath =
        ( out_dir / silo::groupRelativeFilename( base_tag, my_group ) )
            .string();

    DBfile* db = static_cast<DBfile*>(
        PMPIO_WaitForBaton( baton, my_filepath.c_str(), "" ) );
    if ( db == nullptr )
    {
        PMPIO_HandOffBaton( baton, nullptr );
        PMPIO_Finish( baton );
        throw std::runtime_error( "writeSiloPlotfile: failed to open " +
                                  my_filepath );
    }

    double dtime = static_cast<double>( time );
    int cycle = step;
    DBoptlist* block_opts = DBMakeOptlist( 2 );
    DBAddOption( block_opts, DBOPT_DTIME, &dtime );
    DBAddOption( block_opts, DBOPT_CYCLE, &cycle );

    const auto& bc = mesh.blockCells();
    std::size_t cells_per_block = 1;
    int zone_dims[NSD]{};
    int node_dims[NSD]{};
    for ( std::size_t d = 0; d < NSD; ++d )
    {
        zone_dims[d] = bc[d];
        node_dims[d] = bc[d] + 1;
        cells_per_block *= static_cast<std::size_t>( bc[d] );
    }

    std::vector<int> refinement_levels( cells_per_block );
    std::vector<Scalar> fluid_fractions;
    std::vector<Scalar> signed_distances;
    std::vector<int> cell_classes;
    if ( has_ibm )
    {
        fluid_fractions.resize( cells_per_block );
        signed_distances.resize( cells_per_block );
        cell_classes.resize( cells_per_block );
    }
    const int ng = mesh.haloWidth();
    const int nlocal = ggrid.numLocalLeaves();
    const int gid_begin = ggrid.localBeginGid();

    for ( int lid = 0; lid < nlocal; ++lid )
    {
        const int gid = gid_begin + lid;
        const auto& blk = ggrid.localLeaf( lid );
        const std::string bdir = "/block_" + std::to_string( gid );
        DBSetDir( db, "/" );
        DBMkDir( db, bdir.c_str() + 1 );
        DBSetDir( db, bdir.c_str() );

        const auto x0 = ggrid.blockLowCorner( blk );
        std::array<std::vector<Scalar>, NSD> axis_coords;
        const void* coord_ptrs[NSD]{};
        for ( std::size_t d = 0; d < NSD; ++d )
        {
            const Scalar dx = ggrid.cellSize( blk.level, d );
            axis_coords[d].resize( node_dims[d] );
            for ( int n = 0; n < node_dims[d]; ++n )
                axis_coords[d][n] = x0[d] + static_cast<Scalar>( n ) * dx;
            coord_ptrs[d] = axis_coords[d].data();
        }

        DBPutQuadmesh( db, "mesh", nullptr, coord_ptrs, node_dims,
                       static_cast<int>( NSD ), silo_dtype, DB_COLLINEAR,
                       block_opts );

        for ( int c = 0; c < nout; ++c )
        {
            const Scalar* comp_ptr = nullptr;
            if constexpr ( NSD == 3 )
            {
                auto sub =
                    Kokkos::subview( host_sampled, Kokkos::ALL(), Kokkos::ALL(),
                                     Kokkos::ALL(), c, lid );
                comp_ptr = sub.data();
            }
            else
            {
                auto sub = Kokkos::subview( host_sampled, Kokkos::ALL(),
                                            Kokkos::ALL(), c, lid );
                comp_ptr = sub.data();
            }

            DBPutQuadvar1( db, var_names[c].c_str(), "mesh", comp_ptr,
                           zone_dims, static_cast<int>( NSD ), nullptr, 0,
                           silo_dtype, DB_ZONECENT, block_opts );
        }

        std::ranges::fill( refinement_levels, blk.level );
        DBPutQuadvar1( db, "amr_level", "mesh", refinement_levels.data(),
                       zone_dims, static_cast<int>( NSD ), nullptr, 0, DB_INT,
                       DB_ZONECENT, block_opts );
        if ( has_laser )
        {
            std::vector<Scalar> sampled( cells_per_block );
            for ( int f = 0; f < laser::num_diagnostics; ++f )
            {
                for ( std::size_t n = 0; n < cells_per_block; ++n )
                    sampled[n] = h_laser( lid, n, f );
                DBPutQuadvar1( db, laser::diagnostic_names[f].c_str(), "mesh",
                               sampled.data(), zone_dims,
                               static_cast<int>( NSD ), nullptr, 0, silo_dtype,
                               DB_ZONECENT, block_opts );
            }
        }

        if ( has_ibm )
        {
            const int bcls = h_blk_cls( lid );
            if ( bcls == static_cast<int>( ibm::BlockClass::PureFluid ) )
            {
                std::ranges::fill( fluid_fractions, Scalar( 1.0 ) );
                std::ranges::fill( signed_distances, Scalar( 1.0 ) );
                std::ranges::fill( cell_classes,
                                   static_cast<int>( ibm::CellClass::Fluid ) );
            }
            else if ( bcls == static_cast<int>( ibm::BlockClass::PureSolid ) )
            {
                std::ranges::fill( fluid_fractions, Scalar( 0.0 ) );
                std::ranges::fill( signed_distances, Scalar( -1.0 ) );
                std::ranges::fill( cell_classes,
                                   static_cast<int>( ibm::CellClass::Solid ) );
            }
            else
            {
                const int cb = h_to_cut( lid );
                if constexpr ( NSD == 3 )
                {
                    for ( int kk = 0; kk < bc[2]; ++kk )
                        for ( int jj = 0; jj < bc[1]; ++jj )
                            for ( int ii = 0; ii < bc[0]; ++ii )
                            {
                                const std::size_t idx =
                                    static_cast<std::size_t>( ii ) +
                                    static_cast<std::size_t>( bc[0] ) *
                                        ( static_cast<std::size_t>( jj ) +
                                          static_cast<std::size_t>( bc[1] ) *
                                              static_cast<std::size_t>( kk ) );
                                fluid_fractions[idx] =
                                    h_alpha( cb, ng + ii, ng + jj, ng + kk );
                                signed_distances[idx] =
                                    h_phi( cb, ng + ii, ng + jj, ng + kk );
                                cell_classes[idx] =
                                    h_ccls( cb, ng + ii, ng + jj, ng + kk );
                            }
                }
                else
                {
                    for ( int jj = 0; jj < bc[1]; ++jj )
                        for ( int ii = 0; ii < bc[0]; ++ii )
                        {
                            const std::size_t idx =
                                static_cast<std::size_t>( ii ) +
                                static_cast<std::size_t>( bc[0] ) *
                                    static_cast<std::size_t>( jj );
                            fluid_fractions[idx] =
                                h_alpha( cb, ng + ii, ng + jj );
                            signed_distances[idx] =
                                h_phi( cb, ng + ii, ng + jj );
                            cell_classes[idx] = h_ccls( cb, ng + ii, ng + jj );
                        }
                }
            }

            DBPutQuadvar1( db, "volume_fraction", "mesh",
                           fluid_fractions.data(), zone_dims,
                           static_cast<int>( NSD ), nullptr, 0, silo_dtype,
                           DB_ZONECENT, block_opts );
            DBPutQuadvar1( db, "signed_distance", "mesh",
                           signed_distances.data(), zone_dims,
                           static_cast<int>( NSD ), nullptr, 0, silo_dtype,
                           DB_ZONECENT, block_opts );
            DBPutQuadvar1( db, "ibm_cell_type", "mesh", cell_classes.data(),
                           zone_dims, static_cast<int>( NSD ), nullptr, 0,
                           DB_INT, DB_ZONECENT, block_opts );
        }
    }

    DBSetDir( db, "/" );
    DBFreeOptlist( block_opts );
    PMPIO_HandOffBaton( baton, db );

    // 3. Rank 0 writes root multimesh/multivar directory and .visit index.
    MPI_Barrier( comm );
    if ( comm_rank == 0 )
    {
        DBfile* root_db = DBOpen( root_filepath.c_str(), DB_PDB, DB_APPEND );
        if ( root_db == nullptr )
        {
            PMPIO_Finish( baton );
            throw std::runtime_error(
                "writeSiloPlotfile: rank 0 failed to reopen " + root_filepath );
        }
        DBSetDir( root_db, "/" );

        const int nglob = ggrid.numGlobalLeaves();
        std::vector<std::string> mesh_paths( nglob );
        std::vector<const char*> mesh_path_ptrs( nglob );
        std::vector<int> mesh_types( nglob, DB_QUADMESH );

        for ( int g = 0; g < nglob; ++g )
        {
            const int owner = ggrid.ownerRank( g );
            const int grp = PMPIO_GroupRank( baton, owner );
            const std::string prefix =
                ( grp == 0 )
                    ? ""
                    : ( silo::groupRelativeFilename( base_tag, grp ) + ":" );
            mesh_paths[g] = prefix + "/block_" + std::to_string( g ) + "/mesh";
            mesh_path_ptrs[g] = mesh_paths[g].c_str();
        }

        DBoptlist* multi_opts = DBMakeOptlist( 2 );
        DBAddOption( multi_opts, DBOPT_DTIME, &dtime );
        DBAddOption( multi_opts, DBOPT_CYCLE, &cycle );

        DBPutMultimesh( root_db, "mesh", nglob, mesh_path_ptrs.data(),
                        mesh_types.data(), multi_opts );

        std::vector<int> var_types( nglob, DB_QUADVAR );
        auto writeMultivar = [&]( const std::string& vname )
        {
            std::vector<std::string> var_paths( nglob );
            std::vector<const char*> var_path_ptrs( nglob );
            for ( int g = 0; g < nglob; ++g )
            {
                const int owner = ggrid.ownerRank( g );
                const int grp = PMPIO_GroupRank( baton, owner );
                const std::string prefix =
                    ( grp == 0 )
                        ? ""
                        : ( silo::groupRelativeFilename( base_tag, grp ) +
                            ":" );
                var_paths[g] =
                    prefix + "/block_" + std::to_string( g ) + "/" + vname;
                var_path_ptrs[g] = var_paths[g].c_str();
            }
            DBPutMultivar( root_db, vname.c_str(), nglob, var_path_ptrs.data(),
                           var_types.data(), multi_opts );
        };

        for ( int c = 0; c < nout; ++c )
            writeMultivar( var_names[c] );
        writeMultivar( "amr_level" );
        if ( has_laser )
            for ( const auto& name : laser::diagnostic_names )
                writeMultivar( name );
        if ( has_ibm )
        {
            writeMultivar( "volume_fraction" );
            writeMultivar( "signed_distance" );
            writeMultivar( "ibm_cell_type" );
        }

        DBFreeOptlist( multi_opts );
        DBClose( root_db );

        // Update <prefix>.visit manifest for VisIt/ParaView series playback.
        const std::filesystem::path visit_path =
            out_dir / ( cfg.prefix + ".visit" );
        const auto mode =
            ( step == 0 ) ? std::ios::trunc : ( std::ios::out | std::ios::app );
        std::ofstream visit_file( visit_path, mode );
        visit_file << silo::groupRelativeFilename( base_tag, 0 ) << '\n';
    }

    PMPIO_Finish( baton );
    MPI_Barrier( comm );
    return root_filepath;
}

} // namespace io
} // namespace heliosk

#endif // end HELIOSK_IO_SILO_WRITER_HPP

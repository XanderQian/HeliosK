#ifndef HELIOSK_IO_SILO_WRITER_HPP
#define HELIOSK_IO_SILO_WRITER_HPP

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include <mpi.h>
#include <pmpio.h>
#include <silo.h>

#include "types.hpp"
#include "io/io_config.hpp"
#include "io/write_policy.hpp"

namespace heliosk
{
namespace io
{

//---------------------------------------------------------------------------//
/*!
  \file silo_writer.hpp
  \brief Parallel structured-grid Silo plotfile writer (PMPIO / MIF).

  Writes decomposed cell-centered fields produced by an OutputPolicy into Silo
  files using Poor Man's Parallel I/O (PMPIO):

    - Ranks are partitioned into num_groups baton-passed I/O groups. With
      num_groups == 1 (default), all ranks write sequentially into a single
      self-contained <prefix><step>.silo file under /rank_<r>/. With
      num_groups > 1, group 0 writes the root file and group g > 0 writes
      <prefix><step>_group_<g>.silo.
    - Each rank writes its owned collinear quadmesh (/rank_<r>/mesh) and one
      zone-centered quadvar1 (/rank_<r>/<name>) per policy variable.
    - Rank 0 writes root-level multimesh (/mesh) and multivars (/<name>) with
      cycle and physical time metadata, plus an entry in <prefix>.visit so
      VisIt and ParaView open the full time series directly.
*/
namespace impl
{

template <class T>
struct SiloTypeTraits;

template <>
struct SiloTypeTraits<float>
{
    static constexpr int value = DB_FLOAT;
};

template <>
struct SiloTypeTraits<double>
{
    static constexpr int value = DB_DOUBLE;
};

inline std::string formatStepTag( const std::string& prefix, const int step,
                                  const int digits )
{
    std::ostringstream oss;
    oss << prefix << std::setw( digits ) << std::setfill( '0' ) << step;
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
                              const int expected_count )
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
        if ( name == "mesh" )
        {
            throw std::runtime_error(
                "writeSiloPlotfile: variable name 'mesh' collides with root "
                "multimesh object" );
        }
    }
}

} // namespace impl

//---------------------------------------------------------------------------//
/*!
  \brief Write one synchronized plotfile snapshot using WritePolicy.
  \return Path to the root .silo file written for this step.
*/
template <class WritePolicy, class MeshType, class FieldType>
    requires OutputPolicy<WritePolicy, typename WritePolicy::ModelType>
std::string writeSiloPlotfile( const MeshType& mesh, const FieldType& state,
                               const typename WritePolicy::Params& params,
                               const int step, const Scalar time,
                               const SiloConfig& cfg = {} )
{
    constexpr std::size_t NSD = MeshType::num_space_dim;
    constexpr int nout = WritePolicy::ncomp();
    constexpr int silo_dtype =
        impl::SiloTypeTraits<typename FieldType::scalar_type>::value;

    const auto var_names = WritePolicy::names();
    impl::validateVarNames( var_names, nout );

    MPI_Comm comm = mesh.globalGrid()->comm();
    int comm_rank = 0;
    int comm_size = 1;
    MPI_Comm_rank( comm, &comm_rank );
    MPI_Comm_size( comm, &comm_size );

    const int num_groups = std::clamp( cfg.num_groups, 1, comm_size );

    if ( comm_rank == 0 && !cfg.output_dir.empty() )
        std::filesystem::create_directories( cfg.output_dir );
    MPI_Barrier( comm );

    // 1. Sample owned diagnostics on device and copy to host.
    auto dev_sampled = sampleOwnedOutput<WritePolicy>( state, params );
    auto host_sampled =
        Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(), dev_sampled );

    // 2. Build owned collinear node coordinates in global physical space.
    auto global_own = mesh.localGrid()->indexSpace(
        Cabana::Grid::Own(), Cabana::Grid::Cell(), Cabana::Grid::Global() );

    std::array<std::vector<Scalar>, NSD> axis_coords;
    int node_dims[NSD]{};
    int zone_dims[NSD]{};
    const void* coord_ptrs[NSD]{};

    for ( std::size_t d = 0; d < NSD; ++d )
    {
        const int nzones = static_cast<int>( global_own.extent( d ) );
        const int nnodes = nzones + 1;
        zone_dims[d] = nzones;
        node_dims[d] = nnodes;

        const Scalar x0 = mesh.globalMesh()->lowCorner( d );
        const Scalar dx = mesh.cellSize( d );
        const long g0 = global_own.min( d );

        axis_coords[d].resize( nnodes );
        for ( int n = 0; n < nnodes; ++n )
            axis_coords[d][n] = x0 + static_cast<Scalar>( g0 + n ) * dx;
        coord_ptrs[d] = axis_coords[d].data();
    }

    const std::string base_tag =
        impl::formatStepTag( cfg.prefix, step, cfg.step_digits );
    const std::filesystem::path out_dir( cfg.output_dir );
    const std::string root_filepath =
        ( out_dir / impl::groupRelativeFilename( base_tag, 0 ) ).string();

    // 3. Baton-passed per-rank block write via PMPIO.
    PMPIO_baton_t* baton =
        PMPIO_Init( num_groups, PMPIO_WRITE, comm, 17421, impl::createSiloFile,
                    impl::openSiloFile, impl::closeSiloFile, nullptr );

    const int my_group = PMPIO_GroupRank( baton, comm_rank );
    const std::string my_filepath =
        ( out_dir / impl::groupRelativeFilename( base_tag, my_group ) )
            .string();
    const std::string rank_dir = "rank_" + std::to_string( comm_rank );

    DBfile* db = static_cast<DBfile*>(
        PMPIO_WaitForBaton( baton, my_filepath.c_str(), rank_dir.c_str() ) );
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

    DBPutQuadmesh( db, "mesh", nullptr, coord_ptrs, node_dims,
                   static_cast<int>( NSD ), silo_dtype, DB_COLLINEAR,
                   block_opts );

    for ( int c = 0; c < nout; ++c )
    {
        const Scalar* comp_ptr = nullptr;
        if constexpr ( NSD == 3 )
        {
            auto sub = Kokkos::subview( host_sampled, Kokkos::ALL(),
                                        Kokkos::ALL(), Kokkos::ALL(), c );
            comp_ptr = sub.data();
        }
        else
        {
            auto sub = Kokkos::subview( host_sampled, Kokkos::ALL(),
                                        Kokkos::ALL(), c );
            comp_ptr = sub.data();
        }

        DBPutQuadvar1( db, var_names[c].c_str(), "mesh", comp_ptr, zone_dims,
                       static_cast<int>( NSD ), nullptr, 0, silo_dtype,
                       DB_ZONECENT, block_opts );
    }

    DBFreeOptlist( block_opts );
    PMPIO_HandOffBaton( baton, db );

    // 4. Rank 0 writes root multimesh/multivar directory and .visit index.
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

        std::vector<std::string> mesh_paths( comm_size );
        std::vector<const char*> mesh_path_ptrs( comm_size );
        std::vector<int> mesh_types( comm_size, DB_QUADMESH );

        for ( int r = 0; r < comm_size; ++r )
        {
            const int g = PMPIO_GroupRank( baton, r );
            if ( g == 0 )
            {
                mesh_paths[r] = "/rank_" + std::to_string( r ) + "/mesh";
            }
            else
            {
                mesh_paths[r] = impl::groupRelativeFilename( base_tag, g ) +
                                ":/rank_" + std::to_string( r ) + "/mesh";
            }
            mesh_path_ptrs[r] = mesh_paths[r].c_str();
        }

        DBoptlist* multi_opts = DBMakeOptlist( 2 );
        DBAddOption( multi_opts, DBOPT_DTIME, &dtime );
        DBAddOption( multi_opts, DBOPT_CYCLE, &cycle );

        DBPutMultimesh( root_db, "mesh", comm_size, mesh_path_ptrs.data(),
                        mesh_types.data(), multi_opts );

        std::vector<int> var_types( comm_size, DB_QUADVAR );
        for ( int c = 0; c < nout; ++c )
        {
            std::vector<std::string> var_paths( comm_size );
            std::vector<const char*> var_path_ptrs( comm_size );
            for ( int r = 0; r < comm_size; ++r )
            {
                const int g = PMPIO_GroupRank( baton, r );
                if ( g == 0 )
                {
                    var_paths[r] =
                        "/rank_" + std::to_string( r ) + "/" + var_names[c];
                }
                else
                {
                    var_paths[r] = impl::groupRelativeFilename( base_tag, g ) +
                                   ":/rank_" + std::to_string( r ) + "/" +
                                   var_names[c];
                }
                var_path_ptrs[r] = var_paths[r].c_str();
            }
            DBPutMultivar( root_db, var_names[c].c_str(), comm_size,
                           var_path_ptrs.data(), var_types.data(), multi_opts );
        }

        DBFreeOptlist( multi_opts );
        DBClose( root_db );

        // Update <prefix>.visit manifest for VisIt/ParaView series playback.
        const std::filesystem::path visit_path =
            out_dir / ( cfg.prefix + ".visit" );
        const auto mode =
            ( step == 0 ) ? std::ios::trunc : ( std::ios::out | std::ios::app );
        std::ofstream visit_file( visit_path, mode );
        visit_file << impl::groupRelativeFilename( base_tag, 0 ) << '\n';
    }

    PMPIO_Finish( baton );
    MPI_Barrier( comm );
    return root_filepath;
}

} // namespace io
} // namespace heliosk

#endif // end HELIOSK_IO_SILO_WRITER_HPP

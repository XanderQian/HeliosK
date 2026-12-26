//---------------------------------------------------------------------------//
/*!
  \file silo_writer.cpp
  \brief Write Cartesian patches and their global Silo multimesh index.
*/
#include "io/plot_frame.hpp"

#include <algorithm>
#include <array>
#include <exception>
#include <memory>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <type_traits>

#include <pmpio.h>
#include <silo.h>

namespace heliosk
{
namespace io
{
namespace silo
{
//---------------------------------------------------------------------------//
std::string groupRelativeFilename( const std::string& base_tag, int group_id )
{
    if ( group_id == 0 )
        return base_tag + ".silo";
    return base_tag + "_group_" + std::to_string( group_id ) + ".silo";
}

//---------------------------------------------------------------------------//
static void checkWrite( int status, const char* name )
{
    if ( status < 0 )
        throw std::runtime_error( std::string( "Silo failed to write " ) +
                                  name );
}

//---------------------------------------------------------------------------//
static void writePatches( DBfile* db, const PlotFrame& frame, int first,
                          DBoptlist* options )
{
    constexpr int dtype = std::is_same_v<Scalar, float> ? DB_FLOAT : DB_DOUBLE;
    std::array<std::vector<Scalar>, Dim> axes;
    std::vector<int> levels;
    for ( const auto& patch : frame.patches )
    {
        const auto name = "block_" + std::to_string( first++ );
        checkWrite( DBMkDir( db, name.c_str() ), name.c_str() );
        checkWrite( DBSetDir( db, name.c_str() ), name.c_str() );

        std::array<int, Dim> nodes;
        std::array<const void*, Dim> coordinates;
        std::size_t count = 1;
        for ( std::size_t d = 0; d < Dim; ++d )
        {
            count *= patch.cells[d];
            nodes[d] = patch.cells[d] + 1;
            axes[d].resize( nodes[d] );
            for ( int i = 0; i < nodes[d]; ++i )
                axes[d][i] = patch.low[d] + i * patch.spacing[d];
            coordinates[d] = axes[d].data();
        }
        checkWrite( DBPutQuadmesh( db, "mesh", nullptr, coordinates.data(),
                                   nodes.data(), Dim, dtype, DB_COLLINEAR,
                                   options ),
                    "mesh" );
        const auto writeField =
            [&]( const char* field, const void* data, int type )
        {
            checkWrite( DBPutQuadvar1( db, field, "mesh", data,
                                       patch.cells.data(), Dim, nullptr, 0,
                                       type, DB_ZONECENT, options ),
                        field );
        };
        for ( std::size_t c = 0; c < frame.names.size(); ++c )
            writeField( frame.names[c].c_str(),
                        frame.values[c].data() + patch.offset, dtype );
        levels.assign( count, patch.level );
        writeField( "amr_level", levels.data(), DB_INT );
        if ( !frame.cell_types.empty() )
            writeField( "ibm_cell_type", frame.cell_types.data() + patch.offset,
                        DB_INT );
        checkWrite( DBSetDir( db, "/" ), "/" );
    }
}

//---------------------------------------------------------------------------//
//! Build references in global patch order, including other PMPIO groups.
static void writeIndex( DBfile* db, const PlotFrame& frame, DBoptlist* options,
                        const std::string& base_tag,
                        const std::vector<int>& counts,
                        const PMPIO_baton_t* baton, bool has_ibm )
{
    const int total = std::accumulate( counts.begin(), counts.end(), 0 );
    std::vector<std::string> directories;
    directories.reserve( total );
    for ( std::size_t rank = 0; rank < counts.size(); ++rank )
    {
        const int group = baton ? PMPIO_GroupRank( baton, rank ) : 0;
        const auto prefix =
            group == 0 ? "" : groupRelativeFilename( base_tag, group ) + ":";
        for ( int i = 0; i < counts[rank]; ++i )
            directories.push_back( prefix + "/block_" +
                                   std::to_string( directories.size() ) + "/" );
    }

    std::vector<std::string> paths( total );
    std::vector<const char*> names( total );
    std::vector<int> types( total, DB_QUADMESH );
    const auto references = [&]( const std::string& name )
    {
        for ( int i = 0; i < total; ++i )
        {
            paths[i] = directories[i] + name;
            names[i] = paths[i].c_str();
        }
        return names.data();
    };
    checkWrite( DBPutMultimesh( db, "mesh", total, references( "mesh" ),
                                types.data(), options ),
                "mesh" );
    std::ranges::fill( types, DB_QUADVAR );
    const auto writeVariable = [&]( const std::string& name )
    {
        checkWrite( DBPutMultivar( db, name.c_str(), total, references( name ),
                                   types.data(), options ),
                    name.c_str() );
    };
    for ( const auto& name : frame.names )
        writeVariable( name );
    writeVariable( "amr_level" );
    if ( has_ibm )
        writeVariable( "ibm_cell_type" );
}

} // namespace silo

//---------------------------------------------------------------------------//
void writeSiloFrame( const PlotFrame& frame, const std::filesystem::path& path,
                     MPI_Comm comm, int num_groups )
{
    // The PDB driver keeps process-wide state. Serialize concurrent series.
    static std::mutex silo_access;
    const std::scoped_lock lock( silo_access );
    const auto base_tag = path.stem().string();
    std::vector<int> counts{ static_cast<int>( frame.patches.size() ) };
    int first = 0;
    int failed = 0;
    bool has_ibm = !frame.cell_types.empty();
    std::unique_ptr<PMPIO_baton_t, decltype( &PMPIO_Finish )> baton(
        nullptr, PMPIO_Finish );
    DBfile* db = nullptr;
    if ( comm == MPI_COMM_NULL )
        db = DBCreate( path.string().c_str(), DB_CLOBBER, DB_LOCAL,
                       "HeliosK plotfile", DB_PDB );
    else
    {
        int ranks, rank;
        MPI_Comm_size( comm, &ranks );
        MPI_Comm_rank( comm, &rank );
        counts.resize( ranks );
        const int local = static_cast<int>( frame.patches.size() );
        MPI_Allgather( &local, 1, MPI_INT, counts.data(), 1, MPI_INT, comm );
        first = std::accumulate( counts.begin(), counts.begin() + rank, 0 );
        // The rank writing the global index may have no patches of its own.
        MPI_Allreduce( MPI_IN_PLACE, &has_ibm, 1, MPI_C_BOOL, MPI_LOR, comm );
        baton.reset( PMPIO_Init(
            std::clamp( num_groups, 1, ranks ), PMPIO_WRITE, comm, 17421,
            []( const char* file, const char*, void* ) -> void*
            {
                return DBCreate( file, DB_CLOBBER, DB_LOCAL, "HeliosK plotfile",
                                 DB_PDB );
            },
            []( const char* file, const char*, PMPIO_iomode_t, void* ) -> void*
            { return DBOpen( file, DB_PDB, DB_APPEND ); },
            []( void*, void* ) {}, nullptr ) );
        if ( !baton )
            throw std::runtime_error( "PMPIO initialization failed" );
        const auto file = path.parent_path() / silo::groupRelativeFilename(
                                                   base_tag, baton->groupRank );
        db = static_cast<DBfile*>(
            PMPIO_WaitForBaton( baton.get(), file.string().c_str(), "" ) );
    }

    // Always pass the baton on failure. No rank may exit while a peer waits
    // for the file or participates in the collective error check.
    std::exception_ptr error;
    try
    {
        if ( !db )
            throw std::runtime_error( "Cannot open Silo plotfile " +
                                      path.string() );
        int cycle = frame.cycle;
        double time = frame.time;
        std::unique_ptr<DBoptlist, decltype( &DBFreeOptlist )> options(
            DBMakeOptlist( 2 ), DBFreeOptlist );
        if ( !options )
            throw std::runtime_error( "Cannot allocate Silo time metadata" );
        silo::checkWrite( DBAddOption( options.get(), DBOPT_DTIME, &time ),
                          "time" );
        silo::checkWrite( DBAddOption( options.get(), DBOPT_CYCLE, &cycle ),
                          "cycle" );
        silo::writePatches( db, frame, first, options.get() );

        // Only the last writer of group zero emits the index. All paths are
        // known before writing so even the root file needs no second open.
        if ( !baton || ( baton->groupRank == 0 && baton->procAfterMe == -1 ) )
            silo::writeIndex( db, frame, options.get(), base_tag, counts,
                              baton.get(), has_ibm );
    }
    catch ( ... )
    {
        error = std::current_exception();
        failed = 1;
    }

    // Close before handing off so that close errors reach the next writer.
    if ( db && DBClose( db ) < 0 )
        failed = 1;
    if ( baton )
    {
        if ( failed )
            baton->mpiVal = PMPIO_BATON_ERR;
        PMPIO_HandOffBaton( baton.get(), nullptr );
        MPI_Allreduce( MPI_IN_PLACE, &failed, 1, MPI_INT, MPI_MAX, comm );
    }
    if ( error )
        std::rethrow_exception( error );
    if ( failed )
        throw std::runtime_error( "Failed to write Silo plotfile " +
                                  path.string() );
}

} // namespace io
} // namespace heliosk

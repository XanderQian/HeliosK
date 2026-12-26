//---------------------------------------------------------------------------//
/*!
  \file checkpoint.hpp
  \brief Complete-step checkpoint schedules and partition-independent AMR
  records.
*/
#ifndef HELIOSK_IO_CHECKPOINT_HPP
#define HELIOSK_IO_CHECKPOINT_HPP

#include <algorithm>
#include <bit>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <deque>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include <Kokkos_Core.hpp>
#include <mpi.h>
#include <yaml-cpp/yaml.h>

#include "math/precision.hpp"

namespace heliosk
{
namespace io
{
//---------------------------------------------------------------------------//
//! Settings shared by the compressible and projected-flow input files.
struct CheckpointSchedule
{
    std::string restart;
    std::string checkpoint_directory;
    int checkpoint_interval = 0;
    int checkpoint_keep = 2;
    int segment_steps = 0;
    Scalar time_interval = 0;
    Scalar segment_time = 0;
    double wall_time_interval = 0;
    double segment_wall_time = 0;

    bool writesCheckpoints() const
    {
        return checkpoint_interval || time_interval || wall_time_interval;
    }

    void readCheckpoints( const YAML::Node& root )
    {
        const auto output = root["output"];
        const auto time = root["time"] ? root["time"] : root["run"];
        if ( output )
        {
            checkpoint_interval = output["checkpoint_interval"]
                                      ? output["checkpoint_interval"].as<int>()
                                      : 0;
            checkpoint_keep = output["checkpoint_keep"]
                                  ? output["checkpoint_keep"].as<int>()
                                  : 2;
        }
        if ( const auto checkpoint = root["checkpoint"] )
        {
            if ( !checkpoint.IsMap() ||
                 ( output && ( output["checkpoint_interval"] ||
                               output["checkpoint_keep"] ) ) )
                throw std::invalid_argument(
                    "Use one checkpoint mapping or output.checkpoint_*" );
            for ( const auto& item : checkpoint )
            {
                const auto key = item.first.as<std::string>();
                const auto value = item.second;
                if ( key == "interval" )
                    checkpoint_interval = value.as<int>();
                else if ( key == "keep" )
                    checkpoint_keep = value.as<int>();
                else if ( key == "time_interval" )
                    time_interval = value.as<Scalar>();
                else if ( key == "wall_time_interval" )
                    wall_time_interval = value.as<double>();
                else if ( key == "directory" && !value.IsNull() )
                    checkpoint_directory = value.as<std::string>();
                else
                    throw std::invalid_argument( "Invalid checkpoint key " +
                                                 key );
            }
        }
        if ( time )
        {
            segment_steps =
                time["segment_steps"] ? time["segment_steps"].as<int>() : 0;
            segment_time =
                time["segment_time"] ? time["segment_time"].as<Scalar>() : 0;
            segment_wall_time = time["segment_wall_time"]
                                    ? time["segment_wall_time"].as<double>()
                                    : 0;
        }
        if ( checkpoint_interval < 0 || checkpoint_keep < 1 ||
             segment_steps < 0 || !std::isfinite( time_interval ) ||
             time_interval < 0 || !std::isfinite( segment_time ) ||
             segment_time < 0 || !std::isfinite( wall_time_interval ) ||
             wall_time_interval < 0 || !std::isfinite( segment_wall_time ) ||
             segment_wall_time < 0 ||
             ( ( segment_steps || segment_time || segment_wall_time ) &&
               !writesCheckpoints() ) )
            throw std::invalid_argument(
                "Expected nonnegative checkpoint and segment intervals, "
                "positive checkpoint.keep and checkpointing for segments" );
        if ( const auto resume = root["restart"] )
        {
            const auto path = resume.IsMap() ? resume["file"] : resume;
            if ( !path || !path.IsScalar() ||
                 ( resume.IsMap() && resume.size() != 1 ) ||
                 ( restart = path.as<std::string>() ).empty() )
                throw std::invalid_argument( "Expected a restart file path" );
        }
    }
};

namespace checkpoint
{
//---------------------------------------------------------------------------//
//! Make all ranks follow the same failure path before the next collective.
template <class Failure = std::runtime_error>
void requireAll( MPI_Comm comm, int ok, const std::string& message )
{
    MPI_Allreduce( MPI_IN_PLACE, &ok, 1, MPI_INT, MPI_MIN, comm );
    if ( !ok )
        throw Failure( message );
}

inline std::string filename( int step, const std::string& extension )
{
    std::ostringstream name;
    name << "chk" << std::setw( 8 ) << std::setfill( '0' ) << step << extension;
    return name.str();
}

//! The clock on rank zero decides all wall-time requests.
class Series
{
  public:
    Series( MPI_Comm comm, const CheckpointSchedule& schedule, int step,
            Scalar time )
        : _comm( comm )
        , _schedule( schedule )
        , _first( step )
        , _initial_time( time )
        , _saved_time( time )
        , _start( MPI_Wtime() )
    {
        MPI_Comm_rank( _comm, &_rank );
    }

    //! Once per accepted step. Never request an intermediate RK state.
    bool due( int step, Scalar time, bool endpoint )
    {
        if ( step <= _first || !_schedule.writesCheckpoints() )
            return false;
        double elapsed = 0;
        if ( _schedule.wall_time_interval || _schedule.segment_wall_time )
        {
            if ( _rank == 0 )
                elapsed = MPI_Wtime() - _start;
            MPI_Bcast( &elapsed, 1, MPI_DOUBLE, 0, _comm );
        }
        const Scalar interval = _schedule.time_interval;
        _finished = ( _schedule.segment_time &&
                      time - _initial_time >= _schedule.segment_time ) ||
                    ( _schedule.segment_steps &&
                      step - _first >= _schedule.segment_steps ) ||
                    ( _schedule.segment_wall_time &&
                      elapsed >= _schedule.segment_wall_time );
        if ( endpoint || _finished ||
             ( interval && std::floor( time / interval ) >
                               std::floor( _saved_time / interval ) ) ||
             ( _schedule.checkpoint_interval &&
               step % _schedule.checkpoint_interval == 0 ) ||
             ( _schedule.wall_time_interval &&
               elapsed - _last >= _schedule.wall_time_interval ) )
        {
            _last = elapsed;
            _saved_time = time;
            return true;
        }
        return false;
    }

    bool finished() const { return _finished; }

    //! Never infer ownership by globbing a directory. Only a restart from
    //! the recorded head in the same directory inherits its retention list.
    void keep( int step, const std::string& path )
    {
        bool ok = true;
        if ( _rank == 0 )
        {
            try
            {
                retain( step, path );
            }
            catch ( const std::filesystem::filesystem_error& )
            {
                ok = false;
            }
        }
        requireAll( _comm, ok, "Cannot update checkpoint history for " + path );
    }

  private:
    struct Published
    {
        int step;
        std::uintmax_t bytes;
        std::int64_t modified;
        bool operator==( const Published& ) const = default;
    };

    void retain( int step, const std::filesystem::path& path )
    {
        namespace fs = std::filesystem;
        const auto directory = path.parent_path();
        const auto extension = path.extension().string();
        const auto history =
            directory / ( ".heliosk" + extension + ".history" );
        const auto file = [&]( int index )
        { return directory / filename( index, extension ); };
        const auto identify = [&]( int index )
        {
            const auto name = file( index );
            return Published{
                index, fs::file_size( name ),
                static_cast<std::int64_t>(
                    fs::last_write_time( name ).time_since_epoch().count() ) };
        };
        const auto unchanged = [&]( const Published& saved )
        {
            return fs::is_regular_file(
                       fs::symlink_status( file( saved.step ) ) ) &&
                   identify( saved.step ) == saved;
        };
        if ( _files.empty() && !_schedule.restart.empty() &&
             fs::exists( file( _first ) ) &&
             fs::equivalent( _schedule.restart, file( _first ) ) )
        {
            std::ifstream in( history );
            Published entry{};
            int previous = 0;
            while ( in >> entry.step >> entry.bytes >> entry.modified )
            {
                if ( entry.step <= previous || entry.step > _first )
                    break;
                previous = entry.step;
                if ( unchanged( entry ) )
                    _files.push_back( entry );
            }
            if ( !in.eof() || _files.empty() || _files.back().step != _first )
                _files.clear();
        }

        _files.push_back( identify( step ) );
        const auto first =
            _files.end() -
            std::min<std::size_t>( _files.size(), _schedule.checkpoint_keep );
        const auto pending = history.string() + ".part";
        std::ofstream out( pending, std::ios::trunc );
        for ( auto it = first; it != _files.end(); ++it )
            out << it->step << ' ' << it->bytes << ' ' << it->modified << '\n';
        out.close();
        if ( !out.good() )
            throw fs::filesystem_error(
                "Cannot record checkpoint history", pending,
                std::make_error_code( std::errc::io_error ) );
        fs::rename( pending, history );
        for ( auto it = _files.begin(); it != first; ++it )
            if ( unchanged( *it ) )
                fs::remove( file( it->step ) );
        _files.erase( _files.begin(), first );
    }

    MPI_Comm _comm;
    const CheckpointSchedule& _schedule;
    int _first, _rank;
    Scalar _initial_time, _saved_time;
    double _start, _last = 0;
    bool _finished = false;
    std::deque<Published> _files;
};

//! Select only published files. A corrupt newest record must fail loudly.
inline std::string latest( MPI_Comm comm, const std::string& directory,
                           const std::string& extension )
{
    int rank;
    MPI_Comm_rank( comm, &rank );
    std::string file;
    if ( rank == 0 )
    {
        std::error_code ec;
        int latest_step = -1;
        for ( auto it = std::filesystem::directory_iterator( directory, ec );
              !ec && it != std::filesystem::directory_iterator();
              it.increment( ec ) )
        {
            const auto& path = it->path();
            const auto name = path.stem().string();
            if ( path.extension() != extension || !name.starts_with( "chk" ) ||
                 !it->is_regular_file( ec ) )
                continue;
            const char* end = name.data() + name.size();
            int step = 0;
            const auto result = std::from_chars( name.data() + 3, end, step );
            if ( result.ec == std::errc{} && result.ptr == end &&
                 step > latest_step )
            {
                latest_step = step;
                file = path.string();
            }
        }
        if ( ec )
            file.clear();
    }
    int bytes = static_cast<int>( file.size() );
    MPI_Bcast( &bytes, 1, MPI_INT, 0, comm );
    if ( !bytes )
        throw std::runtime_error( "No published checkpoint in " + directory );
    file.resize( bytes );
    MPI_Bcast( file.data(), bytes, MPI_CHAR, 0, comm );
    return file;
}

//! FNV-1a detects partial records and accidental corruption.
inline std::uint64_t checksum( const void* data, std::size_t bytes,
                               std::uint64_t digest = 14695981039346656037ULL )
{
    const auto* p = static_cast<const unsigned char*>( data );
    for ( std::size_t i = 0; i < bytes; ++i )
        digest = ( digest ^ p[i] ) * 1099511628211ULL;
    return digest;
}

//---------------------------------------------------------------------------//
template <class Header, class Mesh>
constexpr std::size_t prefixSize( int count )
{
    static_assert( std::is_trivially_copyable_v<Header> &&
                   std::is_trivially_copyable_v<typename Mesh::BlockId> );
    return sizeof( Header ) + sizeof( typename Mesh::BlockId ) * count +
           sizeof( std::uint64_t );
}

//! Validate the clock, geometry and file length before allocating fields.
template <class Header, class Mesh, class Validate>
Header restoreForest( const std::string& path, Mesh& mesh, std::size_t stride,
                      const Validate& validate )
{
    using Leaf = typename Mesh::BlockId;
    const auto grid = mesh.globalGrid();
    const int rank = grid->commRank();
    const auto comm = grid->comm();
    Header h{};
    std::vector<Leaf> leaves;
    int ok = 1;
    if ( rank == 0 )
    {
        std::ifstream in( path, std::ios::binary | std::ios::ate );
        const auto length = in.tellg();
        in.seekg( 0 );
        in.read( reinterpret_cast<char*>( &h ), sizeof( h ) );
        ok = in.good() && !path.ends_with( ".part" ) &&
             h.signature == Header{}.signature && h.count > 0 &&
             h.count <=
                 std::numeric_limits<int>::max() / int( sizeof( Leaf ) ) &&
             length > 0 &&
             static_cast<std::size_t>( length ) ==
                 prefixSize<Header, Mesh>( h.count ) +
                     h.count * stride * sizeof( Scalar );
        if ( ok )
        {
            leaves.resize( h.count );
            const auto bytes = sizeof( Leaf ) * leaves.size();
            in.read( reinterpret_cast<char*>( leaves.data() ), bytes );
            std::uint64_t digest = 0;
            in.read( reinterpret_cast<char*>( &digest ), sizeof( digest ) );
            ok = in.good() && digest == checksum( leaves.data(), bytes,
                                                  checksum( &h, sizeof( h ) ) );
        }
    }
    requireAll( comm, ok, "Invalid or incomplete checkpoint " + path );
    MPI_Bcast( &h, sizeof( h ), MPI_BYTE, 0, comm );
    requireAll<std::invalid_argument>(
        comm, validate( h ),
        "Incompatible checkpoint physics, mesh, boundaries or clock in " +
            path );
    leaves.resize( h.count );
    MPI_Bcast( leaves.data(), sizeof( Leaf ) * leaves.size(), MPI_BYTE, 0,
               comm );
    mesh.restoreLeaves( std::move( leaves ) );
    return h;
}

//! Write the clock and forest once, then publish only after collective I/O.
template <class Header, class Mesh, class Write>
std::string publish( const Mesh& mesh, const Header& h,
                     const std::string& directory, int step,
                     const std::string& extension, const Write& write )
{
    using Leaf = typename Mesh::BlockId;
    const auto grid = mesh.globalGrid();
    const auto comm = grid->comm();
    const auto path =
        ( std::filesystem::path( directory ) / filename( step, extension ) )
            .string();
    const auto pending = path + ".part";
    const int count = mesh.numGlobalBlocks();
    int ok = 1;
    if ( grid->commRank() == 0 )
    {
        std::error_code ec;
        ok = !std::filesystem::exists( path, ec ) && !ec;
    }
    requireAll( comm, ok,
                "Choose a new checkpoint directory to avoid replacing " +
                    path );
    if ( grid->commRank() == 0 )
    {
        std::error_code ec;
        std::filesystem::create_directories( directory, ec );
        std::vector<Leaf> leaves( count );
        for ( int i = 0; i < count; ++i )
            leaves[i] = grid->globalLeaf( i );
        const auto bytes = sizeof( Leaf ) * leaves.size();
        const auto digest =
            checksum( leaves.data(), bytes, checksum( &h, sizeof( h ) ) );
        std::ofstream out( pending, std::ios::binary | std::ios::trunc );
        out.write( reinterpret_cast<const char*>( &h ), sizeof( h ) );
        out.write( reinterpret_cast<const char*>( leaves.data() ), bytes );
        out.write( reinterpret_cast<const char*>( &digest ), sizeof( digest ) );
        out.close();
        ok = !ec && out.good();
    }
    requireAll( comm, ok, "Cannot write checkpoint " + pending );
    write( pending );
    if ( grid->commRank() == 0 )
    {
        std::error_code ec;
        std::filesystem::rename( pending, path, ec );
        ok = !ec;
    }
    requireAll( comm, ok, "Cannot publish checkpoint " + path );
    return path;
}

//! Stream disjoint leaf ranges. A bounded batch keeps staging memory
//! independent of resolution. The last scalar in each leaf carries a
//! position-bound checksum.
template <bool Reading, class Mesh, class Transfer>
void transferRecords( const std::string& path, const Mesh& mesh,
                      std::size_t offset, std::size_t stride,
                      const Transfer& transfer )
{
    static_assert( sizeof( Scalar ) == sizeof( std::uint64_t ) );
    const auto grid = mesh.globalGrid();
    const auto comm = grid->comm();
    const auto bytes = stride * sizeof( Scalar );
    if ( bytes > std::numeric_limits<int>::max() )
        throw std::overflow_error( "Checkpoint block exceeds MPI count range" );
    const int batch = std::max<std::size_t>( 1, ( 4u << 20 ) / bytes );
    Kokkos::View<Scalar*, typename Mesh::DefaultMemory> leaves(
        Kokkos::ViewAllocateWithoutInitializing( "checkpoint_leaves" ),
        stride * std::min( mesh.numLocalBlocks(), batch ) );
    const auto records = Kokkos::create_mirror_view( leaves );
    MPI_File file;
    const int mode = Reading ? MPI_MODE_RDONLY : MPI_MODE_WRONLY;
    int ok = MPI_File_open( comm, path.c_str(), mode, MPI_INFO_NULL, &file ) ==
             MPI_SUCCESS;
    requireAll( comm, ok, "Cannot open checkpoint fields " + path );
    Kokkos::fence();
    for ( int first = 0; first < mesh.numLocalBlocks() && ok; first += batch )
    {
        const int count = std::min( batch, mesh.numLocalBlocks() - first );
        const int gid = grid->localBeginGid() + first;
        const MPI_Offset position = offset + gid * bytes;
        const int size = count * bytes;
        const auto span = std::make_pair( std::size_t( 0 ), count * stride );
        const auto host = Kokkos::subview( records, span );
        const auto values = Kokkos::subview( leaves, span );
        MPI_Status status;
        if constexpr ( Reading )
            ok = MPI_File_read_at( file, position, records.data(), size,
                                   MPI_BYTE, &status ) == MPI_SUCCESS;
        else
        {
            transfer( first, count, leaves );
            Kokkos::deep_copy( host, values );
        }
        for ( int l = 0; l < count && ok; ++l )
        {
            Scalar* row = records.data() + l * stride;
            auto digest = [&]()
            {
                return checksum( row, bytes - sizeof( Scalar ),
                                 14695981039346656037ULL ^ ( gid + l ) );
            };
            if constexpr ( Reading )
                if ( std::bit_cast<std::uint64_t>( row[stride - 1] ) !=
                     digest() )
                {
                    ok = 0;
                    break;
                }
            if constexpr ( !Reading )
                row[stride - 1] = std::bit_cast<Scalar>( digest() );
        }
        if constexpr ( !Reading )
            ok = MPI_File_write_at( file, position, records.data(), size,
                                    MPI_BYTE, &status ) == MPI_SUCCESS;
        int transferred = 0;
        ok = ok &&
             MPI_Get_count( &status, MPI_BYTE, &transferred ) == MPI_SUCCESS &&
             transferred == size;
        if constexpr ( Reading )
            if ( ok )
            {
                Kokkos::deep_copy( values, host );
                transfer( first, count, leaves );
            }
    }
    if constexpr ( Reading )
        Kokkos::fence();
    else
        ok = MPI_File_sync( file ) == MPI_SUCCESS && ok;
    ok = MPI_File_close( &file ) == MPI_SUCCESS && ok;
    requireAll( comm, ok,
                "Checkpoint field transfer or checksum failed in " + path );
}

//---------------------------------------------------------------------------//
} // namespace checkpoint
} // namespace io
} // namespace heliosk

#endif // end HELIOSK_IO_CHECKPOINT_HPP

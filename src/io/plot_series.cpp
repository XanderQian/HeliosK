//---------------------------------------------------------------------------//
/*!
  \file plot_series.cpp
  \brief Publish completed Silo or XDMF snapshots in simulation order.
*/
#include "io/plot_series.hpp"

#include <algorithm>
#include <exception>
#include <fstream>
#include <iomanip>
#include <limits>
#include <locale>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace heliosk
{
namespace io
{
//---------------------------------------------------------------------------//
static void checkPlotFormat( PlotFormat format, int ranks )
{
    if ( format != PlotFormat::Hdf5 )
        return;
    if ( ranks > 1 )
        throw std::invalid_argument(
            "HDF5 plot output requires a single rank" );
#ifndef HELIOSK_ENABLE_HDF5
    throw std::invalid_argument(
        "Rebuild with -DHELIOSK_ENABLE_HDF5=ON for output.format=hdf5" );
#endif
}

//---------------------------------------------------------------------------//
PlotSeries::PlotSeries( const SiloConfig& cfg, MPI_Comm comm )
    : _cfg( cfg )
    , _comm( comm )
{
    int ranks = 1;
    if ( comm != MPI_COMM_NULL )
        MPI_Comm_size( comm, &ranks );
    checkPlotFormat( cfg.format, ranks );
    if ( ranks == 1 )
        _comm = MPI_COMM_NULL;
    if ( cfg.asynchronous && comm != MPI_COMM_NULL )
    {
        int provided = MPI_THREAD_SINGLE;
        MPI_Query_thread( &provided );
        if ( provided < MPI_THREAD_FUNNELED )
            throw std::invalid_argument(
                "output.asynchronous requires MPI_THREAD_FUNNELED" );
    }
    if ( _comm != MPI_COMM_NULL && cfg.asynchronous )
        throw std::invalid_argument(
            "output.asynchronous requires a single rank" );
}

//---------------------------------------------------------------------------//
void PlotSeries::publish()
{
    if ( !_cfg.asynchronous )
    {
        writePlotFrame( _next, _cfg, _comm );
        return;
    }

    // Wait only when handing off a complete second frame. The worker never
    // touches MPI, the device, or mesh storage that may change on a regrid.
    PlotFrame previous;
    if ( _pending.valid() )
        previous = _pending.get();
    _pending = std::async( std::launch::async,
                           [frame = std::move( _next ), cfg = _cfg]() mutable
                           {
                               writePlotFrame( frame, cfg, MPI_COMM_NULL );
                               return std::move( frame );
                           } );
    _next = std::move( previous );
}

void PlotSeries::finish()
{
    if ( _pending.valid() )
        _next = _pending.get();
}

//---------------------------------------------------------------------------//
std::string writePlotFrame( PlotFrame& frame, const SiloConfig& cfg,
                            MPI_Comm comm )
{
    const bool hdf5 = cfg.format == PlotFormat::Hdf5;
    int ranks = 1;
    int rank = 0;
    if ( comm != MPI_COMM_NULL )
    {
        MPI_Comm_size( comm, &ranks );
        MPI_Comm_rank( comm, &rank );
    }
    if ( ranks == 1 )
        comm = MPI_COMM_NULL;
    checkPlotFormat( cfg.format, ranks );
    int valid = frame.validShape();
    if ( ranks > 1 )
        MPI_Allreduce( MPI_IN_PLACE, &valid, 1, MPI_INT, MPI_MIN, comm );
    if ( !valid )
        throw std::invalid_argument( "Inconsistent plot field dimensions" );
    if ( cfg.merge_blocks )
        frame.mergeBlocks();

    std::ostringstream tag;
    tag.imbue( std::locale::classic() );
    tag << cfg.prefix;
    if ( cfg.filename_by_time )
        tag << "_t" << std::fixed << std::setprecision( cfg.time_digits )
            << frame.time;
    else
        tag << std::setw( cfg.step_digits ) << std::setfill( '0' )
            << frame.cycle;
    const auto directory = std::filesystem::path( cfg.output_dir );
    const auto path = directory / ( tag.str() + ( hdf5 ? ".h5" : ".silo" ) );
    const auto name = tag.str() + ( hdf5 ? ".xdmf" : ".silo" );
    const auto manifest =
        directory / ( cfg.prefix + ( hdf5 ? ".xdmf.series" : ".visit" ) );

    // Silo and serial HDF5 can have process-global state. Serialize calls from
    // independent single-rank series, without holding a lock across MPI.
    static std::mutex serial_io;
    std::unique_lock lock( serial_io, std::defer_lock );
    if ( ranks == 1 )
        lock.lock();

    const auto on_root = [&]( auto action )
    {
        std::exception_ptr error;
        if ( rank == 0 )
        {
            try
            {
                action();
            }
            catch ( ... )
            {
                error = std::current_exception();
            }
        }
        int failed = error ? 1 : 0;
        if ( ranks > 1 )
            MPI_Bcast( &failed, 1, MPI_INT, 0, comm );
        if ( error )
            std::rethrow_exception( error );
        if ( failed )
            throw std::runtime_error(
                "Failed to update plot series on rank zero" );
    };

    std::ostringstream entry;
    if ( hdf5 )
    {
        if ( std::ranges::any_of( name,
                                  []( unsigned char c ) { return c < 32; } ) )
            throw std::invalid_argument(
                "Invalid control character in XDMF filename" );
        entry << "  { \"name\": " << std::quoted( name );
    }
    std::string entries;
    on_root(
        [&]
        {
            if ( !directory.empty() )
                std::filesystem::create_directories( directory );
            if ( frame.cycle == 0 || !std::filesystem::exists( manifest ) )
                return;
            std::ifstream in( manifest );
            if ( !in )
                throw std::runtime_error( "Cannot read " + manifest.string() );
            for ( std::string line; std::getline( in, line ); )
            {
                if ( hdf5 )
                {
                    if ( !line.starts_with( "  { \"name\": " ) )
                        continue;
                    if ( !line.empty() && line.back() == ',' )
                        line.pop_back();
                    if ( line.starts_with( entry.str() ) )
                        throw std::runtime_error(
                            "Repeated XDMF plot filename: " + name );
                    entries += line + ",\n";
                }
                else
                {
                    if ( cfg.filename_by_time && line == name )
                        throw std::runtime_error(
                            "Repeated Silo plot filename: " + name );
                    entries += line + "\n";
                }
            }
            if ( in.bad() )
                throw std::runtime_error( "Cannot read " + manifest.string() );
        } );

#ifdef HELIOSK_ENABLE_HDF5
    if ( hdf5 )
        writeHdf5Frame( frame, path );
    else
#endif
        writeSiloFrame( frame, path, comm, cfg.num_groups );

    // Readers always see an index of fully closed plotfiles.
    on_root(
        [&]
        {
            const auto temporary = manifest.string() + ".tmp";
            std::ofstream index;
            index.exceptions( std::ios::failbit | std::ios::badbit );
            index.open( temporary );
            index.imbue( std::locale::classic() );
            if ( hdf5 )
                index << "{ \"file-series-version\": \"1.0\", \"files\": [\n"
                      << entries << entry.str() << ", \"time\": "
                      << std::setprecision(
                             std::numeric_limits<Scalar>::max_digits10 )
                      << frame.time << " }\n]}\n";
            else
                index << entries << name << '\n';
            index.close();
            std::filesystem::rename( temporary, manifest );
        } );
    return path.string();
}
} // namespace io
} // namespace heliosk

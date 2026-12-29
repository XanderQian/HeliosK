//---------------------------------------------------------------------------//
/*!
  \file feos.cpp
  \brief Validate and copy a tabulated Sn EOS to the active Kokkos device.
*/
#include "model/eos/feos.hpp"

#include <algorithm>
#include <bit>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <stdexcept>

namespace heliosk
{
namespace model
{
namespace eos
{

//---------------------------------------------------------------------------//
Feos::Params Feos::load( const std::string& path )
{
    static_assert( std::endian::native == std::endian::little &&
                   sizeof( Scalar ) == 8 );
    if ( !Kokkos::is_initialized() || Kokkos::is_finalized() )
        throw std::logic_error(
            "FEOS requires an active Kokkos execution space" );

    std::ifstream in( path, std::ios::binary | std::ios::ate );
    if ( !in )
        throw std::runtime_error( "Cannot open FEOS table " + path );
    const auto size = in.tellg();
    in.seekg( 0 );
    char magic[8];
    std::uint32_t nr, nt;
    if ( !in.read( magic, sizeof( magic ) ) ||
         std::memcmp( magic, "SnPTE01", sizeof( magic ) ) ||
         !in.read( reinterpret_cast<char*>( &nr ), sizeof( nr ) ) ||
         !in.read( reinterpret_cast<char*>( &nt ), sizeof( nt ) ) || nr < 2 ||
         nt < 2 || ( std::uint64_t( nr ) + 1 ) * nt > INT_MAX / Count )
        throw std::runtime_error( "Invalid FEOS table header in " + path );
    // Bound the product *before* multiplying by Count. Both dimensions are
    // untrusted 32-bit values, while the kernel offset must fit in an int.
    const std::uint64_t entries =
        3 + std::uint64_t( nr ) + 3ULL * nt + std::uint64_t( nr ) * nt * Count;
    if ( size != std::streamoff( 16 + entries * sizeof( Scalar ) ) )
        throw std::runtime_error( "Invalid FEOS table size in " + path );

    Kokkos::View<Scalar*> device(
        Kokkos::view_alloc( Kokkos::WithoutInitializing, "tin_feos" ),
        entries + nt * Count + 4 );
    auto host = Kokkos::create_mirror_view( device );
    if ( !in.read( reinterpret_cast<char*>( host.data() ),
                   entries * sizeof( Scalar ) ) )
        throw std::runtime_error( "Incomplete FEOS table in " + path );
    const Params p{ host.data(), device.data(), int( nr ), int( nt ) };
    for ( std::size_t i = 0; i < entries; ++i )
        if ( !std::isfinite( host( i ) ) || host( i ) < 0 )
            throw std::runtime_error( "Nonphysical FEOS data in " + path );

    if ( !( p.density()[0] > 0 && minimumTemperature( p ) > 0 &&
            minimumTemperature( p ) < criticalTemperature( p ) &&
            criticalTemperature( p ) < maximumTemperature( p ) &&
            p.density()[0] < criticalDensity( p ) &&
            criticalDensity( p ) < p.density()[nr - 1] &&
            criticalPressure( p ) > 0 ) )
        throw std::runtime_error( "Invalid FEOS axis limits in " + path );

    for ( unsigned j = 0; j < nt; ++j )
        if ( ( j && p.temperature()[j] <= p.temperature()[j - 1] ) ||
             p.liquid()[j] < p.vapor()[j] || p.vapor()[j] <= 0 )
            throw std::runtime_error( "Invalid FEOS isotherm in " + path );

    for ( unsigned i = 0; i < nr; ++i )
    {
        if ( i && p.density()[i] <= p.density()[i - 1] )
            throw std::runtime_error( "Invalid FEOS density axis in " + path );
        for ( unsigned j = 0; j < nt; ++j )
        {
            const auto* row = p.states() + Count * ( i * nt + j );
            if ( row[Pressure] <= 0 || row[Energy] <= 0 || row[Charge] > 50 ||
                 row[HeatCapacity] <= 0 || row[SoundSpeed] <= 0 ||
                 ( i && row[Pressure] < ( row - Count * nt )[Pressure] ) ||
                 ( j && ( row[Pressure] <= ( row - Count )[Pressure] ||
                          row[Energy] <= ( row - Count )[Energy] ) ) )
                throw std::runtime_error(
                    "Invalid or nonmonotone FEOS isochore in " + path );
        }
    }
    // Cache the common pressure and coefficients of e=A+B/rho and
    // Z=C+D/rho along each Maxwell isotherm. The binary remains SnPTE01.
    Scalar* tie = host.data() + entries;
    std::fill_n( tie, nt * Count, Scalar( 0 ) );
    for ( unsigned j = 0; j < nt; ++j )
    {
        Scalar* line = tie + j * Count;
        if ( p.temperature()[j] >= criticalTemperature( p ) )
        {
            // Close the last subcritical tie line at (rho_c,T_c,P_c).
            const Isochore critical( criticalDensity( p ), p );
            line[0] = criticalPressure( p );
            const Scalar f =
                weight( criticalTemperature( p ), p.temperature()[j - 1],
                        p.temperature()[j] );
            auto* edges = tie + nt * Count;
            const auto* rho = p.density();
            const auto first =
                std::lower_bound( rho, rho + nr, p.vapor()[j - 1] );
            const auto last =
                std::upper_bound( rho, rho + nr, p.liquid()[j - 1] );
            if ( first == rho || last == rho + nr )
                throw std::runtime_error(
                    "Missing single-phase critical brackets in " + path );
            edges[0] = first[-1];
            edges[1] = *last;
            for ( int k = 0; k < 2; ++k )
            {
                const Isochore bracket( edges[k], p );
                const Scalar pressure =
                    mix( bracket.sample( j - 1, Pressure ).value,
                         bracket.sample( j, Pressure ).value, f );
                edges[k + 2] = ( pressure - criticalPressure( p ) ) /
                               ( edges[k] - criticalDensity( p ) );
            }
            for ( Quantity q : { Energy, Charge } )
            {
                const Scalar at_critical =
                    mix( critical.sample( j - 1, q ).value,
                         critical.sample( j, q ).value, f );
                line[q + 1] = line[q + 1 - Count];
                line[q] = at_critical - line[q + 1] / criticalDensity( p );
            }
            break;
        }
        const int first =
            std::lower_bound( p.density(), p.density() + nr, p.vapor()[j] ) -
            p.density();
        const int last =
            std::upper_bound( p.density(), p.density() + nr, p.liquid()[j] ) -
            p.density() - 1;
        if ( first > last || last < 1 )
            throw std::runtime_error( "Missing Maxwell plateau in " + path );
        // Close to Tc only one knot remains in the dome. Anchor the line
        // there and take the available specific-volume slope on its left.
        const int left = std::min( first, last - 1 );
        const auto* high = p.states() + ( last * nt + j ) * Count;
        const auto* low = p.states() + ( left * nt + j ) * Count;
        line[0] = high[Pressure];
        for ( Quantity q : { Energy, Charge } )
        {
            line[q + 1] = ( low[q] - high[q] ) /
                          ( 1 / p.density()[left] - 1 / p.density()[last] );
            line[q] = high[q] - line[q + 1] / p.density()[last];
        }
    }
    Kokkos::deep_copy( device, host );
    // EOS parameters must be trivially copyable, including in AdaptiveHalo
    // predicates. Retain both allocations for all copies of these pointers.
    Kokkos::push_finalize_hook(
        [host, device]() mutable
        {
            host = {};
            device = {};
        } );
    return p;
}

} // namespace eos
} // namespace model
} // namespace heliosk

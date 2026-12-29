//---------------------------------------------------------------------------//
/*!
  \file opacity.cpp
  \brief Check and load the tin opacity tables on the host.
*/
#include "radiation/opacity.hpp"

#include <bit>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string_view>

namespace heliosk
{
namespace radiation
{
//---------------------------------------------------------------------------//
OpacityTable::OpacityTable( Scalar gray_opacity )
    : _gray( gray_opacity )
{
    if ( !( _gray >= 0 && std::isfinite( _gray ) ) )
        throw std::invalid_argument( "Invalid gray opacity [m^2/kg]" );
}

//---------------------------------------------------------------------------//
OpacityTable::OpacityTable( const std::string& path )
{
    static_assert( std::endian::native == std::endian::little &&
                   sizeof( Scalar ) == 8 );
    std::ifstream file( path, std::ios::binary | std::ios::ate );
    if ( !file )
        throw std::runtime_error( "Cannot open opacity table: " + path );
    const auto bytes = file.tellg();
    file.seekg( 0 );
    auto check = [&]( bool ok )
    {
        if ( !ok )
            throw std::runtime_error( "Invalid opacity table: " + path );
    };
    auto read = [&]( auto* values, std::size_t count )
    {
        check( bool( file.read( reinterpret_cast<char*>( values ),
                                count * sizeof( *values ) ) ) );
    };

    char magic[8];
    read( magic, 8 );
    const std::string_view format( magic, 8 );
    const bool legacy = format == "SN8LTE01";
    check( legacy || format == "SNMGFLD1" );
    std::uint32_t n[4] = { 0, 0, 8, 2 };
    read( n, legacy ? 2 : 4 );
    const auto [nt, nr, ng, nm] = n;
    check( nt >= 2 && nr >= 2 && ng >= 1 && ( nm == 2 || nm == 3 ) );

    Scalar limits[4] = { 0.05, 50, 1.e-5, 1.e3 };
    if ( !legacy )
        read( limits, 4 );
    const auto [t_min, t_max, rho_min, rho_max] = limits;
    check( t_min > 0 && t_max > t_min && std::isfinite( t_max ) &&
           rho_min > 0 && rho_max > rho_min && std::isfinite( rho_max ) );
    _t_min = kelvin_per_ev * t_min;
    _rho_min = rho_min;
    _t_scale = ( nt - 1 ) / std::log( t_max / t_min );
    _rho_scale = ( nr - 1 ) / std::log( rho_max / rho_min );

    // Validate the entire layout, including product overflow, before
    // allocating.
    const auto remaining = static_cast<std::size_t>( bytes - file.tellg() );
    std::size_t count = sizeof( Scalar );
    for ( auto extent : n )
    {
        check( extent <= std::numeric_limits<int>::max() &&
               extent <= remaining / count );
        count *= extent;
    }
    check( remaining - count ==
           ( legacy ? 0 : sizeof( Scalar ) * ( ng + 1 ) ) );

    _edges = decltype( _edges )( "photon_edges_ev", ng + 1 );
    auto edges = Kokkos::create_mirror_view( _edges );
    if ( legacy )
    {
        constexpr Scalar sn8[] = { 0, 3.5, 7.344, 25, 65, 85, 100, 200, 3000 };
        for ( int i = 0; i <= 8; ++i )
            edges( i ) = sn8[i];
    }
    else
        read( edges.data(), ng + 1 );
    check( edges( 0 ) == 0 );
    for ( std::uint32_t i = 1; i <= ng; ++i )
        check( edges( i ) > edges( i - 1 ) && std::isfinite( edges( i ) ) );
    Kokkos::deep_copy( _edges, edges );

    _values = decltype( _values )( "ln_mass_opacity", nt, nr, nm, ng );
    auto values = Kokkos::create_mirror_view( _values );
    read( values.data(), values.size() );
    for ( std::size_t i = 0; i < values.size(); ++i )
        check( std::abs( values.data()[i] ) < 700 );
    Kokkos::deep_copy( _values, values );
}

} // namespace radiation
} // namespace heliosk

//---------------------------------------------------------------------------//
/*!
  \file generate_sn_feos.cpp
  \brief Generate a single-temperature Sn equilibrium table with FEOS 16.7.

  Run via scripts/generate_sn_feos.sh. FEOS uses eV, g/cm^3, erg/g and
  dyn/cm^2. Only the isolated generator links the upstream library.
*/
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <vector>

#include "libfeos.h"
#include "physics/physical_constants.hpp"

namespace tin
{
constexpr double ev_per_kelvin =
    heliosk::physics::boltzmann / heliosk::physics::elementary_charge;
using Axis = std::vector<double>;

//! Include cold liquid, binodal, critical region and hot plasma.
void logSpacing( Axis& axis, double low, double high, int intervals )
{
    for ( int i = 0; i < intervals; ++i )
        axis.push_back( low * std::pow( high / low, double( i ) / intervals ) );
    axis.push_back( high );
    std::sort( axis.begin(), axis.end() );
    axis.erase( std::unique( axis.begin(), axis.end() ), axis.end() );
}

struct State
{
    double pressure, energy, sound_speed, charge, heat_capacity;
};

//---------------------------------------------------------------------------//
//! Sample *total* matter with Maxwell enabled, preserving FEOS latent heat.
State matter( double rho, double ev )
{
    double p, e, s, f, q, z;
    int coexistence;
    FEOS_Get_EOS( 1, 0, 1, 1.e-3 * rho, ev, &coexistence, &p, &e, &s, &f, &q,
                  &z );
    // A constant datum keeps the cold end positive without affecting work.
    return { p * 0.1, e * 1.e-4 + 1.e5, 0, z, 0 };
}

void writeTable( const Axis& density, const Axis& temperature )
{
    Axis ev( temperature );
    for ( auto& t : ev )
        t *= ev_per_kelvin;
    int elements, count;
    double reliable;
    FEOS_Init_Mat( 1, 2160, 1, 1, ev.data(), ev.size(), &elements, &count,
                   &reliable );
    if ( elements != 1 || count < 2 || reliable <= 0 || reliable > ev.front() )
        throw std::runtime_error( "Unreliable Sn Maxwell construction" );

    double tc, rc, pc, h, s, z;
    FEOS_Get_Crit_Point( 1, &tc, &rc, &pc, &h, &s, &z );
    const double critical[] = { tc / ev_per_kelvin, rc * 1000, pc * 0.1 };
    std::cout << "Sn critical point (K, kg/m^3, Pa) " << critical[0] << ' '
              << critical[1] << ' ' << critical[2] << '\n';

    Axis isotherms( count ), liquid( count ), vapor( count ), other( count );
    double boiling;
    FEOS_Get_Binodal( 1, isotherms.data(), other.data(), liquid.data(),
                      vapor.data(), other.data(), other.data(), other.data(),
                      other.data(), other.data(), other.data(), other.data(),
                      other.data(), &boiling );

    const std::uint32_t nr = density.size(), nt = temperature.size();
    Axis saturated_liquid( nt, critical[1] ),
        saturated_vapor( nt, critical[1] );
    for ( unsigned j = 0; j < nt && ev[j] < tc; ++j )
    {
        const auto pos =
            std::lower_bound( isotherms.begin(), isotherms.end(), ev[j] );
        if ( pos == isotherms.end() || *pos != ev[j] )
            throw std::runtime_error( "Missing Maxwell isotherm at " +
                                      std::to_string( temperature[j] ) + " K" );
        saturated_liquid[j] = 1000 * liquid[pos - isotherms.begin()];
        saturated_vapor[j] = 1000 * vapor[pos - isotherms.begin()];
    }

    std::vector<State> table( nr * nt );
    for ( unsigned i = 0; i < nr; ++i )
        for ( unsigned j = 0; j < nt; ++j )
        {
            const auto k = i * nt + j;
            const auto a = table[k] = matter( density[i], ev[j] );
            if ( !( a.pressure > 0 && a.energy > 0 && a.charge >= 0 &&
                    a.charge <= 50 ) ||
                 !std::isfinite( a.pressure + a.energy ) ||
                 ( i && a.pressure < table[k - nt].pressure ) ||
                 ( j && ( a.energy <= table[k - 1].energy ||
                          a.pressure <= table[k - 1].pressure ) ) )
                throw std::runtime_error(
                    "Nonphysical FEOS sample at rho=" +
                    std::to_string( density[i] ) +
                    ", T=" + std::to_string( temperature[j] ) );
        }

    // Thermodynamic identity c_s^2 = p_rho|T + T (p_T|rho / rho)^2 / c_v.
    // Keep the plateau derivative exactly zero. At its edges use the
    // single-phase slope on the liquid or vapor side, never straddle the jump.
    for ( unsigned i = 0; i < nr; ++i )
        for ( unsigned j = 0; j < nt; ++j )
        {
            const auto k = i * nt + j;
            auto& a = table[k];
            const double rho = density[i];
            const bool liquid_side = rho >= saturated_liquid[j];
            const bool vapor_side = rho <= saturated_vapor[j];
            double dp_drho = 0;
            if ( liquid_side || vapor_side )
            {
                const auto lo = i && ( !liquid_side ||
                                       density[i - 1] >= saturated_liquid[j] )
                                    ? i - 1
                                    : i;
                const auto hi =
                    i + 1 < nr && ( !vapor_side ||
                                    density[i + 1] <= saturated_vapor[j] )
                        ? i + 1
                        : i;
                dp_drho = ( table[hi * nt + j].pressure -
                            table[lo * nt + j].pressure ) /
                          ( density[hi] - density[lo] );
            }
            const auto lo = j == nt - 1 ? j - 1 : j;
            const auto& low = table[i * nt + lo];
            const auto& high = table[i * nt + lo + 1];
            const double dt = temperature[lo + 1] - temperature[lo];
            const double dp_dt = ( high.pressure - low.pressure ) / dt;
            a.heat_capacity = ( high.energy - low.energy ) / dt;
            a.sound_speed =
                std::sqrt( dp_drho + temperature[j] * dp_dt * dp_dt /
                                         ( rho * rho * a.heat_capacity ) );
            if ( !( a.sound_speed > 0 ) ||
                 !std::isfinite( a.sound_speed + a.heat_capacity ) )
                throw std::runtime_error(
                    "Invalid Sn acoustic or caloric derivative" );
            if ( rho == 6900 && temperature[j] == 505 )
                std::cout << "Cold liquid (Pa, J/kg, m/s, Z, J/kg/K) "
                          << a.pressure << ' ' << a.energy << ' '
                          << a.sound_speed << ' ' << a.charge << ' '
                          << a.heat_capacity << '\n';
        }
    std::cout << nr << " densities x " << nt << " temperatures, " << count
              << " Maxwell isotherms\n";
    static_assert( std::endian::native == std::endian::little &&
                   sizeof( State ) == 40 );
    std::ofstream out;
    out.exceptions( std::ios::failbit | std::ios::badbit );
    out.open( "sn_pte.bin", std::ios::binary );
    out.write( "SnPTE01", 8 );
    out.write( reinterpret_cast<const char*>( &nr ), sizeof( nr ) );
    out.write( reinterpret_cast<const char*>( &nt ), sizeof( nt ) );
    out.write( reinterpret_cast<const char*>( critical ), sizeof( critical ) );
    for ( const Axis* axis : { &density, &temperature,
                               static_cast<const Axis*>( &saturated_liquid ),
                               static_cast<const Axis*>( &saturated_vapor ) } )
        out.write( reinterpret_cast<const char*>( axis->data() ),
                   axis->size() * sizeof( double ) );
    out.write( reinterpret_cast<const char*>( table.data() ),
               table.size() * sizeof( State ) );
    out.close();
}
} // namespace tin

//---------------------------------------------------------------------------//
int main()
{
    tin::Axis density{ 6.3e-4, 6899, 6901 };
    for ( int rho = 6500; rho <= 7300; rho += 10 )
        density.push_back( rho );
    tin::logSpacing( density, 1.e-10, 1000, 312 );
    tin::logSpacing( density, 1000, 6500, 80 );
    tin::logSpacing( density, 7300, 2.e4, 52 );
    tin::Axis temperature{ 400,
                           500,
                           505,
                           510,
                           530,
                           550,
                           600,
                           2000,
                           3000,
                           5470,
                           5500,
                           5510,
                           50 / tin::ev_per_kelvin };
    tin::logSpacing( temperature, 320, 5405, 175 );
    tin::logSpacing( temperature, 5510, 1.e8, 202 );
    FEOS_Initialize( 1, 0 );
    tin::writeTable( density, temperature );
    FEOS_Finalize();
}

//---------------------------------------------------------------------------//
/*! \file analyze_oscillating_drop.cpp
    \brief Liquid moments, mass conservation and capillary periods from Silo.

    Reads a HeliosK .visit series, including external PMPIO group references.
    Parameters R=0.4, rho_l=100, rho_g=5, sigma=200 are the ALPACA comparison.
    All integrals cover the simulated quarter domain, without a factor of four.
*/
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include <silo.h>

namespace oscillating_drop
{

using File = std::unique_ptr<DBfile, decltype( &DBClose )>;
using Mesh = std::unique_ptr<DBquadmesh, decltype( &DBFreeQuadmesh )>;
using MultiMesh = std::unique_ptr<DBmultimesh, decltype( &DBFreeMultimesh )>;
using Variable = std::unique_ptr<DBquadvar, decltype( &DBFreeQuadvar )>;

struct Sample
{
    bool sharp_interface = false;
    double time = 0.0;
    double volume = 0.0;
    double mass = 0.0;
    double kinetic = 0.0;
    double speed_integral = 0.0;
    double xx = 0.0;
    double yy = 0.0;
    double max_speed = 0.0;
    double min_pressure = std::numeric_limits<double>::max();
    double min_alpha = 1.0;
    double max_alpha = 0.0;
};

File openFile( const std::filesystem::path& path )
{
    File file( DBOpen( path.c_str(), DB_UNKNOWN, DB_READ ), &DBClose );
    if ( !file )
        throw std::runtime_error( "Cannot open " + path.string() );
    return file;
}

std::vector<double> readVariable( DBfile* file, const std::string& name,
                                  int count )
{
    Variable variable( DBGetQuadvar( file, name.c_str() ), &DBFreeQuadvar );
    if ( !variable || variable->datatype != DB_DOUBLE ||
         variable->centering != DB_ZONECENT || variable->nels != count )
        throw std::runtime_error( "Missing or incompatible zone variable " +
                                  name );
    const auto* values = static_cast<const double*>( variable->vals[0] );
    return { values, values + count };
}

Sample readSample( const std::filesystem::path& path )
{
    auto root = openFile( path );
    MultiMesh multimesh( DBGetMultimesh( root.get(), "mesh" ),
                         &DBFreeMultimesh );
    if ( !multimesh )
        throw std::runtime_error( "Missing root multimesh in " +
                                  path.string() );
    Sample sample;
    for ( int b = 0; b < multimesh->nblocks; ++b )
    {
        std::string name = multimesh->meshnames[b];
        File group( nullptr, &DBClose );
        DBfile* file = root.get();
        const auto colon = name.find( ':' );
        if ( colon != std::string::npos )
        {
            group = openFile( path.parent_path() / name.substr( 0, colon ) );
            file = group.get();
            name = name.substr( colon + 1 );
        }
        const std::string base = name.substr( 0, name.rfind( '/' ) + 1 );
        Mesh mesh( DBGetQuadmesh( file, name.c_str() ), &DBFreeQuadmesh );
        if ( !mesh || mesh->ndims != 2 || mesh->datatype != DB_DOUBLE ||
             mesh->coordtype != DB_COLLINEAR )
            throw std::runtime_error( "Expected a 2D rectilinear mesh: " +
                                      name );
        if ( b == 0 )
            sample.time = mesh->dtime;
        else if ( mesh->dtime != sample.time )
            throw std::runtime_error( "Inconsistent block times in " +
                                      path.string() );
        const int nx = mesh->dims[0] - 1, ny = mesh->dims[1] - 1;
        const auto* x = static_cast<const double*>( mesh->coords[0] );
        const auto* y = static_cast<const double*>( mesh->coords[1] );
        const auto rho = readVariable( file, base + "rho", nx * ny );
        const auto u = readVariable( file, base + "u", nx * ny );
        const auto v = readVariable( file, base + "v", nx * ny );
        const auto p = readVariable( file, base + "p", nx * ny );
        const auto mass_fraction =
            readVariable( file, base + "liquid_mass_fraction", nx * ny );
        const bool sharp =
            DBInqVarExists( file, ( base + "liquid_rho" ).c_str() ) &&
            DBInqVarExists( file, ( base + "volume_fraction" ).c_str() );
        sample.sharp_interface = sharp;
        const auto alpha = readVariable(
            file, base + ( sharp ? "volume_fraction" : "level_set" ), nx * ny );
        const auto liquid_rho =
            sharp ? readVariable( file, base + "liquid_rho", nx * ny ) : rho;
        const auto liquid_u =
            sharp ? readVariable( file, base + "liquid_u", nx * ny ) : u;
        const auto liquid_v =
            sharp ? readVariable( file, base + "liquid_v", nx * ny ) : v;
        for ( int j = 0; j < ny; ++j )
            for ( int i = 0; i < nx; ++i )
            {
                const int n = i + nx * j;
                const double area = ( x[i + 1] - x[i] ) * ( y[j + 1] - y[j] );
                const double cx = 0.5 * ( x[i + 1] + x[i] );
                const double cy = 0.5 * ( y[j + 1] + y[j] );
                const double speed2 =
                    liquid_u[n] * liquid_u[n] + liquid_v[n] * liquid_v[n];
                if ( !std::isfinite( rho[n] + speed2 + p[n] + alpha[n] +
                                     mass_fraction[n] ) ||
                     rho[n] <= 0.0 || p[n] <= 0.0 || alpha[n] < -1.0e-10 ||
                     alpha[n] > 1.0 + 1.0e-10 || mass_fraction[n] < -1.0e-10 ||
                     mass_fraction[n] > 1.0 + 1.0e-10 )
                    throw std::runtime_error( "Nonphysical state in " +
                                              path.string() );
                const double liquid_mass =
                    sharp ? liquid_rho[n] * alpha[n] * area
                          : rho[n] * mass_fraction[n] * area;
                sample.volume += alpha[n] * area;
                sample.mass += liquid_mass;
                sample.kinetic += 0.5 * liquid_mass * speed2;
                // Same liquid-side velocity-squared observable as ALPACA,
                // with cell-area weighting to support adaptive output.
                if ( alpha[n] > 0.5 )
                    sample.speed_integral += speed2 * area;
                sample.xx += alpha[n] * cx * cx * area;
                sample.yy += alpha[n] * cy * cy * area;
                sample.max_speed =
                    std::max( sample.max_speed, std::hypot( u[n], v[n] ) );
                sample.min_pressure = std::min( sample.min_pressure, p[n] );
                sample.min_alpha = std::min( sample.min_alpha, alpha[n] );
                sample.max_alpha = std::max( sample.max_alpha, alpha[n] );
            }
    }
    return sample;
}

//! Select broad maxima, then use a parabola through their three samples.
std::vector<double> peakTimes( const std::vector<Sample>& samples,
                               double expected_period )
{
    std::vector<double> peaks;
    double max_value = 0.0;
    for ( const auto& sample : samples )
        max_value = std::max( max_value, sample.speed_integral );
    for ( std::size_t i = 1; i + 1 < samples.size(); ++i )
    {
        const auto& a = samples[i - 1];
        const auto& b = samples[i];
        const auto& c = samples[i + 1];
        if ( b.speed_integral <= a.speed_integral ||
             b.speed_integral < c.speed_integral ||
             b.speed_integral < 0.01 * max_value )
            continue;
        bool broad_maximum = true;
        for ( const auto& other : samples )
            if ( std::abs( other.time - b.time ) < 0.2 * expected_period &&
                 other.speed_integral > b.speed_integral )
                broad_maximum = false;
        if ( !broad_maximum )
            continue;
        const double slope_left =
            ( b.speed_integral - a.speed_integral ) / ( b.time - a.time );
        const double slope_right =
            ( c.speed_integral - b.speed_integral ) / ( c.time - b.time );
        const double curvature =
            ( slope_right - slope_left ) / ( c.time - a.time );
        const double derivative = slope_left + curvature * ( b.time - a.time );
        const double offset = -derivative / ( 2.0 * curvature );
        const double time =
            b.time + std::clamp( offset, a.time - b.time, c.time - b.time );
        if ( peaks.empty() || time - peaks.back() > 0.6 * expected_period )
            peaks.push_back( time );
    }
    return peaks;
}

} // namespace oscillating_drop

int main( int argc, char** argv )
{
    try
    {
        const bool partial = argc == 4 && std::string( argv[3] ) == "--partial";
        if ( argc != 3 && !partial )
            throw std::runtime_error(
                "Usage: analyze_oscillating_drop "
                "<phase.visit> <diagnostics.csv> [--partial]" );
        const std::filesystem::path manifest( argv[1] );
        std::ifstream input( manifest );
        if ( !input )
            throw std::runtime_error( "Cannot read " + manifest.string() );
        std::vector<oscillating_drop::Sample> samples;
        std::string line;
        while ( std::getline( input, line ) )
            if ( !line.empty() && line[0] != '!' && line[0] != '#' )
                samples.push_back( oscillating_drop::readSample(
                    manifest.parent_path() / line ) );
        if ( samples.size() < 3 )
            throw std::runtime_error( "Need at least three frames" );
        std::sort( samples.begin(), samples.end(),
                   []( const auto& a, const auto& b )
                   { return a.time < b.time; } );
        std::ofstream csv( argv[2] );
        if ( !csv )
            throw std::runtime_error( "Cannot create diagnostics CSV" );
        csv << "time,liquid_area,liquid_mass,liquid_kinetic_energy,liquid_"
               "speed_integral,quadrupole,max_speed,min_pressure,min_alpha,max_"
               "alpha\n"
            << std::setprecision( 17 );
        double max_mass_error = 0.0;
        for ( const auto& sample : samples )
        {
            csv << sample.time << ',' << sample.volume << ',' << sample.mass
                << ',' << sample.kinetic << ',' << sample.speed_integral << ','
                << ( sample.yy - sample.xx ) / ( sample.yy + sample.xx ) << ','
                << sample.max_speed << ',' << sample.min_pressure << ','
                << sample.min_alpha << ',' << sample.max_alpha << '\n';
            max_mass_error = std::max(
                max_mass_error,
                std::abs( sample.mass / samples.front().mass - 1.0 ) );
        }
        constexpr double radius = 0.4, rho_liquid = 100.0, rho_gas = 5.0,
                         sigma = 200.0;
        const double pi = std::acos( -1.0 );
        const double energy_period =
            pi * std::sqrt( ( rho_liquid + rho_gas ) * radius * radius *
                            radius / ( 6.0 * sigma ) );
        std::cout
            << std::setprecision( 10 ) << "Frames: " << samples.size()
            << "\nFinal time: " << samples.back().time
            << "\nMaximum relative liquid mass drift: " << max_mass_error
            << "\nLinear-theory shape period: " << 2.0 * energy_period
            << "\nLinear-theory kinetic-energy period (ALPACA observable): "
            << energy_period << '\n';
        if ( samples.front().sharp_interface )
            std::cout << "Sharp interface: liquid mass is reconstructed "
                         "geometrically; Ghost Fluid evolution does not "
                         "enforce exact phase-mass conservation.\n";
        if ( partial )
        {
            std::cout << "Partial diagnostic only; complete-run oscillation "
                         "period is not assessed.\n";
            return 0;
        }
        const auto peaks =
            oscillating_drop::peakTimes( samples, energy_period );
        std::cout << "Resolved interior kinetic peaks: " << peaks.size()
                  << '\n';
        if ( peaks.size() < 2 )
            throw std::runtime_error(
                "Oscillation period unresolved: fewer than two broad kinetic "
                "peaks; inspect damping/extend run" );
        const double measured =
            ( peaks.back() - peaks.front() ) / ( peaks.size() - 1 );
        std::cout
            << "Measured kinetic-energy period: " << measured
            << "\nRelative period error: "
            << std::abs( measured / energy_period - 1.0 )
            << "\nReference: small-amplitude unbounded inviscid 2D theory; "
               "finite boundaries and numerical damping affect the result.\n";
        if ( std::abs( samples.back().time - 1.0 ) > 1.0e-10 )
            throw std::runtime_error(
                "Comparison incomplete: expected final time 1.0" );
        return 0;
    }
    catch ( const std::exception& error )
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
}

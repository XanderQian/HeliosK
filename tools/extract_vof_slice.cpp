//---------------------------------------------------------------------------//
/*!
  \file extract_vof_slice.cpp
  \brief Write a cell-aligned XZ or XY section of a HeliosK VOF plotfile.

  Usage: extract_vof_slice input.silo y|z coordinate_in_metres > slice.csv
  Each CSV row is an AMR leaf rectangle with the cell-average liquid fraction.
  The second plotted coordinate is z for a y cut and y for a z cut.

  Usage: extract_vof_slice input.silo --cells > leaves.bin
  Each block contains x,y,z node arrays, followed by C, curvature, p, u, v,
  w, div_u and amr_level in native double precision, x varying fastest.
  Block dimensions are supplied by the simulation input.
*/

#include <silo.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <limits>
#include <map>
#include <memory>
#include <string>

namespace vof_slice
{

[[noreturn]] void die( const std::string& message )
{
    std::fprintf( stderr, "extract_vof_slice: %s\n", message.c_str() );
    std::exit( 1 );
}

//---------------------------------------------------------------------------//
using Plot = std::unique_ptr<DBfile, decltype( &DBClose )>;

Plot openPlot( const std::filesystem::path& file )
{
    Plot db( DBOpen( file.c_str(), DB_PDB, DB_READ ), DBClose );
    if ( !db )
        die( "cannot open " + file.string() );
    return db;
}

//---------------------------------------------------------------------------//
//! Use half-open cells [lo,hi) and snap shared faces within roundoff.
bool writeBlock( DBfile* db, const std::string& path, int axis, double cut )
{
    std::unique_ptr<DBquadmesh, decltype( &DBFreeQuadmesh )> mesh(
        DBGetQuadmesh( db, path.c_str() ), DBFreeQuadmesh );
    if ( !mesh || mesh->ndims != 3 || mesh->coordtype != DB_COLLINEAR ||
         mesh->datatype != DB_DOUBLE )
        die( "expected 3D Cartesian mesh at " + path );

    if ( axis < 0 )
    {
        const auto group = path.substr( 0, path.rfind( '/' ) + 1 );
        for ( int d = 0; d < 3; ++d )
        {
            const std::size_t n = mesh->dims[d];
            if ( std::fwrite( mesh->coords[d], sizeof( double ), n, stdout ) !=
                 n )
                die( "could not write leaf coordinates" );
        }
        for ( const auto* key :
              { "C", "curvature", "p", "u", "v", "w", "div_u", "amr_level" } )
        {
            const auto name = group + key;
            std::unique_ptr<DBquadvar, decltype( &DBFreeQuadvar )> field(
                DBGetQuadvar( db, name.c_str() ), DBFreeQuadvar );
            if ( !field || field->ndims != 3 || field->nvals != 1 ||
                 ( field->datatype != DB_DOUBLE && field->datatype != DB_INT ) )
                die( "invalid VOF field at " + name );
            for ( int d = 0; d < 3; ++d )
                if ( field->dims[d] != mesh->dims[d] - 1 )
                    die( "expected cell-centred data at " + name );
            const std::size_t count = field->nels;
            if ( field->datatype == DB_DOUBLE )
            {
                if ( std::fwrite( field->vals[0], sizeof( double ), count,
                                  stdout ) != count )
                    die( "could not write " + name );
            }
            else
            {
                const auto* values = static_cast<const int*>( field->vals[0] );
                for ( std::size_t i = 0; i < count; ++i )
                {
                    const double value = values[i];
                    if ( std::fwrite( &value, sizeof( double ), 1, stdout ) !=
                         1 )
                        die( "could not write " + name );
                }
            }
        }
        return true;
    }

    const auto* nodes = static_cast<const double*>( mesh->coords[axis] );
    const int count = mesh->dims[axis];
    const double scale =
        std::max( std::abs( nodes[0] ), std::abs( nodes[count - 1] ) );
    const double tol = 32 * std::numeric_limits<double>::epsilon() * scale;
    const int layer =
        static_cast<int>( std::upper_bound( nodes, nodes + count, cut + tol ) -
                          nodes ) -
        1;
    if ( layer < 0 || layer >= count - 1 )
        return false;

    const std::string name = path.substr( 0, path.rfind( '/' ) + 1 ) + "C";
    std::unique_ptr<DBquadvar, decltype( &DBFreeQuadvar )> liquid(
        DBGetQuadvar( db, name.c_str() ), DBFreeQuadvar );
    if ( !liquid || liquid->ndims != 3 || liquid->datatype != DB_DOUBLE ||
         liquid->nvals != 1 )
        die( "expected scalar liquid fraction at " + name );
    for ( int d = 0; d < 3; ++d )
        if ( liquid->dims[d] != mesh->dims[d] - 1 )
            die( "expected cell-centred data at " + name );

    const int transverse = 3 - axis;
    const auto* x = static_cast<const double*>( mesh->coords[0] );
    const auto* y = static_cast<const double*>( mesh->coords[transverse] );
    const auto* c = static_cast<const double*>( liquid->vals[0] );
    const int nx = liquid->dims[0];
    const int ny = liquid->dims[1];
    for ( int row = 0; row < liquid->dims[transverse]; ++row )
    {
        const int j = axis == 1 ? layer : row;
        const int k = axis == 2 ? layer : row;
        // The VOF output policy stores x consecutively (Kokkos LayoutLeft).
        for ( int i = 0; i < nx; ++i )
            std::printf( "%.17g,%.17g,%.17g,%.17g,%.17g\n", x[i], x[i + 1],
                         y[row], y[row + 1], c[i + nx * ( j + ny * k )] );
    }
    return true;
}

//---------------------------------------------------------------------------//
void writeSlice( const std::filesystem::path& file, int axis, double cut )
{
    auto db = openPlot( file );
    std::unique_ptr<DBmultimesh, decltype( &DBFreeMultimesh )> blocks(
        DBGetMultimesh( db.get(), "mesh" ), DBFreeMultimesh );
    if ( !blocks || !blocks->meshnames )
        die( "missing root multimesh named mesh" );

    std::map<std::string, Plot> groups;
    bool found = false;
    if ( axis >= 0 )
        std::puts( "x_low,x_high,y_low,y_high,C" );
    for ( int b = 0; b < blocks->nblocks; ++b )
    {
        std::string path = blocks->meshnames[b];
        DBfile* part = db.get();
        // PMPIO writes additional groups as relative file:/block_GID/mesh.
        const auto colon = path.find( ':' );
        if ( colon != std::string::npos )
        {
            const auto group = path.substr( 0, colon );
            if ( !groups.contains( group ) )
                groups.emplace( group, openPlot( file.parent_path() / group ) );
            part = groups.at( group ).get();
            path.erase( 0, colon + 1 );
        }
        if ( writeBlock( part, path, axis, cut ) )
            found = true;
    }
    if ( !found )
        die( "slice lies outside the half-open mesh" );
}

} // namespace vof_slice

//---------------------------------------------------------------------------//
int main( int argc, char** argv )
{
    if ( argc == 3 && std::string( argv[2] ) == "--cells" )
    {
        vof_slice::writeSlice( argv[1], -1, 0 );
        return std::fflush( stdout ) == 0 ? 0 : 1;
    }
    if ( argc != 4 ||
         ( std::string( argv[2] ) != "y" && std::string( argv[2] ) != "z" ) )
        vof_slice::die( "usage: extract_vof_slice <input.silo> y|z "
                        "<coordinate_m> or --cells" );
    char* end = nullptr;
    const double cut = std::strtod( argv[3], &end );
    if ( end == argv[3] || *end || !std::isfinite( cut ) )
        vof_slice::die( "expected a finite coordinate" );
    vof_slice::writeSlice( argv[1], argv[2][0] == 'y' ? 1 : 2, cut );
    return std::fflush( stdout ) == 0 ? 0 : 1;
}

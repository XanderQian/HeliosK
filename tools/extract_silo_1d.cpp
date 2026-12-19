// Extract quasi-1d profiles (x, dx, amr_level, rho, u, p) from a HeliosK Silo
// plotfile (both single-grid /rank_<r>/ and AMR /block_<gid>/ hierarchies).
//
// Usage: extract_silo_1d <input.silo> <output.csv>

#include <silo.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace line_profile
{

struct Row
{
    double x;
    double dx;
    int amr_level;
    double rho;
    double u;
    double p;
};

[[noreturn]] void die( const std::string& msg )
{
    std::fprintf( stderr, "extract_silo_1d: %s\n", msg.c_str() );
    std::exit( 1 );
}

} // namespace line_profile

using namespace line_profile;

int main( int argc, char** argv )
{
    if ( argc != 3 )
        die( "usage: extract_silo_1d <input.silo> <output.csv>" );

    DBfile* db = DBOpen( argv[1], DB_PDB, DB_READ );
    if ( db == nullptr )
        die( std::string( "cannot open " ) + argv[1] );

    DBmultimesh* mm = DBGetMultimesh( db, "mesh" );
    if ( mm == nullptr )
        die( "no root multimesh named 'mesh'" );
    const int nblocks = mm->nblocks;
    std::vector<std::string> block_dirs( nblocks );
    for ( int r = 0; r < nblocks; ++r )
    {
        std::string mpath = mm->meshnames[r];
        const auto slash = mpath.rfind( '/' );
        if ( slash == std::string::npos )
            die( "unexpected mesh path in multimesh: " + mpath );
        block_dirs[r] = mpath.substr( 0, slash + 1 );
    }
    DBFreeMultimesh( mm );

    std::vector<Row> rows;
    for ( int r = 0; r < nblocks; ++r )
    {
        const std::string& base = block_dirs[r];

        DBquadmesh* qm = DBGetQuadmesh( db, ( base + "mesh" ).c_str() );
        if ( qm == nullptr )
            die( "missing quadmesh " + base + "mesh" );

        if ( qm->datatype != DB_DOUBLE )
            die( "quadmesh is not double precision" );
        const double* xnodes = static_cast<const double*>( qm->coords[0] );
        const int nx = qm->dims[0] - 1;
        const int ny = qm->dims[1] - 1;
        const int nz = ( qm->ndims > 2 ) ? qm->dims[2] - 1 : 0;
        if ( ny != 1 || ( qm->ndims > 2 && nz != 1 ) )
            die( "plotfile is not quasi-1d in x" );

        auto load_var = [&]( const char* name ) -> std::vector<double>
        {
            DBquadvar* qv = DBGetQuadvar( db, ( base + name ).c_str() );
            if ( qv == nullptr )
                die( std::string( "missing quadvar " ) + base + name );
            if ( qv->datatype != DB_DOUBLE )
                die( "quadvar is not double precision" );
            const double* vals = static_cast<const double*>( qv->vals[0] );
            std::vector<double> out( vals, vals + nx );
            DBFreeQuadvar( qv );
            return out;
        };

        std::vector<double> rho = load_var( "rho" );
        std::vector<double> u = load_var( "u" );
        std::vector<double> p = load_var( "p" );

        std::vector<int> lvl( nx, 0 );
        const std::string lvl_path = base + "amr_level";
        if ( DBInqVarExists( db, lvl_path.c_str() ) )
        {
            DBquadvar* qv = DBGetQuadvar( db, lvl_path.c_str() );
            if ( qv != nullptr && qv->datatype == DB_INT )
            {
                const int* ivals = static_cast<const int*>( qv->vals[0] );
                lvl.assign( ivals, ivals + nx );
            }
            if ( qv != nullptr )
                DBFreeQuadvar( qv );
        }

        for ( int i = 0; i < nx; ++i )
        {
            rows.push_back( { 0.5 * ( xnodes[i] + xnodes[i + 1] ),
                              xnodes[i + 1] - xnodes[i], lvl[i], rho[i], u[i],
                              p[i] } );
        }
        DBFreeQuadmesh( qm );
    }
    DBClose( db );

    std::sort( rows.begin(), rows.end(),
               []( const Row& a, const Row& b ) { return a.x < b.x; } );

    FILE* out = std::fopen( argv[2], "w" );
    if ( out == nullptr )
        die( std::string( "cannot write " ) + argv[2] );
    std::fprintf( out, "x,dx,amr_level,rho,u,p\n" );
    for ( const Row& row : rows )
    {
        std::fprintf( out, "%.17g,%.17g,%d,%.17g,%.17g,%.17g\n", row.x, row.dx,
                      row.amr_level, row.rho, row.u, row.p );
    }
    std::fclose( out );

    std::printf( "extracted %zu cells from %d blocks to %s\n", rows.size(),
                 nblocks, argv[2] );
    return 0;
}

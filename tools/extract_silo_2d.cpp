// Composite a 2D multi-block octree AMR Silo plotfile onto a uniform mesh at
// the finest refinement resolution, dumping raw x-fastest row-major binaries
// plus a small text header for offline plotting.
//
// Usage:
//   extract_silo_2d <plotfile_root.silo> <output_basename>
//
// Outputs:
//   <output_basename>_meta.txt      nx ny xlo ylo dx dy  (one per line pair)
//   <output_basename>_<var>.bin     nx*ny doubles, x fastest, NaN where empty
//
// Compile:
//   g++ -O2 tools/extract_silo_2d.cpp -I extern_libs/install/silo/include \
//       extern_libs/install/silo/lib/libsilo.a -lm -o tools/extract_silo_2d

#include <silo.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

namespace planar_flow
{

struct FlowBlock
{
    int level = 0;
    std::vector<double> x, y;
    std::vector<double> rho, u, v, p;
    std::vector<int> amr_level;
    int nx = 0, ny = 0;
};

std::string basenameOnly( const std::string& path )
{
    const auto pos = path.find_last_of( '/' );
    return ( pos == std::string::npos ) ? path : path.substr( pos + 1 );
}

} // namespace planar_flow

using namespace planar_flow;

int main( int argc, char** argv )
{
    if ( argc < 3 )
    {
        std::fprintf( stderr, "usage: %s <plotfile_root.silo> <out_base>\n",
                      argv[0] );
        return 1;
    }
    const std::string root_path = argv[1];
    const std::string out_base = argv[2];
    const std::string root_dir =
        ( root_path.find_last_of( '/' ) == std::string::npos )
            ? std::string( "." )
            : root_path.substr( 0, root_path.find_last_of( '/' ) );

    DBfile* root_db = DBOpen( root_path.c_str(), DB_PDB, DB_READ );
    if ( root_db == nullptr )
    {
        std::fprintf( stderr, "error: cannot open %s\n", root_path.c_str() );
        return 1;
    }

    DBmultimesh* mm = DBGetMultimesh( root_db, "mesh" );
    if ( mm == nullptr )
    {
        std::fprintf( stderr, "error: no /mesh multimesh in %s\n",
                      root_path.c_str() );
        return 1;
    }
    const int nblocks = mm->nblocks;
    std::vector<std::string> mesh_names( mm->meshnames,
                                         mm->meshnames + nblocks );

    std::map<std::string, DBfile*> file_cache;
    auto openGroup = [&]( const std::string& fname ) -> DBfile*
    {
        if ( fname.empty() )
            return root_db;
        auto it = file_cache.find( fname );
        if ( it != file_cache.end() )
            return it->second;
        const std::string full = root_dir + "/" + basenameOnly( fname );
        DBfile* f = DBOpen( full.c_str(), DB_PDB, DB_READ );
        if ( f == nullptr )
        {
            std::fprintf( stderr, "error: cannot open group file %s\n",
                          full.c_str() );
            std::exit( 1 );
        }
        file_cache[fname] = f;
        return f;
    };

    std::vector<FlowBlock> blocks;
    blocks.reserve( nblocks );

    for ( int g = 0; g < nblocks; ++g )
    {
        const std::string& entry = mesh_names[g];
        const auto colon = entry.find( ':' );
        const std::string fname =
            ( colon == std::string::npos ) ? "" : entry.substr( 0, colon );
        const std::string path =
            ( colon == std::string::npos ) ? entry : entry.substr( colon + 1 );

        DBfile* db = openGroup( fname );
        DBSetDir( db, "/" );

        DBquadmesh* qm = DBGetQuadmesh( db, path.c_str() );
        if ( qm == nullptr )
        {
            std::fprintf( stderr, "error: cannot read mesh %s in %s\n",
                          path.c_str(), fname.c_str() );
            return 1;
        }

        FlowBlock blk;
        blk.nx = qm->dims[0] - 1;
        blk.ny = qm->dims[1] - 1;
        const int nx1 = qm->dims[0], ny1 = qm->dims[1];
        blk.x.assign( (const double*)qm->coords[0],
                      (const double*)qm->coords[0] + nx1 );
        blk.y.assign( (const double*)qm->coords[1],
                      (const double*)qm->coords[1] + ny1 );

        const std::string bdir =
            path.substr( 0, path.find_last_of( '/' ) ); // /block_<gid>
        const int nzones = blk.nx * blk.ny;

        auto readDbl = [&]( const char* vname, std::vector<double>& out )
        {
            const std::string vpath = bdir + "/" + vname;
            DBquadvar* qv = DBGetQuadvar( db, vpath.c_str() );
            if ( qv == nullptr || qv->nvals < 1 )
            {
                std::fprintf( stderr, "error: cannot read quadvar %s\n",
                              vpath.c_str() );
                std::exit( 1 );
            }
            const double* ptr = (const double*)qv->vals[0];
            out.assign( ptr, ptr + nzones );
            DBFreeQuadvar( qv );
        };
        readDbl( "rho", blk.rho );
        readDbl( "u", blk.u );
        readDbl( "v", blk.v );
        readDbl( "p", blk.p );

        {
            const std::string vpath = bdir + "/amr_level";
            DBquadvar* qv = DBGetQuadvar( db, vpath.c_str() );
            if ( qv == nullptr || qv->nvals < 1 )
            {
                std::fprintf( stderr, "error: cannot read quadvar %s\n",
                              vpath.c_str() );
                return 1;
            }
            const int* ptr = (const int*)qv->vals[0];
            blk.amr_level.assign( ptr, ptr + nzones );
            DBFreeQuadvar( qv );
        }
        blk.level = blk.amr_level.empty() ? 0 : blk.amr_level[0];
        blocks.push_back( std::move( blk ) );
        DBFreeQuadmesh( qm );
    }

    // Composite: coarse blocks first so finer levels overwrite.
    std::stable_sort( blocks.begin(), blocks.end(),
                      []( const FlowBlock& a, const FlowBlock& b )
                      { return a.level < b.level; } );

    double xlo = 1e300, ylo = 1e300, xhi = -1e300, yhi = -1e300, dxmin = 1e300;
    for ( const auto& b : blocks )
    {
        xlo = std::min( xlo, b.x.front() );
        xhi = std::max( xhi, b.x.back() );
        ylo = std::min( ylo, b.y.front() );
        yhi = std::max( yhi, b.y.back() );
        dxmin = std::min( dxmin, ( b.x.back() - b.x.front() ) / b.nx );
    }
    const double dymin = [&]
    {
        double v = 1e300;
        for ( const auto& b : blocks )
            v = std::min( v, ( b.y.back() - b.y.front() ) / b.ny );
        return v;
    }();
    dxmin = std::min( dxmin, dymin );

    const int NX = (int)std::llround( ( xhi - xlo ) / dxmin );
    const int NY = (int)std::llround( ( yhi - ylo ) / dxmin );
    const double nan = std::nan( "" );

    std::vector<double> rho( (std::size_t)NX * NY, nan ),
        uu( (std::size_t)NX * NY, nan ), vv( (std::size_t)NX * NY, nan ),
        pp( (std::size_t)NX * NY, nan ), lvl( (std::size_t)NX * NY, nan );

    for ( const auto& b : blocks )
    {
        const double dxb = ( b.x.back() - b.x.front() ) / b.nx;
        const int scale = std::max( 1, (int)std::llround( dxb / dxmin ) );
        for ( int j = 0; j < b.ny; ++j )
        {
            for ( int i = 0; i < b.nx; ++i )
            {
                const int fi0 = (int)std::llround( ( b.x[i] - xlo ) / dxmin );
                const int fj0 = (int)std::llround( ( b.y[j] - ylo ) / dxmin );
                const double vv_r = b.rho[i + b.nx * j];
                const double vv_u = b.u[i + b.nx * j];
                const double vv_v = b.v[i + b.nx * j];
                const double vv_p = b.p[i + b.nx * j];
                const double vv_l = (double)b.amr_level[i + b.nx * j];
                for ( int dj = 0; dj < scale; ++dj )
                {
                    for ( int di = 0; di < scale; ++di )
                    {
                        const int fi = fi0 + di, fj = fj0 + dj;
                        if ( fi < 0 || fi >= NX || fj < 0 || fj >= NY )
                            continue;
                        const std::size_t idx = (std::size_t)fi + NX * fj;
                        rho[idx] = vv_r;
                        uu[idx] = vv_u;
                        vv[idx] = vv_v;
                        pp[idx] = vv_p;
                        lvl[idx] = vv_l;
                    }
                }
            }
        }
    }

    {
        std::string meta = out_base + "_meta.txt";
        FILE* f = std::fopen( meta.c_str(), "w" );
        std::fprintf( f, "%d %d %.17g %.17g %.17g %.17g\n", NX, NY, xlo, ylo,
                      dxmin, dxmin );
        std::fclose( f );
    }
    auto writeBin = [&]( const char* vname, const std::vector<double>& arr )
    {
        const std::string fn = out_base + "_" + vname + ".bin";
        FILE* f = std::fopen( fn.c_str(), "wb" );
        std::fwrite( arr.data(), sizeof( double ), arr.size(), f );
        std::fclose( f );
    };
    writeBin( "rho", rho );
    writeBin( "u", uu );
    writeBin( "v", vv );
    writeBin( "p", pp );
    writeBin( "amr_level", lvl );

    long filled = 0;
    for ( double q : rho )
        if ( !std::isnan( q ) )
            ++filled;
    std::printf(
        "composited %d blocks onto %dx%d finest mesh: %.2f%% covered\n",
        nblocks, NX, NY, 100.0 * filled / ( (double)NX * NY ) );

    for ( auto& [_, f] : file_cache )
        DBClose( f );
    DBClose( root_db );
    return 0;
}

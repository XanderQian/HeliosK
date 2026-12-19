//---------------------------------------------------------------------------//
/*!
  \file stl_surface.cpp
  \brief STL triangle decoding, vertex welding and weighted pseudonormals.
*/
#include "ibm/stl_surface.hpp"
#include "math/vector.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace heliosk
{
namespace ibm
{

namespace stl
{
using Vector = std::array<Scalar, 3>;

//! A vanishing sum of facet normals uses the original axial fallback.
Vector unitNormal( const Vector& normal )
{
    const Scalar length = math::norm( normal );
    if ( length <= 1.e-30 )
        return { 0, 0, 1 };
    const Scalar inverse = 1 / length;
    return { normal[0] * inverse, normal[1] * inverse, normal[2] * inverse };
}

struct WeldCell
{
    std::int64_t ix, iy, iz;
    bool operator==( const WeldCell& ) const = default;
};

struct WeldCellHash
{
    std::size_t operator()( const WeldCell& k ) const noexcept
    {
        const std::uint64_t h1 =
            static_cast<std::uint64_t>( k.ix ) * 73856093ULL;
        const std::uint64_t h2 =
            static_cast<std::uint64_t>( k.iy ) * 19349663ULL;
        const std::uint64_t h3 =
            static_cast<std::uint64_t>( k.iz ) * 83492791ULL;
        return static_cast<std::size_t>( h1 ^ h2 ^ h3 );
    }
};

bool isAsciiStl( std::ifstream& in, const std::size_t file_size )
{
    if ( file_size >= 84 )
    {
        char header[80]{};
        std::uint32_t tri_count = 0;
        in.seekg( 0, std::ios::beg );
        in.read( header, 80 );
        in.read( reinterpret_cast<char*>( &tri_count ), 4 );
        const std::size_t expected_binary_size =
            std::size_t( 84 ) + std::size_t( 50 ) * tri_count;
        if ( expected_binary_size == file_size )
        {
            // Confirm it is not an accidental ASCII size match by checking
            // for ASCII STL keywords in the opening bytes.
            const std::size_t check_len =
                std::min<std::size_t>( file_size, 512 );
            std::string probe( check_len, '\0' );
            in.seekg( 0, std::ios::beg );
            in.read( probe.data(), static_cast<std::streamsize>( check_len ) );
            for ( char& ch : probe )
                ch = static_cast<char>(
                    std::tolower( static_cast<unsigned char>( ch ) ) );
            if ( probe.find( "facet" ) != std::string::npos &&
                 probe.find( "vertex" ) != std::string::npos )
            {
                in.seekg( 0, std::ios::beg );
                return true;
            }
            in.seekg( 80, std::ios::beg );
            return false;
        }
    }
    in.seekg( 0, std::ios::beg );
    return true;
}

std::vector<std::array<Scalar, 9>> parseBinaryStl( std::ifstream& in )
{
    std::uint32_t n_tri = 0;
    in.seekg( 80, std::ios::beg );
    in.read( reinterpret_cast<char*>( &n_tri ), 4 );
    if ( !in )
        throw std::runtime_error( "loadStlMesh: failed reading binary header" );

    std::vector<std::array<Scalar, 9>> tris;
    tris.reserve( n_tri );
    char record[50];
    for ( std::uint32_t t = 0; t < n_tri; ++t )
    {
        in.read( record, 50 );
        if ( !in )
            throw std::runtime_error(
                "loadStlMesh: truncated binary STL triangle record" );
        float fvals[9];
        std::memcpy( fvals, record + 12, sizeof( float ) * 9 );
        std::array<Scalar, 9> tri{};
        for ( int m = 0; m < 9; ++m )
            tri[m] = static_cast<Scalar>( fvals[m] );
        tris.push_back( tri );
    }
    return tris;
}

std::vector<std::array<Scalar, 9>> parseAsciiStl( std::ifstream& in )
{
    std::vector<std::array<Scalar, 9>> tris;
    std::string token;
    while ( in >> token )
    {
        std::string lower = token;
        for ( char& ch : lower )
            ch = static_cast<char>(
                std::tolower( static_cast<unsigned char>( ch ) ) );
        if ( lower == "vertex" )
        {
            std::array<Scalar, 9> tri{};
            if ( !( in >> tri[0] >> tri[1] >> tri[2] ) )
                throw std::runtime_error(
                    "loadStlMesh: malformed vertex in ASCII STL" );

            for ( int k = 1; k < 3; ++k )
            {
                std::string vkw;
                if ( !( in >> vkw ) )
                    throw std::runtime_error(
                        "loadStlMesh: unexpected EOF inside ASCII STL facet" );
                for ( char& ch : vkw )
                    ch = static_cast<char>(
                        std::tolower( static_cast<unsigned char>( ch ) ) );
                if ( vkw != "vertex" || !( in >> tri[3 * k + 0] >>
                                           tri[3 * k + 1] >> tri[3 * k + 2] ) )
                {
                    throw std::runtime_error(
                        "loadStlMesh: expected 3 vertices per facet in ASCII "
                        "STL" );
                }
            }
            tris.push_back( tri );
        }
    }
    return tris;
}

} // namespace stl

//---------------------------------------------------------------------------//
WeldedTriangleMesh buildWeldedTriangleMesh(
    const std::vector<std::array<Scalar, 9>>& raw_triangles )
{
    using stl::Vector;
    using stl::WeldCell;
    using stl::WeldCellHash;

    if ( raw_triangles.empty() )
        throw std::runtime_error(
            "buildWeldedTriangleMesh: STL contains zero triangles" );

    // 1. Compute bounding box and filter degenerate triangles.
    std::array<Scalar, 3> bmin = { raw_triangles[0][0], raw_triangles[0][1],
                                   raw_triangles[0][2] };
    std::array<Scalar, 3> bmax = bmin;
    for ( const auto& t : raw_triangles )
    {
        for ( int k = 0; k < 3; ++k )
            for ( int d = 0; d < 3; ++d )
            {
                bmin[d] = std::min( bmin[d], t[3 * k + d] );
                bmax[d] = std::max( bmax[d], t[3 * k + d] );
            }
    }
    const Scalar diag = std::max(
        Scalar( 1.0e-12 ), math::norm( math::difference( bmax, bmin ) ) );
    const Scalar area_eps = Scalar( 1.0e-20 ) * diag * diag;
    const Scalar weld_tol = Scalar( 1.0e-11 ) * diag;
    const Scalar inv_cell = Scalar( 1.0 ) / weld_tol;

    // 2. Weld vertices across all valid triangles using quantized spatial hash.
    std::unordered_map<WeldCell, std::vector<int>, WeldCellHash> vertex_bins;
    std::vector<Vector> unique_verts;
    unique_verts.reserve( raw_triangles.size() / 2 + 8 );

    auto weldVertex = [&]( const Vector& p ) -> int
    {
        const std::int64_t kx =
            static_cast<std::int64_t>( std::llround( p[0] * inv_cell ) );
        const std::int64_t ky =
            static_cast<std::int64_t>( std::llround( p[1] * inv_cell ) );
        const std::int64_t kz =
            static_cast<std::int64_t>( std::llround( p[2] * inv_cell ) );

        const Scalar tol2 = weld_tol * weld_tol;
        for ( std::int64_t ox = -1; ox <= 1; ++ox )
            for ( std::int64_t oy = -1; oy <= 1; ++oy )
                for ( std::int64_t oz = -1; oz <= 1; ++oz )
                {
                    auto it = vertex_bins.find( { kx + ox, ky + oy, kz + oz } );
                    if ( it == vertex_bins.end() )
                        continue;
                    for ( const int vid : it->second )
                    {
                        const Vector diff =
                            math::difference( unique_verts[vid], p );
                        if ( math::dot( diff, diff ) <= tol2 )
                            return vid;
                    }
                }

        const int new_id = static_cast<int>( unique_verts.size() );
        unique_verts.push_back( p );
        vertex_bins[{ kx, ky, kz }].push_back( new_id );
        return new_id;
    };

    std::vector<std::array<int, 3>> tri_indices;
    std::vector<Vector> tri_face_normals;
    tri_indices.reserve( raw_triangles.size() );
    tri_face_normals.reserve( raw_triangles.size() );

    for ( const auto& t : raw_triangles )
    {
        const Vector a{ t[0], t[1], t[2] };
        const Vector b{ t[3], t[4], t[5] };
        const Vector c{ t[6], t[7], t[8] };
        const Vector n_raw =
            math::cross( math::difference( b, a ), math::difference( c, a ) );
        if ( math::dot( n_raw, n_raw ) <= area_eps )
            continue;

        const int ia = weldVertex( a );
        const int ib = weldVertex( b );
        const int ic = weldVertex( c );
        if ( ia == ib || ib == ic || ic == ia )
            continue;

        tri_indices.push_back( { ia, ib, ic } );
        tri_face_normals.push_back( stl::unitNormal( n_raw ) );
    }

    const int n_tris = static_cast<int>( tri_indices.size() );
    if ( n_tris == 0 )
        throw std::runtime_error(
            "buildWeldedTriangleMesh: no non-degenerate triangles found" );

    // 3. Accumulate angle-weighted vertex pseudonormals and build edge table.
    std::vector<Vector> vert_normals( unique_verts.size(), Vector{} );

    struct EdgeUse
    {
        int tri_id;
        int local_edge; // 0=ab, 1=bc, 2=ca
        bool forward;
    };
    std::map<std::pair<int, int>, std::vector<EdgeUse>> edge_map;

    for ( int tid = 0; tid < n_tris; ++tid )
    {
        const auto& tv = tri_indices[tid];
        const Vector& fn = tri_face_normals[tid];
        const Vector p[3] = { unique_verts[tv[0]], unique_verts[tv[1]],
                              unique_verts[tv[2]] };

        for ( int k = 0; k < 3; ++k )
        {
            const Vector e1 =
                stl::unitNormal( math::difference( p[( k + 1 ) % 3], p[k] ) );
            const Vector e2 =
                stl::unitNormal( math::difference( p[( k + 2 ) % 3], p[k] ) );
            const Scalar cos_a = std::clamp( math::dot( e1, e2 ),
                                             Scalar( -1.0 ), Scalar( 1.0 ) );
            const Scalar angle = std::acos( cos_a );
            for ( int d = 0; d < 3; ++d )
                vert_normals[tv[k]][d] += fn[d] * angle;

            const int u = tv[k];
            const int v = tv[( k + 1 ) % 3];
            const bool fwd = ( u < v );
            const std::pair<int, int> key =
                fwd ? std::make_pair( u, v ) : std::make_pair( v, u );
            edge_map[key].push_back( { tid, k, fwd } );
        }
    }

    for ( auto& vn : vert_normals )
        vn = stl::unitNormal( vn );

    // 4. Verify closed manifoldness and compute per-edge pseudonormals.
    bool watertight = true;
    std::vector<Vector> edge_normals( 3 * n_tris, Vector{} );
    for ( const auto& [key, uses] : edge_map )
    {
        if ( uses.size() != 2 || uses[0].forward == uses[1].forward )
            watertight = false;

        Vector sum{};
        for ( const auto& u : uses )
            for ( int d = 0; d < 3; ++d )
                sum[d] += tri_face_normals[u.tri_id][d];
        const Vector en = stl::unitNormal( sum );
        for ( const auto& u : uses )
            edge_normals[3 * u.tri_id + u.local_edge] = en;
    }

    // 5. Pack output flat arrays.
    WeldedTriangleMesh out;
    out.num_triangles = n_tris;
    out.num_unique_vertices = static_cast<int>( unique_verts.size() );
    out.is_watertight = watertight;
    out.bounds_min = bmin;
    out.bounds_max = bmax;
    out.vertices.resize( 9 * n_tris );
    out.face_normals.resize( 3 * n_tris );
    out.edge_normals.resize( 9 * n_tris );
    out.vertex_normals.resize( 9 * n_tris );

    for ( int tid = 0; tid < n_tris; ++tid )
    {
        const auto& tv = tri_indices[tid];
        for ( int d = 0; d < 3; ++d )
            out.face_normals[3 * tid + d] = tri_face_normals[tid][d];

        for ( int k = 0; k < 3; ++k )
            for ( int d = 0; d < 3; ++d )
            {
                const int component = 9 * tid + 3 * k + d;
                out.vertices[component] = unique_verts[tv[k]][d];
                out.edge_normals[component] = edge_normals[3 * tid + k][d];
                out.vertex_normals[component] = vert_normals[tv[k]][d];
            }
    }

    return out;
}

//---------------------------------------------------------------------------//
WeldedTriangleMesh loadStlMesh( const StlSurfaceConfig& cfg )
{
    std::ifstream in( cfg.path, std::ios::binary | std::ios::ate );
    if ( !in )
        throw std::runtime_error( "loadStlMesh: cannot open STL file '" +
                                  cfg.path + "'" );
    const std::size_t file_size = static_cast<std::size_t>( in.tellg() );

    auto tris = stl::isAsciiStl( in, file_size ) ? stl::parseAsciiStl( in )
                                                 : stl::parseBinaryStl( in );
    if ( tris.empty() )
        throw std::runtime_error( "loadStlMesh: no triangles parsed from '" +
                                  cfg.path + "'" );

    if ( cfg.scale != Scalar( 1.0 ) || cfg.translate[0] != Scalar( 0.0 ) ||
         cfg.translate[1] != Scalar( 0.0 ) ||
         cfg.translate[2] != Scalar( 0.0 ) )
    {
        for ( auto& tri : tris )
        {
            for ( int k = 0; k < 3; ++k )
                for ( int d = 0; d < 3; ++d )
                    tri[3 * k + d] =
                        cfg.scale * tri[3 * k + d] + cfg.translate[d];

            // Negative scaling reverses winding orientation.
            if ( cfg.scale < Scalar( 0.0 ) )
            {
                for ( int d = 0; d < 3; ++d )
                    std::swap( tri[3 + d], tri[6 + d] );
            }
        }
    }

    return buildWeldedTriangleMesh( tris );
}

} // namespace ibm
} // namespace heliosk

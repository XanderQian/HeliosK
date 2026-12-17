#ifndef HELIOSK_LASER_SURFACE_ABSORPTION_HPP
#define HELIOSK_LASER_SURFACE_ABSORPTION_HPP

//---------------------------------------------------------------------------//
/*!
  \file surface_absorption.hpp
  \brief First-hit optics on a spherical drop or its initial AMR PLIC surface.
*/
#include <algorithm>
#include <cmath>
#include <limits>
#include <type_traits>
#include <vector>

#include "laser/laser_source.hpp"
#include "physics/physical_constants.hpp"
#include "vof/fields.hpp"
#include "vof/interface.hpp"

namespace heliosk
{
namespace laser
{
//---------------------------------------------------------------------------//
//! Constant effective absorptance of an opaque target. Reflection escapes.
struct SurfaceAbsorption
{
    Scalar absorptance = 0;
    int latitudes = 64;
    int azimuths = 128;
    bool use_plic = false;

    int size() const { return latitudes * azimuths; }
    Scalar solidAngle() const { return 4 * physics::pi / size(); }

    //! Uniform in cosine of polar angle and in azimuth, hence equal area.
    vof::Vector normal( int index, Scalar u = 0.5, Scalar v = 0.5 ) const
    {
        const Scalar z = 2 * ( index / azimuths + u ) / latitudes - 1;
        const Scalar phi =
            2 * physics::pi * ( index % azimuths + v ) / azimuths;
        const Scalar r = std::sqrt( std::max( Scalar( 0 ), 1 - z * z ) );
        return { r * std::cos( phi ), r * std::sin( phi ), z };
    }

    //! Deposit once per ray. The projected aperture already accounts for
    //! incidence angle. A second cosine factor would lose energy at grazing.
    void deposit( std::vector<Scalar>& fractions, const vof::Vector& n,
                  Scalar weight ) const
    {
        const Scalar u = 0.5 * ( 1 + n[2] ) * latitudes - 0.5;
        const Scalar v =
            std::atan2( n[1], n[0] ) * azimuths / ( 2 * physics::pi ) - 0.5;
        const int i = static_cast<int>( std::floor( u ) );
        const int j = static_cast<int>( std::floor( v ) );
        for ( int a = 0; a < 2; ++a )
            for ( int b = 0; b < 2; ++b )
            {
                const int row = std::clamp( i + a, 0, latitudes - 1 );
                const int col = ( j + b + azimuths ) % azimuths;
                fractions[row * azimuths + col] +=
                    weight * ( a ? u - i : 1 - ( u - i ) ) *
                    ( b ? v - j : 1 - ( v - j ) );
            }
    }
};

//---------------------------------------------------------------------------//
//! Each cut cell is owned by just one rank, including on a block boundary.
struct LiquidFacet
{
    vof::Plane plane;
    vof::Vector center;
    Scalar dx;
};

inline std::vector<LiquidFacet> liquidFacets( const vof::Mesh& mesh,
                                              vof::State& state )
{
    vof::fillBoundary( state, mesh, true );
    const auto q = state.view();
    const auto n = mesh.blockCells();
    const auto low = mesh.blockLowCorners();
    const auto h = mesh.blockCellSizes();
    const int g = mesh.haloWidth();
    std::vector<LiquidFacet> cuts;
    for ( int b = 0; b < mesh.numLocalBlocks(); ++b )
        for ( int i = g; i < n[0] + g; ++i )
            for ( int j = g; j < n[1] + g; ++j )
                for ( int k = g; k < n[2] + g; ++k )
                {
                    if ( !vof::resolvedCut( q( b, i, j, k, 0 ) ) )
                        continue;
                    const Scalar dx = h( b, 0 );
                    const vof::Vector center{
                        low( b, 0 ) + ( i - g + 0.5 ) * dx,
                        low( b, 1 ) + ( j - g + 0.5 ) * dx,
                        low( b, 2 ) + ( k - g + 0.5 ) * dx };
                    cuts.push_back(
                        { vof::reconstruct( q, b, i, j, k ), center, dx } );
                }
    return cuts;
}

//---------------------------------------------------------------------------//
/*!
  \brief Fraction of a beam in each patch, plus the missed fraction.

  The analytic mode is independent of the VOF grid. In PLIC mode only rays
  near the initial spherical surface are distributed. Each rank intersects
  its own leaf polygons. A global minimum selects a single front face, even
  on a shared edge. The angular map always refers to the initial sphere.
*/
inline std::vector<Scalar>
traceSurface( MPI_Comm comm, const Beam& beam, std::uint64_t seed,
              const SurfaceAbsorption& surface, const vof::Vector& center,
              Scalar radius, const std::vector<LiquidFacet>& facets )
{
    int rank;
    MPI_Comm_rank( comm, &rank );
    std::vector<IncidentRay> rays;
    if ( !rank )
        rays = incidentRays( beam, seed, 0 );
    int ok = rank || !rays.empty();
    MPI_Bcast( &ok, 1, MPI_INT, 0, comm );
    if ( !ok )
        throw std::invalid_argument( "Invalid laser aperture or ray weights" );
    std::vector<Scalar> fractions( surface.size() + 1 );
    Scalar margin = 0;
    if ( surface.use_plic )
    {
        for ( const auto& facet : facets )
            margin = std::max( margin, facet.dx );
        MPI_Allreduce( MPI_IN_PLACE, &margin, 1, MPI_DOUBLE, MPI_MAX, comm );
        if ( margin == 0 )
            throw std::invalid_argument(
                "PLIC irradiation needs resolved interface cells" );
        margin *= std::sqrt( 3. );
    }

    auto position = []( const std::array<Scalar, 3>& v ) -> vof::Vector
    { return { v[0], v[1], v[2] }; };
    auto deposit = [&]( const IncidentRay& ray, Scalar distance )
    {
        vof::Vector n;
        Scalar r2 = 0;
        for ( int d = 0; d < 3; ++d )
        {
            n[d] = ray.origin[d] - center[d] + distance * ray.direction[d];
            r2 += n[d] * n[d];
        }
        if ( !( r2 > 0 ) )
        {
            fractions.back() += ray.weight;
            return;
        }
        for ( auto& a : n )
            a /= std::sqrt( r2 );
        surface.deposit( fractions, n, ray.weight );
    };

    // Discard rays outside the bounding sphere before any MPI transfer.
    std::size_t count = 0;
    for ( const auto& ray : rays )
    {
        Scalar t;
        const vof::Vector origin = position( ray.origin );
        Scalar r2 = 0;
        for ( int d = 0; d < 3; ++d )
            r2 += ( origin[d] - center[d] ) * ( origin[d] - center[d] );
        if ( surface.use_plic &&
             r2 < ( radius + margin ) * ( radius + margin ) )
            rays[count++] = ray;
        else if ( !vof::sphereIntersection( origin, position( ray.direction ),
                                            center, radius + margin, t ) )
            fractions.back() += ray.weight;
        else if ( surface.use_plic )
            rays[count++] = ray;
        else
            deposit( ray, t );
    }
    if ( surface.use_plic )
    {
        static_assert( std::is_trivially_copyable_v<IncidentRay> );
        int size = static_cast<int>( count );
        MPI_Bcast( &size, 1, MPI_INT, 0, comm );
        rays.resize( size );
        MPI_Bcast( rays.data(), size * sizeof( IncidentRay ), MPI_BYTE, 0,
                   comm );
        const Scalar miss = std::numeric_limits<Scalar>::max();
        std::vector<Scalar> nearest( size, miss );
        for ( int r = 0; r < size; ++r )
        {
            const auto origin = position( rays[r].origin );
            const auto direction = position( rays[r].direction );
            for ( const auto& facet : facets )
            {
                Scalar t;
                if ( vof::plicIntersection( facet.plane, facet.center, facet.dx,
                                            origin, direction, t ) )
                    nearest[r] = std::min( nearest[r], t );
            }
        }
        MPI_Reduce( rank ? nearest.data() : MPI_IN_PLACE, nearest.data(), size,
                    MPI_DOUBLE, MPI_MIN, 0, comm );
        if ( !rank )
            for ( int r = 0; r < size; ++r )
                if ( nearest[r] == miss )
                    fractions.back() += rays[r].weight;
                else
                    deposit( rays[r], nearest[r] );
    }
    MPI_Bcast( fractions.data(), surface.size() + 1, MPI_DOUBLE, 0, comm );
    return fractions;
}

} // namespace laser
} // namespace heliosk
#endif // end HELIOSK_LASER_SURFACE_ABSORPTION_HPP

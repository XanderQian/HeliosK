//---------------------------------------------------------------------------//
/*!
  \file advection.hpp
  \brief Split geometric volume and consistent momentum transport on leaf cells.
*/
#ifndef HELIOSK_VOF_ADVECTION_HPP
#define HELIOSK_VOF_ADVECTION_HPP

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "math/slope_limiter.hpp"
#include "physics/physical_constants.hpp"
#include "vof/mixture_fields.hpp"
#include "vof/plic.hpp"
#include "vof/refinement.hpp"

namespace heliosk
{
namespace vof
{

//---------------------------------------------------------------------------//
KOKKOS_INLINE_FUNCTION Scalar speed( const View& q,
                                     const PhaseProperties& properties, int b,
                                     const int* p, int d )
{
    return q( b, p[0], p[1], p[2], d + 1 ) /
           properties.density( q( b, p[0], p[1], p[2], 0 ) );
}

//! Liquid fraction of the swept donor slab. The returned value is intensive.
KOKKOS_INLINE_FUNCTION Scalar sweptFraction( const View& q, int b, const int* p,
                                             int axis, Scalar courant )
{
    const Scalar c = q( b, p[0], p[1], p[2], 0 );
    if ( c == 0 || c == 1 || courant == 0 )
        return c;
    Vector low = { -0.5, -0.5, -0.5 };
    Vector high = { 0.5, 0.5, 0.5 };
    if ( courant > 0 )
        low[axis] = 0.5 - courant;
    else
        high[axis] = -0.5 - courant;
    if ( high[axis] == low[axis] )
        return c;
    return fraction( reconstruct( q, b, p[0], p[1], p[2] ), low, high );
}

//---------------------------------------------------------------------------//
//! Capacity for one sweep, including each block's upper face.
inline int maxSweptFaces( const Mesh& mesh )
{
    const auto n = mesh.blockCells();
    const int cells = n[0] * n[1] * n[2];
    return mesh.numLocalBlocks() *
           ( cells + cells / std::min( { n[0], n[1], n[2] } ) );
}

//---------------------------------------------------------------------------//
/*!
  \brief Weymouth-Yue splitting with one projected velocity for all sweeps.

  Freeze the compression indicator and its momentum multiplier at time n.
  Their directional sources cancel for a solenoidal transport field. The
  phase flux sets the mass carried by the same slab in all momentum fluxes.

  With selective refinement the four fine donors on a coarse face receive
  disjoint portions of the same parent PLIC, each with the parent velocity.
  A fine sweep can remove at most its virtual child's liquid or gas. Even
  with two outflow faces, a coarse slab at CFL <= 1/2 on the other side
  cannot overlap these children. Synchronize the fine fluxes before applying
  the directional source with the area-averaged transport speed.
*/
inline void advect( MixtureState& state, MixtureState& previous, Faces<4>& flux,
                    const Faces<1>& velocity, const Mesh& mesh,
                    PhaseProperties properties, Scalar dt, int step,
                    bool selective = false,
                    Kokkos::View<int*> mixed_faces = {} )
{
    const auto q = state.view();
    const auto old = previous.view();
    const auto h = mesh.blockCellSizes();
    const auto w = faceViews( velocity );
    const auto f = faceViews( flux );
    const int capacity = maxSweptFaces( mesh );
    if ( mixed_faces.extent_int( 0 ) < capacity + 1 )
        mixed_faces = Kokkos::View<int*>(
            Kokkos::ViewAllocateWithoutInitializing( "vof_mixed_faces" ),
            capacity + 1 );
    const auto n = mesh.blockCells();
    const int g = mesh.haloWidth();
    const int order[6][3] = { { 0, 1, 2 }, { 1, 2, 0 }, { 2, 0, 1 },
                              { 2, 1, 0 }, { 1, 0, 2 }, { 0, 2, 1 } };
    for ( int sweep = 0; sweep < 3; ++sweep )
    {
        const int d = order[step % 6][sweep];
        if ( selective && mesh.maxLevel() > 0 )
            fillBoundary<2>( state, mesh, true, PhaseTransfer{ properties } );
        else
            fillBoundary<2>( state, mesh, true );
        const auto fd = f[d];
        const auto wd = w[d];
        const int ny = n[1] + ( d == 1 ), nz = n[2] + ( d == 2 );
        const int faces = ( n[0] + ( d == 0 ) ) * ny * nz;
        // The first entry counts mixed donors. Keep the queue and count
        // on device so the PLIC pass needs no host-side synchronization.
        Kokkos::deep_copy( Kokkos::DefaultExecutionSpace(),
                           Kokkos::subview( mixed_faces, 0 ), 0 );
        Kokkos::parallel_for(
            "vof_pure_faces", cellRange( mesh, d ),
            KOKKOS_LAMBDA( int b, int i, int j, int k ) {
                const Scalar un = wd( b, i, j, k, 0 );
                const Scalar s = dt * un / h( b, d );
                int p[3] = { i, j, k };
                p[d] -= un > 0;
                const Scalar donor = q( b, p[0], p[1], p[2], 0 );
                if ( donor != 0 && donor != 1 && un != 0 )
                {
                    const int slot =
                        Kokkos::atomic_fetch_add( &mixed_faces( 0 ), 1 );
                    mixed_faces( slot + 1 ) =
                        b * faces + ( ( i - g ) * ny + j - g ) * nz + k - g;
                    return;
                }
                const Scalar c = donor;
                fd( b, i, j, k, 0 ) = un * c;
                const Scalar mass = un * properties.density( c );
                int left[3] = { p[0], p[1], p[2] },
                    right[3] = { p[0], p[1], p[2] };
                --left[d];
                ++right[d];
                // A mixed donor may expel its entire dense phase in a thin
                // slab. A velocity slope on that slab would leave its
                // momentum defect in the residual light phase.
                const bool smooth =
                    ( donor == 0 || donor == 1 ) &&
                    q( b, left[0], left[1], left[2], 0 ) == donor &&
                    q( b, right[0], right[1], right[2], 0 ) == donor;
                for ( int a = 0; a < 3; ++a )
                {
                    const Scalar u = speed( q, properties, b, p, a );
                    const Scalar dl = u - speed( q, properties, b, left, a );
                    const Scalar dr = speed( q, properties, b, right, a ) - u;
                    const Scalar slope =
                        smooth && dl * dr > 0 ? math::minmod( dl, dr ) : 0;
                    const Scalar distance = 0.5 * ( ( un > 0 ? 1 : -1 ) - s );
                    fd( b, i, j, k, a + 1 ) = mass * ( u + distance * slope );
                }
            } );
        // Only mixed donors reconstruct the interface. Their momentum
        // uses the donor velocity without the pure-phase slope correction.
        Kokkos::parallel_for(
            "vof_plic_faces", mesh.numLocalBlocks() * faces,
            KOKKOS_LAMBDA( int t ) {
                if ( t >= mixed_faces( 0 ) )
                    return;
                const int index = mixed_faces( t + 1 );
                const int b = index / faces,
                          i = g + index % faces / ( ny * nz ),
                          j = g + index / nz % ny, k = g + index % nz;
                const Scalar un = wd( b, i, j, k, 0 );
                int p[3] = { i, j, k };
                p[d] -= un > 0;
                const Scalar c =
                    sweptFraction( q, b, p, d, dt * un / h( b, d ) );
                fd( b, i, j, k, 0 ) = un * c;
                const Scalar mass = un * properties.density( c );
                for ( int a = 0; a < 3; ++a )
                    fd( b, i, j, k, a + 1 ) =
                        mass * speed( q, properties, b, p, a );
            } );
        flux.synchronize( {}, d );

        int bad = 0;
        Kokkos::parallel_reduce(
            "vof_sweep", cellRange( mesh ),
            KOKKOS_LAMBDA( int b, int i, int j, int k, int& failures ) {
                int hi[3] = { i, j, k };
                ++hi[d];
                const Scalar r = dt / h( b, d );
                const Scalar dilatation =
                    wd( b, hi[0], hi[1], hi[2], 0 ) - wd( b, i, j, k, 0 );
                // Only owned cells contribute the frozen split source.
                // Save them before the first update, without copying halos.
                if ( sweep == 0 )
                    for ( int m = 0; m < 4; ++m )
                        old( b, i, j, k, m ) = q( b, i, j, k, m );
                const Scalar c0 = old( b, i, j, k, 0 );
                const Scalar indicator = c0 >= 0.5 ? 1 : 0;
                const Scalar multiplier =
                    properties.density( indicator ) / properties.density( c0 );
                for ( int m = 0; m < 4; ++m )
                {
                    const Scalar compression =
                        m == 0 ? indicator : multiplier * old( b, i, j, k, m );
                    q( b, i, j, k, m ) +=
                        r * ( fd( b, i, j, k, m ) -
                              fd( b, hi[0], hi[1], hi[2], m ) +
                              compression * dilatation );
                    if ( !Kokkos::isfinite( q( b, i, j, k, m ) ) )
                        ++failures;
                }
                Scalar& c = q( b, i, j, k, 0 );
                if ( c < -1.e-12 || c > 1 + 1.e-12 )
                    ++failures;
                c = Kokkos::min( Scalar( 1 ), Kokkos::max( Scalar( 0 ), c ) );
            },
            bad );
        if ( mesh.globalGrid()->commSize() > 1 )
            MPI_Allreduce( MPI_IN_PLACE, &bad, 1, MPI_INT, MPI_MAX,
                           mesh.globalGrid()->comm() );
        if ( bad )
            throw std::runtime_error(
                "Invalid VOF sweep: nonfinite state or unbounded fraction" );
    }
}

//---------------------------------------------------------------------------//
/*!
  \brief Explicit divergence of the symmetric Newtonian stress tensor.

  Form tangential derivatives from the two adjacent cell stencils. Reflux
  the traction before applying its divergence to the advected momentum.
*/
inline void diffuse( MixtureState& state, Faces<4>& flux, const Mesh& mesh,
                     PhaseProperties properties, Scalar dt )
{
    if ( properties.mu_gas == 0 && properties.mu_liquid == 0 )
        return;
    fillBoundary<1>( state, mesh, true );
    const auto q = state.view();
    const auto h = mesh.blockCellSizes();
    const auto f = faceViews( flux );
    for ( int d = 0; d < 3; ++d )
    {
        const auto fd = f[d];
        Kokkos::parallel_for(
            "vof_traction", cellRange( mesh, d ),
            KOKKOS_LAMBDA( int b, int i, int j, int k ) {
                int l[3] = { i, j, k }, r[3] = { i, j, k };
                --l[d];
                const Scalar ml =
                    properties.viscosity( q( b, l[0], l[1], l[2], 0 ) );
                const Scalar mr = properties.viscosity( q( b, i, j, k, 0 ) );
                const Scalar mu = ml + mr > 0 ? 2 * ml * mr / ( ml + mr ) : 0;
                fd( b, i, j, k, 0 ) = 0;
                for ( int a = 0; a < 3; ++a )
                {
                    const Scalar normal = ( speed( q, properties, b, r, a ) -
                                            speed( q, properties, b, l, a ) ) /
                                          h( b, d );
                    Scalar cross = normal;
                    if ( a != d )
                    {
                        ++l[a];
                        ++r[a];
                        const Scalar plus = speed( q, properties, b, l, d ) +
                                            speed( q, properties, b, r, d );
                        l[a] -= 2;
                        r[a] -= 2;
                        const Scalar minus = speed( q, properties, b, l, d ) +
                                             speed( q, properties, b, r, d );
                        ++l[a];
                        ++r[a];
                        cross = 0.25 * ( plus - minus ) / h( b, a );
                    }
                    fd( b, i, j, k, a + 1 ) = mu * ( normal + cross );
                }
            } );
    }
    flux.synchronize();
    Kokkos::parallel_for(
        "vof_viscosity", cellRange( mesh ),
        KOKKOS_LAMBDA( int b, int i, int j, int k ) {
            for ( int d = 0; d < 3; ++d )
            {
                int hi[3] = { i, j, k };
                ++hi[d];
                for ( int m = 1; m < 4; ++m )
                    q( b, i, j, k, m ) += dt / h( b, d ) *
                                          ( f[d]( b, hi[0], hi[1], hi[2], m ) -
                                            f[d]( b, i, j, k, m ) );
            }
        } );
}

//---------------------------------------------------------------------------//
/*!
  \brief Common explicit transport, viscous and capillary step on all levels.
  \param flux Supply the transport fluxes for selective AMR. They are reused
  to measure the positive and negative parts of the subface speed separately.

  A coarse face can have zero net speed with nonzero inflow. The phase below
  half a cell at the start of the step (gas on a tie) has no split source.
  Its total incoming volume over all sweeps must not exceed half a cell.
  Keep the per-axis slab width constraint as well.
*/
inline Scalar stableStep( const Mesh& mesh, const Faces<1>& velocity,
                          const PhaseProperties& properties, Scalar cfl,
                          Scalar limit, Faces<4>* flux = nullptr )
{
    const auto w = faceViews( velocity );
    const auto h = mesh.blockCellSizes();
    const bool selective = flux && mesh.maxLevel() > 0;
    Kokkos::Array<View, 3> flow{};
    if ( selective )
    {
        flow = faceViews( *flux );
        for ( int d = 0; d < 3; ++d )
        {
            const auto fd = flow[d];
            const auto wd = w[d];
            Kokkos::parallel_for(
                "vof_subface_speeds", cellRange( mesh, d ),
                KOKKOS_LAMBDA( int b, int i, int j, int k ) {
                    const Scalar u = wd( b, i, j, k, 0 );
                    fd( b, i, j, k, 0 ) = Kokkos::max( u, Scalar( 0 ) );
                    fd( b, i, j, k, 1 ) = Kokkos::max( -u, Scalar( 0 ) );
                    fd( b, i, j, k, 2 ) = 0;
                    fd( b, i, j, k, 3 ) = 0;
                } );
        }
        flux->synchronize();
    }
    Scalar rate = 0;
    Kokkos::parallel_reduce(
        "vof_courant", cellRange( mesh ),
        KOKKOS_LAMBDA( int b, int i, int j, int k, Scalar& maximum ) {
            Scalar sum = 0, incoming = 0;
            for ( int d = 0; d < 3; ++d )
            {
                int hi[3] = { i, j, k };
                ++hi[d];
                sum += Kokkos::max(
                           Kokkos::fabs( w[d]( b, i, j, k, 0 ) ),
                           Kokkos::fabs( w[d]( b, hi[0], hi[1], hi[2], 0 ) ) ) /
                       h( b, d );
                if ( selective )
                    incoming += ( flow[d]( b, i, j, k, 0 ) +
                                  flow[d]( b, hi[0], hi[1], hi[2], 1 ) ) /
                                h( b, d );
            }
            maximum = Kokkos::max( maximum, Kokkos::max( sum, incoming ) );
        },
        Kokkos::Max<Scalar>( rate ) );
    // The finest permitted level may be empty until a thin structure
    // appears. Share the active level in the same reduction as the CFL.
    int finest = selective ? 0 : mesh.maxLevel();
    for ( int b = 0; b < mesh.numLocalBlocks() && finest < mesh.maxLevel();
          ++b )
        finest =
            std::max( finest, int( mesh.globalGrid()->localLeaf( b ).level ) );
    Scalar limits[2] = { rate, static_cast<Scalar>( finest ) };
    MPI_Allreduce( MPI_IN_PLACE, limits, 2, MPI_DOUBLE, MPI_MAX,
                   mesh.globalGrid()->comm() );
    rate = limits[0];
    const Scalar dx = mesh.cellSize( static_cast<int>( limits[1] ), 0 );
    const Scalar nu = std::max( properties.mu_liquid / properties.rho_liquid,
                                properties.mu_gas / properties.rho_gas );
    if ( rate > 0 )
        limit = std::min( limit, cfl / rate );
    if ( nu > 0 )
        limit = std::min( limit, dx * dx / ( 12 * nu ) );
    if ( properties.sigma > 0 )
        limit = std::min(
            limit,
            0.5 *
                std::sqrt( ( properties.rho_gas + properties.rho_liquid ) * dx *
                           dx * dx / ( 2 * physics::pi * properties.sigma ) ) );
    return limit;
}
} // namespace vof
} // namespace heliosk
#endif // end HELIOSK_VOF_ADVECTION_HPP

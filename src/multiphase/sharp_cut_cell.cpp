//---------------------------------------------------------------------------//
/*!
  \file sharp_cut_cell.cpp
  \brief Geometric finite-volume updates of two compressible materials.
*/
#include "multiphase/sharp_cut_cell.hpp"

#include "amr/refinement_indicator.hpp"

namespace heliosk
{
namespace multiphase
{
namespace cut_cell
{
using View = Field::FieldValues;
using Index = Kokkos::Array<int, 3>;
constexpr int dim = static_cast<int>( Dim );
constexpr int n = M::phase_components;

//---------------------------------------------------------------------------//
void initializeVolumes( Field& state, const FlowMesh& mesh )
{
    const auto u = state.view();
    const auto spacing = mesh.blockCellSizes();
    const auto owned = mesh.localGrid()->indexSpace(
        Cabana::Grid::Own(), Cabana::Grid::Cell(), Cabana::Grid::Local() );
    Kokkos::parallel_for(
        "initial_phase_volumes",
        Cabana::Grid::createExecutionPolicy( owned, ExecutionSpace{} ),
        KOKKOS_LAMBDA( int b, int i, int j, int k = 0 ) {
            Vector h;
            for ( int d = 0; d < dim; ++d )
                h[d] = spacing( b, d );
            const Scalar alpha = volumeFraction( u, b, i, j, k, h );
            mesh::component( u, b, i, j, k, C::alpha ) = alpha;
            for ( int c = 0; c < 2 * n; ++c )
                mesh::component( u, b, i, j, k, c ) *=
                    M::fraction( alpha, c >= n );
        } );
}

//---------------------------------------------------------------------------//
//! Direct normal extension in a bounded band. Each thread writes one stencil
//! cell and reads only real same-phase subcells. Coordinate rays guarantee
//! the donors of axis-aligned high-order stencils even at a normal tie.
void extendStencils( const Field& state, Field& stencil, const FlowMesh& mesh,
                     const sharp::DistanceBand& band,
                     const ExecutionSpace& exec )
{
    const auto u = state.view(), q = stencil.view();
    const auto inv = mesh.blockInvCellSizes();
    constexpr int width = ReconstructorType::requiredNumGhost() + 1;
    band.forEach(
        "same_material_extension", exec,
        KOKKOS_LAMBDA( int b, int i, int j, int k = 0 ) {
            const Scalar alpha = mesh::component( u, b, i, j, k, C::alpha );
            for ( int phase = 0; phase < 2; ++phase )
            {
                Index donor{ i, j, k };
                Scalar a = M::fraction( alpha, phase );
                if ( a == 0 )
                {
                    Vector normal;
                    Scalar largest = 0;
                    for ( int d = 0; d < dim; ++d )
                    {
                        const int x = d == 0, y = d == 1, z = d == 2;
                        normal[d] = ( phase == 0 ? 1 : -1 ) * inv( b, d ) *
                                    inv( b, d ) *
                                    ( mesh::component( u, b, i + x, j + y,
                                                       k + z, C::phi ) -
                                      mesh::component( u, b, i - x, j - y,
                                                       k - z, C::phi ) );
                        largest =
                            Kokkos::max( largest, Kokkos::abs( normal[d] ) );
                    }
                    for ( int s = 1; s <= width && a == 0; ++s )
                    {
                        if ( largest > 0 )
                        {
                            Index p{ i, j, k };
                            for ( int d = 0; d < dim; ++d )
                                p[d] += static_cast<int>( Kokkos::round(
                                    s * ( normal[d] / largest ) ) );
                            a = M::fraction( mesh::component( u, b, p[0], p[1],
                                                              p[2], C::alpha ),
                                             phase );
                            if ( a > 0 )
                            {
                                donor = p;
                                break;
                            }
                        }
                        for ( int d = 0; d < dim; ++d )
                            for ( int sign = -1; sign <= 1; sign += 2 )
                            {
                                Index p{ i, j, k };
                                p[d] += s * sign;
                                const Scalar v = M::fraction(
                                    mesh::component( u, b, p[0], p[1], p[2],
                                                     C::alpha ),
                                    phase );
                                if ( v > a )
                                {
                                    donor = p;
                                    a = v;
                                }
                            }
                    }
                }
                for ( int m = 0; m < n; ++m )
                {
                    const int c = phase * n + m;
                    mesh::component( q, b, i, j, k, c ) =
                        a > 0 ? mesh::component( u, b, donor[0], donor[1],
                                                 donor[2], c ) /
                                    a
                              : 0;
                }
            }
        } );
}

//---------------------------------------------------------------------------//
//! Find the physical one-sided trace at a cut or a swept neighbour. A pure
//! cell can become cut during the step, including a grid-aligned contact.
//! Search the immediate real subcells independently from hydro extension.
KOKKOS_INLINE_FUNCTION bool
physicalTrace( const View& u, int b, int i, int j, int k, int phase,
               const Vector& normal, const Vector& h,
               const M::Material& material, Scalar* w )
{
    Index p{ i, j, k };
    Scalar a = M::fraction( mesh::component( u, b, i, j, k, C::alpha ), phase );
    if ( a == 0 )
    {
        Scalar weight = 0;
        for ( int z = dim == 3 ? -1 : 0; z <= ( dim == 3 ? 1 : 0 ); ++z )
            for ( int y = -1; y <= 1; ++y )
                for ( int x = -1; x <= 1; ++x )
                {
                    const Scalar v = M::fraction(
                        mesh::component( u, b, i + x, j + y, k + z, C::alpha ),
                        phase );
                    if ( v <= 0 )
                        continue;
                    Scalar dot = x * normal[0] + y * normal[1];
                    if constexpr ( dim == 3 )
                        dot += z * normal[2];
                    const Scalar score = ( 2 + ( phase ? dot : -dot ) ) /
                                         ( x * x + y * y + z * z );
                    if ( score > weight )
                    {
                        weight = score;
                        p = { i + x, j + y, k + z };
                        a = v;
                    }
                }
        // The two upwind differences also need a speed in the outer
        // part of the distance band. Keep following the physical normal
        // there, still sampling only nonempty material subcells.
        if ( a == 0 )
        {
            Vector ray;
            Scalar longest = 0;
            for ( int d = 0; d < dim; ++d )
            {
                ray[d] = ( phase ? normal[d] : -normal[d] ) / h[d];
                longest = Kokkos::max( longest, Kokkos::abs( ray[d] ) );
            }
            for ( int s = 2; s <= 3 && a == 0; ++s )
            {
                p = { i, j, k };
                for ( int d = 0; d < dim; ++d )
                    p[d] += static_cast<int>(
                        Kokkos::round( s * ray[d] / longest ) );
                a = M::fraction(
                    mesh::component( u, b, p[0], p[1], p[2], C::alpha ),
                    phase );
            }
            if ( a == 0 )
                return false;
        }
    }
    Scalar q[n];
    for ( int c = 0; c < n; ++c )
        q[c] = mesh::component( u, b, p[0], p[1], p[2], c + phase * n ) / a;
    M::phasePrimitive( q, w, material );
    return true;
}

//! Signed distance is transported by the acoustic normal speed, with
//! impedance-weighted tangential speed. Its gradient points into the liquid.
void advanceInterface( int stage, const View& base, const View& u,
                       const View& proposed, const View& trial,
                       const FlowMesh& mesh, const M::Params& params,
                       const sharp::DistanceBand& band, TimeStep dt,
                       const ExecutionSpace& exec )
{
    const auto spacing = mesh.blockCellSizes();
    const Scalar weight = stage == 1 ? 1 : stage == 2 ? 0.25 : 2. / 3.;
    band.forEach(
        "acoustic_material_interface", exec,
        KOKKOS_LAMBDA( int b, int i, int j, int k = 0 ) {
            const Scalar alpha = mesh::component( u, b, i, j, k, C::alpha );
            const Scalar phi = mesh::component( u, b, i, j, k, C::phi );
            const int offset = alpha >= 0.5 ? 0 : n;
            const Scalar rho = mesh::component( u, b, i, j, k, offset );
            Vector velocity, h;
            Scalar diameter = 0, pressure = 0;
            for ( int d = 0; d < dim; ++d )
            {
                velocity[d] =
                    mesh::component( u, b, i, j, k, offset + 1 + d ) / rho;
                h[d] = spacing( b, d );
                diameter += h[d];
            }
            const bool cut = alpha > 0 && alpha < 1;
            if ( cut || Kokkos::abs( phi ) <= 2 * diameter )
            {
                Vector normal{};
                if ( cut )
                    volumeFraction( u, b, i, j, k, h, normal.data() );
                Scalar norm2 = 0;
                for ( int d = 0; d < dim; ++d )
                    norm2 += normal[d] * normal[d];
                if ( norm2 == 0 )
                {
                    for ( int d = 0; d < dim; ++d )
                    {
                        const int x = d == 0, y = d == 1, z = d == 2;
                        normal[d] = ( mesh::component( u, b, i - x, j - y,
                                                       k - z, C::phi ) -
                                      mesh::component( u, b, i + x, j + y,
                                                       k + z, C::phi ) ) /
                                    h[d];
                        norm2 += normal[d] * normal[d];
                    }
                    if ( norm2 > 0 )
                        for ( int d = 0; d < dim; ++d )
                            normal[d] /= Kokkos::sqrt( norm2 );
                }
                Scalar left[n], right[n];
                if ( norm2 > 0 &&
                     physicalTrace( u, b, i, j, k, 0, normal, h, params.liquid,
                                    left ) &&
                     physicalTrace( u, b, i, j, k, 1, normal, h, params.gas,
                                    right ) )
                {
                    const auto contact =
                        acousticContact( left, right, normal, params );
                    pressure = contact.pressure;
                    velocity = contact.velocity;
                }
            }
            Scalar rate = 0;
            for ( int d = 0; d < dim; ++d )
                rate -= velocity[d] * sharp::upwindDerivative(
                                          u, b, i, j, d, velocity[d], h[d], k );
            const Scalar initial = mesh::component( base, b, i, j, k, C::phi );
            mesh::component( proposed, b, i, j, k, C::phi ) =
                initial + weight * ( ( phi - initial ) + Scalar( dt ) * rate );
            mesh::component( proposed, b, i, j, k, C::alpha ) = alpha;
            mesh::component( trial, b, i, j, k, C::phi ) = pressure;
        } );
}

//---------------------------------------------------------------------------//
//! One calculation per vertex. Adjacent cells share both the triangulation
//! and all three signed distances used in the swept face integrals.
void sampleVertices( const View& base, const View& current,
                     const View& proposed, const View& trial,
                     const FlowMesh& mesh, const ExecutionSpace& exec )
{
    const auto owned = mesh.localGrid()->indexSpace(
        Cabana::Grid::Own(), Cabana::Grid::Cell(), Cabana::Grid::Local() );
    auto hi = owned.max();
    for ( int d = 0; d < dim; ++d )
        ++hi[1 + d];
    using Nodes = Kokkos::MDRangePolicy<ExecutionSpace, Kokkos::Rank<Dim + 1>,
                                        Kokkos::IndexType<long>>;
    Kokkos::parallel_for(
        "material_vertex_distances", Nodes( exec, owned.min(), hi ),
        KOKKOS_LAMBDA( int b, int i, int j, int k = 0 ) {
            mesh::component( trial, b, i, j, k, 0 ) =
                vertexDistance( base, b, i, j, k );
            mesh::component( trial, b, i, j, k, 1 ) =
                vertexDistance( current, b, i, j, k );
            mesh::component( trial, b, i, j, k, 2 ) =
                vertexDistance( proposed, b, i, j, k );
        } );
    const auto spacing = mesh.blockCellSizes();
    Kokkos::parallel_for(
        "material_volume_fraction",
        Cabana::Grid::createExecutionPolicy( owned, exec ),
        KOKKOS_LAMBDA( int b, int i, int j, int k = 0 ) {
            Vector h;
            for ( int d = 0; d < dim; ++d )
                h[d] = spacing( b, d );
            Scalar phi[1 << dim];
            for ( int m = 0; m < ( 1 << dim ); ++m )
                phi[m] = mesh::component( trial, b, i + ( m & 1 ),
                                          j + ( ( m >> 1 ) & 1 ),
                                          k + ( m >> 2 ), 2 );
            mesh::component( trial, b, i, j, k, C::alpha ) = fraction( phi, h );
        } );
}

//! Select the EOS outside the device loop. Only faces with a nonzero
//! aperture evaluate an Euler stencil of the corresponding material.
template <int Dir, class EOS>
void materialFluxes( int stage, int phase, const Field& stencil,
                     const Field& trial, Faces& faces, const FlowMesh& mesh,
                     const typename EOS::Params& material, TimeStep dt,
                     const ExecutionSpace& exec )
{
    const auto owned = mesh.localGrid()->indexSpace(
        Cabana::Grid::Own(), Cabana::Grid::Face<Dir>(), Cabana::Grid::Local() );
    const auto cells = stencil.view(), f = faces.flux<Dir>().view();
    const auto vertices = trial.view();
    const auto counts = faces.limitCounts();
    const auto inverse = mesh.blockInvCellSizes();
    const auto physical = mesh.physicalBoundaryMasks();
    const auto ng = mesh.haloWidth();
    auto policy = Cabana::Grid::createExecutionPolicy( owned, exec );
    const auto phase_view = []( const auto& view, int phase )
    {
        Kokkos::pair<int, int> range{ phase * n, ( phase + 1 ) * n };
        if constexpr ( dim == 2 )
            return Kokkos::subview( view, Kokkos::ALL, Kokkos::ALL, Kokkos::ALL,
                                    range );
        else
            return Kokkos::subview( view, Kokkos::ALL, Kokkos::ALL, Kokkos::ALL,
                                    Kokkos::ALL, range );
    };
    const auto u = phase_view( cells, phase ), g = phase_view( f, phase );
    Kokkos::parallel_for(
        "phase_aperture_flux", policy,
        KOKKOS_LAMBDA( int b, int i, int j, int k = 0 ) {
            auto& beta = mesh::component( f, b, i, j, k, C::alpha );
            auto& limited = mesh::component( f, b, i, j, k, C::phi );
            if ( phase == 0 )
            {
                beta = sweptAperture<Dir>( vertices, b, i, j, k, stage,
                                           1 / inverse( b, Dir ) );
                limited = 1;
            }
            const Scalar theta =
                apertureFlux<Dir, ReconstructorType, model::EulerModel<EOS>>(
                    u, g, material, counts, inverse, dt, physical, ng, b, i, j,
                    k, M::fraction( beta, phase ) );
            limited = Kokkos::min( limited, theta );
            if ( phase == 1 )
            {
                if ( limited < 1 )
                    Kokkos::atomic_add( &counts( 1 ), 1ULL );
                if ( limited < 0 )
                    Kokkos::atomic_add( &counts( 2 ), 1ULL );
            }
        } );
}

template <int Dir>
void phaseFluxes( int stage, const Field& stencil, const Field& trial,
                  Faces& faces, const FlowMesh& mesh, const M::Params& params,
                  TimeStep dt, const ExecutionSpace& exec )
{
    for ( int phase = 0; phase < 2; ++phase )
    {
        const auto& m = params.phase( phase );
        if ( m.law == M::EOSType::Law::Feos )
            materialFluxes<Dir, model::eos::Feos>(
                stage, phase, stencil, trial, faces, mesh, m.table, dt, exec );
        else
            materialFluxes<Dir, model::eos::StiffenedGas>(
                stage, phase, stencil, trial, faces, mesh, m, dt, exec );
    }
}

//---------------------------------------------------------------------------//
//! Integrate pressure traction from the closed-surface identity. The
//! pressure work uses exactly the swept liquid volume in the RK stage.
//! These two contributions have opposite signs on the material subcells.
void fluxBalance( int stage, const View& base, const View& current,
                  const View& trial, const Faces& faces, const FlowMesh& mesh,
                  TimeStep dt, const ExecutionSpace& exec )
{
    const auto owned = mesh.localGrid()->indexSpace(
        Cabana::Grid::Own(), Cabana::Grid::Cell(), Cabana::Grid::Local() );
    const auto inverse = mesh.blockInvCellSizes();
    const auto levels = mesh.blockLevels();
    const Scalar w = stage == 1 ? 1 : stage == 2 ? 0.25 : 2. / 3.;
    Kokkos::Array<View, Dim> f;
    f[0] = faces.flux<0>().view();
    f[1] = faces.flux<1>().view();
#if HELIOSK_DIM == 3
    f[2] = faces.flux<2>().view();
#endif
    Kokkos::parallel_for(
        "two_material_flux_balance",
        Cabana::Grid::createExecutionPolicy( owned, exec ),
        KOKKOS_LAMBDA( int b, int i, int j, int k = 0 ) {
            const Scalar p = mesh::component( trial, b, i, j, k, C::phi );
            const Scalar before = mesh::component( base, b, i, j, k, C::alpha );
            const Scalar now = mesh::component( current, b, i, j, k, C::alpha );
            const Scalar after = mesh::component( trial, b, i, j, k, C::alpha );
            Scalar change[2 * n]{};
            for ( int d = 0; d < dim; ++d )
            {
                const auto diff = [&]( int c )
                {
                    return mesh::component( f[d], b, i + ( d == 0 ),
                                            j + ( d == 1 ), k + ( d == 2 ),
                                            c ) -
                           mesh::component( f[d], b, i, j, k, c );
                };
                const Scalar scale = w * Scalar( dt ) * inverse( b, d );
                const Scalar impulse = scale * p * diff( C::alpha );
                for ( int c = 0; c < 2 * n; ++c )
                    change[c] -= scale * diff( c );
                change[C::rhou + d] += impulse;
                change[C::gas + C::rhou + d] -= impulse;
            }
            const Scalar work =
                p * ( ( after - before ) - w * ( now - before ) );
            change[C::E] -= work;
            change[C::gas + C::E] += work;
            for ( int c = 0; c < 2 * n; ++c )
            {
                const Scalar q0 = mesh::component( base, b, i, j, k, c );
                const Scalar q = mesh::component( current, b, i, j, k, c );
                mesh::component( trial, b, i, j, k, c ) =
                    q0 + w * ( q - q0 ) + change[c];
            }
            // The new distance is in stencil. Mark the level of these
            // integrals to exclude coarse or fine halos from redistribution.
            mesh::component( trial, b, i, j, k, C::phi ) = levels( b ) + 1;
        } );
}

//---------------------------------------------------------------------------//
//! Ternary ordering: directions -4 .. 4 (2D), -13 .. 13 (3D). Opposite
//! directions have opposite indices, including across block and rank edges.
constexpr int directions = dim == 3 ? 13 : 4;

KOKKOS_INLINE_FUNCTION Index neighbor( int i, int j, int k, int direction )
{
    const int key = direction + 13;
    return { i + key % 3 - 1, j + key / 3 % 3 - 1, k + key / 9 - 1 };
}

//! Inverse squared distance in cell units, identical at both ends of a pair.
KOKKOS_INLINE_FUNCTION Scalar inverseDistanceSquared( int direction )
{
    const auto p = neighbor( 0, 0, 0, direction );
    const int distance2 = p[0] * p[0] + p[1] * p[1] + p[2] * p[2];
    return 1. / distance2;
}

//! Weighted state redistribution with overlapping pairs. A diagonal cut can
//! expose two full faces even at half volume. Target one full cell and split
//! the neighborhood along the positive differences of material volume.
//! Each pair (j,i) uses fraction p_ji of the retained state of j and
//! p_ji (1-a_j) / max(1,sum_k p_ki) of donor i. These shares partition
//! both integrals, including the residual of a disappearing subcell.
void redistribute( Field& trial, Field& stencil, Field& destination,
                   const FlowMesh& mesh, const M::Params& params,
                   const ExecutionSpace& exec, int* rejected, int stage )
{
    // The Euler stencils are dead now. Keep the new signed distance, reuse
    // the other components for the two sets of neighborhood weights.
    const auto q = trial.view(), r = stencil.view(), out = destination.view();
    const auto owned = mesh.localGrid()->indexSpace(
        Cabana::Grid::Own(), Cabana::Grid::Cell(), Cabana::Grid::Local() );
    const auto physical = mesh.physicalBoundaryMasks();
    const auto levels = mesh.blockLevels();
    auto lo = owned.min(), hi = owned.max();
    for ( int d = 0; d < dim; ++d )
    {
        --lo[d + 1];
        ++hi[d + 1];
    }
    const auto lower = owned.min(), upper = owned.max();
    const auto same_level = KOKKOS_LAMBDA( int b, const Index& p )
    {
        for ( int d = 0; d < dim; ++d )
            if ( ( p[d] < lower[d + 1] && physical( b, 2 * d ) ) ||
                 ( p[d] >= upper[d + 1] && physical( b, 2 * d + 1 ) ) )
                return false;
        return mesh::component( q, b, p[0], p[1], p[2], C::phi ) ==
               levels( b ) + 1;
    };

    // Recompute the weights in the inner halo so the overlap count needs no
    // scatter, atomics or cross-rank accumulation. Interface blocks are
    // protected from coarsening. Never use a prolongated cell as a partner.
    trial.fillGhosts( 2, exec );
    using Band = Kokkos::MDRangePolicy<ExecutionSpace, Kokkos::Rank<Dim + 1>,
                                       Kokkos::IndexType<long>>;
    Kokkos::parallel_for(
        "small_subcell_neighborhood", Band( exec, lo, hi ),
        KOKKOS_LAMBDA( int b, int i, int j, int k = 0 ) {
            for ( int phase = 0; phase < 2; ++phase )
            {
                auto& sum = mesh::component( r, b, i, j, k, phase );
                sum = 0;
                if ( !same_level( b, { i, j, k } ) )
                    continue;
                const Scalar a = M::fraction(
                    mesh::component( q, b, i, j, k, C::alpha ), phase );
                if ( a >= 1 )
                    continue;
                if ( a == 0 )
                {
                    bool empty = true;
                    for ( int c = 0; c < n; ++c )
                        empty &= mesh::component( q, b, i, j, k,
                                                  phase * n + c ) == 0;
                    if ( empty )
                        continue;
                }
                Scalar available = 0;
                for ( int d = -directions; d <= directions; ++d )
                {
                    const auto p = neighbor( i, j, k, d );
                    if ( !d || !same_level( b, p ) )
                        continue;
                    const Scalar v = M::fraction(
                        mesh::component( q, b, p[0], p[1], p[2], C::alpha ),
                        phase );
                    const Scalar weight = inverseDistanceSquared( d );
                    available += weight * v;
                    sum += weight * Kokkos::max( 0., v - a );
                }
                // At a local maximum (e.g. a thin sheet), use all occupied
                // neighbors, weighted by their available material volume.
                mesh::component( r, b, i, j, k, phase + 6 ) = sum > 0 ? a : 0;
                if ( sum == 0 )
                    sum = available;
            }
        } );

    const auto cells = Cabana::Grid::createExecutionPolicy( owned, exec );
    Kokkos::parallel_for(
        "overlapping_subcell_weights", cells,
        KOKKOS_LAMBDA( int b, int i, int j, int k = 0 ) {
            const Scalar alpha = mesh::component( q, b, i, j, k, C::alpha );
            for ( int phase = 0; phase < 2; ++phase )
            {
                const Scalar a = M::fraction( alpha, phase );
                Scalar count = 0, retained = 0;
                if ( a > 0 )
                    for ( int d = -directions; d <= directions; ++d )
                    {
                        if ( !d )
                            continue;
                        const auto p = neighbor( i, j, k, d );
                        const Scalar sum =
                            mesh::component( r, b, p[0], p[1], p[2], phase );
                        if ( sum == 0 )
                            continue;
                        const Scalar rise =
                            a - mesh::component( r, b, p[0], p[1], p[2],
                                                 phase + 6 );
                        if ( rise <= 0 )
                            continue;
                        const Scalar weight =
                            rise * inverseDistanceSquared( d ) / sum;
                        const Scalar v = M::fraction(
                            mesh::component( q, b, p[0], p[1], p[2], C::alpha ),
                            phase );
                        count += weight;
                        retained += weight * v;
                    }
                // Sum retained fractions directly to keep tiny slivers.
                const Scalar norm = Kokkos::max( 1., count );
                mesh::component( r, b, i, j, k, phase + 2 ) =
                    count > 0 ? 1 / norm : 0;
                mesh::component( r, b, i, j, k, phase + 4 ) =
                    ( retained + ( norm - count ) ) / norm;
            }
        } );
    stencil.fillGhosts( 1, exec );
    Kokkos::parallel_for(
        "redistribute_subcell_integrals", cells,
        KOKKOS_LAMBDA( int b, int i, int j, int k = 0 ) {
            Scalar state[M::ncons()];
            state[C::phi] = mesh::component( r, b, i, j, k, C::phi );
            state[C::alpha] = mesh::component( q, b, i, j, k, C::alpha );
            for ( int phase = 0; phase < 2; ++phase )
            {
                const Scalar a = M::fraction( state[C::alpha], phase );
                const Scalar sum = mesh::component( r, b, i, j, k, phase );
                const Scalar share =
                    mesh::component( r, b, i, j, k, phase + 2 );
                const Scalar own = mesh::component( r, b, i, j, k, phase + 4 );
                for ( int c = phase * n; c < ( phase + 1 ) * n; ++c )
                    state[c] =
                        sum > 0 ? 0 : own * mesh::component( q, b, i, j, k, c );
                if ( a <= 0 || ( sum == 0 && share == 0 ) )
                    continue;
                for ( int d = -directions; d <= directions; ++d )
                {
                    const auto p = neighbor( i, j, k, d );
                    if ( !d || !same_level( b, p ) )
                        continue;
                    const Scalar v = M::fraction(
                        mesh::component( q, b, p[0], p[1], p[2], C::alpha ),
                        phase );
                    // Cancel the common p_ji before forming a pair mean.
                    // Neither subcell volume appears in a denominator alone.
                    const auto gather =
                        [&]( Scalar w, Scalar other, Scalar fraction )
                    {
                        const Scalar portion = a * w / ( a * w + v * other );
                        for ( int c = phase * n; c < ( phase + 1 ) * n; ++c )
                            state[c] +=
                                fraction * portion *
                                ( w * mesh::component( q, b, i, j, k, c ) +
                                  other * mesh::component( q, b, p[0], p[1],
                                                           p[2], c ) );
                    };
                    const Scalar weight = inverseDistanceSquared( d );
                    if ( sum > 0 )
                    {
                        const Scalar rise =
                            v - mesh::component( r, b, i, j, k, phase + 6 );
                        if ( rise > 0 )
                            gather( own,
                                    ( 1 - a ) * mesh::component( r, b, p[0],
                                                                 p[1], p[2],
                                                                 phase + 2 ),
                                    rise * weight / sum );
                    }
                    const Scalar adjacent =
                        mesh::component( r, b, p[0], p[1], p[2], phase );
                    if ( share > 0 && adjacent > 0 )
                    {
                        const Scalar rise =
                            a - mesh::component( r, b, p[0], p[1], p[2],
                                                 phase + 6 );
                        if ( rise > 0 )
                            gather( ( 1 - v ) * share,
                                    mesh::component( r, b, p[0], p[1], p[2],
                                                     phase + 4 ),
                                    rise * weight / adjacent );
                    }
                }
            }
            for ( int c = 0; c < M::ncons(); ++c )
                mesh::component( out, b, i, j, k, c ) = state[c];
            if ( rejected && !hydro::isAdmissibleState<M>( state, params ) )
                Kokkos::atomic_min( rejected, stage );
        } );
}

//---------------------------------------------------------------------------//
void advanceStage( int stage, Field& initial, Field& intermediate, Field& trial,
                   Field& stencil, Faces& faces, const FlowMesh& mesh,
                   const sharp::DistanceBand& band, const M::Params& params,
                   const boundary::DomainBoundary<M, Dim>& boundaries,
                   TimeStep dt, const ExecutionSpace& exec, int* rejected )
{
    const auto& current = stage == 1 ? initial : intermediate;
    if ( stage == 1 )
        band.locate( current, mesh, exec );
    // Outside the moving band the cell is pure, so its physical vector is
    // already intensive, and the far-field distance stays fixed.
    const auto u = current.view(), q = stencil.view(), t = trial.view();
    const auto owned = mesh.localGrid()->indexSpace(
        Cabana::Grid::Own(), Cabana::Grid::Cell(), Cabana::Grid::Local() );
    Kokkos::parallel_for(
        "pure_material_vectors",
        Cabana::Grid::createExecutionPolicy( owned, exec ),
        KOKKOS_LAMBDA( int b, int i, int j, int k = 0 ) {
            for ( int c = 0; c < M::ncons(); ++c )
                mesh::component( q, b, i, j, k, c ) =
                    mesh::component( u, b, i, j, k, c );
            mesh::component( t, b, i, j, k, C::phi ) = 0;
        } );
    extendStencils( current, stencil, mesh, band, exec );
    advanceInterface( stage, initial.view(), u, q, t, mesh, params, band, dt,
                      exec );
    stencil.fillGhosts(
        amr::AdmissibleProlongation<M>{ params },
        [&]( int level )
        {
            boundaries.fillPhysicalBoundaries( mesh, stencil, params, level,
                                               exec );
        },
        {}, exec );
    sampleVertices( initial.view(), current.view(), stencil.view(),
                    trial.view(), mesh, exec );
    phaseFluxes<0>( stage, stencil, trial, faces, mesh, params, dt, exec );
    phaseFluxes<1>( stage, stencil, trial, faces, mesh, params, dt, exec );
#if HELIOSK_DIM == 3
    phaseFluxes<2>( stage, stencil, trial, faces, mesh, params, dt, exec );
#endif
    faces.synchronize( exec );
    fluxBalance( stage, initial.view(), current.view(), trial.view(), faces,
                 mesh, dt, exec );
    redistribute( trial, stencil, stage == 3 ? initial : intermediate, mesh,
                  params, exec, rejected, stage );
}

} // namespace cut_cell
} // namespace multiphase
} // namespace heliosk

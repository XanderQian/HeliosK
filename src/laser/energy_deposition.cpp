#include "laser/energy_deposition.hpp"
#include "hydro/positivity.hpp"

#include "laser/optics.hpp"
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <stdexcept>

/*! \file energy_deposition.cpp
    \brief Distributed parabolic rays and conservative single-temperature
   heating. */
namespace heliosk
{
namespace laser
{
namespace ray_tracing
{
struct TraceRay
{
    Rays<MemorySpace> rays;
    LeafGeometry<MemorySpace> geometry;
    PlasmaField<MemorySpace> plasma;
    DiagnosticView deposition;
    Kokkos::View<Scalar*, MemorySpace> terminal_power;
    Kokkos::View<int*, MemorySpace> destination;
    Kokkos::View<Scalar***, MemorySpace> paths;
    Kokkos::View<int*, MemorySpace> path_count;
    int rank;
    int steps_per_launch;
    int max_steps;
    Scalar nudge;
    Scalar cutoff;
    Scalar te_floor;
    Scalar log_floor;
    CoulombLog log_model;
    MetalOptics metal_optics;

    KOKKOS_INLINE_FUNCTION Scalar cellVolume( int leaf, int j ) const
    {
        Scalar volume = geometry.dx( leaf, 0 ) * geometry.dx( leaf, 1 );
        if constexpr ( Dim == 3 )
            volume *= geometry.dx( leaf, 2 );
        else if ( geometry.axisymmetric )
            volume *= 2 * physics::pi *
                      ( geometry.low( leaf, 1 ) +
                        ( j + 0.5 ) * geometry.dx( leaf, 1 ) );
        return volume;
    }

    KOKKOS_INLINE_FUNCTION void sample( int leaf, const Scalar* x, int* cell,
                                        int& n, Scalar& ne, Scalar& te,
                                        Scalar& z, Scalar* grad_ne,
                                        Scalar* grad_te ) const
    {
        const int b = geometry.address( leaf, Dim + 2 );
        int ijk[3] = { 0, 0, 0 };
        for ( std::size_t d = 0; d < Dim; ++d )
        {
            int c = static_cast<int>( Kokkos::floor(
                ( x[d] - geometry.low( leaf, d ) ) / geometry.dx( leaf, d ) ) );
            c = c < 0 ? 0
                      : ( c >= geometry.block_cells[d]
                              ? geometry.block_cells[d] - 1
                              : c );
            cell[d] = c;
            ijk[d] = c + plasma.ng;
        }
        n = plasma.index( ijk[0], ijk[1], ijk[2] );
        ne = plasma.values( b, n, 0 );
        te = plasma.values( b, n, 1 );
        z = plasma.values( b, n, 2 );
        for ( std::size_t d = 0; d < Dim; ++d )
        {
            grad_ne[d] = plasma.values( b, n, 3 + d );
            grad_te[d] = plasma.values( b, n, 3 + Dim + d );
            const Scalar delta = x[d] - geometry.low( leaf, d ) -
                                 ( cell[d] + 0.5 ) * geometry.dx( leaf, d );
            ne += grad_ne[d] * delta;
            te += grad_te[d] * delta;
        }
        ne = Kokkos::fmax( ne, 0.0 );
        te = Kokkos::fmax( te, te_floor );
    }

    KOKKOS_INLINE_FUNCTION void operator()( int r ) const
    {
        auto ray = rays.getTuple( r );
        Scalar x[Dim], v[Dim];
        for ( std::size_t d = 0; d < Dim; ++d )
        {
            x[d] = Cabana::get<Position>( ray, d );
            v[d] = Cabana::get<Velocity>( ray, d );
        }
        Scalar power = Cabana::get<Power>( ray );
        const Scalar nc = Cabana::get<CriticalDensity>( ray );
        int leaf = Cabana::get<Leaf>( ray );
        int pending = Cabana::get<EntryFace>( ray );
        Scalar ne_previous = Cabana::get<PreviousDensity>( ray );
        int status = Active;
        int total_steps = Cabana::get<Steps>( ray );
        const int path_slot = Cabana::get<Id>( ray );
        const bool record = paths.extent( 0 ) > 0 && path_slot < 64;
        int recorded = 0;
        for ( int step = 0; step < steps_per_launch; ++step )
        {
            if ( record && recorded < static_cast<int>( paths.extent( 1 ) ) )
            {
                for ( std::size_t d = 0; d < Dim; ++d )
                    paths( path_slot, recorded, d ) = x[d];
                ++recorded;
            }
            if ( ++total_steps > max_steps )
            {
                status = Failed;
                break;
            }
            if ( leaf < 0 )
            {
                status = Exited;
                break;
            }
            if ( geometry.address( leaf, Dim + 1 ) != rank )
            {
                status = NeedMigrate;
                break;
            }
            int cell[Dim], n;
            Scalar ne, te, z, gn[Dim], gt[Dim];
            sample( leaf, x, cell, n, ne, te, z, gn, gt );
            if ( metal_optics.enabled &&
                 plasma.liquid( geometry.address( leaf, Dim + 2 ), n, 0 ) >=
                     0.5 )
            {
                const int b = geometry.address( leaf, Dim + 2 );
                Scalar normal2 = 0.0, velocity2 = 0.0, dot = 0.0;
                int owned = cell[0], stride = geometry.block_cells[0];
                const Scalar volume = cellVolume( leaf, cell[1] );
                for ( std::size_t d = 0; d < Dim; ++d )
                {
                    const Scalar normal = -plasma.liquid( b, n, 1 + d );
                    normal2 += normal * normal;
                    velocity2 += v[d] * v[d];
                    dot += normal * v[d];
                    if ( d > 0 )
                    {
                        owned += stride * cell[d];
                        stride *= geometry.block_cells[d];
                    }
                }
                const Scalar cosine =
                    normal2 > 0.0 && velocity2 > 0.0
                        ? Kokkos::abs( dot ) /
                              Kokkos::sqrt( normal2 * velocity2 )
                        : 1.0;
                const Scalar reflectance =
                    metalReflectance( cosine, metal_optics.refractive_index,
                                      metal_optics.extinction_coefficient );
                Kokkos::atomic_add( &deposition( b, owned, 0 ),
                                    power * ( 1.0 - reflectance ) / volume );
                power *= reflectance;
                // Opaque, isolated convex target: reflected light leaves the
                // incident-ray calculation. It is counted as escaped power.
                // The unresolved skin deposits its heat in this surface cell;
                // no radiation residence energy is assigned to a zero-length
                // interface crossing. Secondary reflections are not modeled.
                status = Exited;
                break;
            }
            if ( pending >= 0 )
            {
                const int axis = pending / 2;
                if ( !snell( v[axis], ne - ne_previous, ne, nc ) )
                {
                    const Scalar sign = pending % 2 == 1 ? 1.0 : -1.0;
                    // Reflection belongs to the *old* medium. Return through
                    // the incoming face without applying a second Snell jump.
                    // Pending faces can also be interior-cell faces.
                    const Scalar face_cell =
                        geometry.low( leaf, axis ) +
                        ( cell[axis] + ( sign < 0.0 ? 1 : 0 ) ) *
                            geometry.dx( leaf, axis );
                    x[axis] =
                        face_cell - sign * nudge * geometry.dx( leaf, axis );
                    leaf = geometry.locate( x );
                    pending = -1;
                    ne_previous = -1.0;
                    continue;
                }
                pending = -1;
            }
            else if ( pending == -2 )
            {
                // A beam whose lens lies inside the domain starts at the
                // local group speed rather than creating superluminal rays.
                if ( ne >= nc )
                {
                    status = Exited;
                    break;
                }
                const Scalar scale = Kokkos::sqrt( 1.0 - ne / nc );
                for ( std::size_t d = 0; d < Dim; ++d )
                    v[d] *= scale;
                pending = -1;
            }
            // Aperture samples may start exactly on an interior face with
            // zero normal velocity. Choose the side selected by acceleration
            // before looking for strictly positive crossing times.
            bool relocate = false;
            for ( std::size_t d = 0; d < Dim; ++d )
            {
                const Scalar lo =
                    geometry.low( leaf, d ) + cell[d] * geometry.dx( leaf, d );
                const Scalar eps = nudge * geometry.dx( leaf, d );
                if ( Kokkos::abs( x[d] - lo ) < 0.1 * eps &&
                     ( v[d] < 0.0 || ( v[d] == 0.0 && gn[d] > 0.0 ) ) )
                {
                    x[d] = lo - eps;
                    if ( v[d] == 0.0 )
                        v[d] = -0.0;
                    pending = 2 * d;
                    if ( geometry.axisymmetric && x[1] < 0 )
                    {
                        x[1] = -x[1];
                        v[1] = -v[1];
                        pending = -1;
                    }
                    ne_previous = ne;
                    leaf = geometry.locate( x );
                    relocate = true;
                    break;
                }
            }
            if ( relocate )
                continue;
            if ( power <= Cabana::get<InitialPower>( ray ) * cutoff )
            {
                status = Absorbed;
                break;
            }
            if ( ne >= nc )
            {
                status = Failed;
                break;
            }
            Scalar transit = 1.0e300;
            int hit = -1;
            for ( std::size_t d = 0; d < Dim; ++d )
            {
                const Scalar a = -physics::light_speed * physics::light_speed *
                                 gn[d] / ( 4.0 * nc );
                for ( int side = 0; side < 2; ++side )
                {
                    const Scalar face =
                        geometry.low( leaf, d ) +
                        ( cell[d] + side ) * geometry.dx( leaf, d );
                    const Scalar t = positiveRoot(
                        a, v[d], x[d] - face, geometry.dx( leaf, d ),
                        1.0e-13 * geometry.dx( leaf, d ) /
                            physics::light_speed );
                    if ( t < transit )
                    {
                        transit = t;
                        hit = 2 * d + side;
                    }
                }
            }
            if ( hit < 0 || !Kokkos::isfinite( transit ) || transit > 1.0e290 )
            {
                status = Failed;
                break;
            }
            const Scalar tau =
                opticalDepth( ne, te, z, nc, Cabana::get<Omega>( ray ), v, gn,
                              gt, transit, te_floor, log_model, log_floor );
            const Scalar lost = power * ( -Kokkos::expm1( -tau ) );
            const int b = geometry.address( leaf, Dim + 2 );
            int owned = cell[0], stride = geometry.block_cells[0];
            const Scalar volume = cellVolume( leaf, cell[1] );
            for ( std::size_t d = 1; d < Dim; ++d )
            {
                owned += stride * cell[d];
                stride *= geometry.block_cells[d];
            }
            Kokkos::atomic_add( &deposition( b, owned, 0 ), lost / volume );
            const Scalar average =
                tau > 1.0e-10 ? lost / tau : power * ( 1.0 - 0.5 * tau );
            Kokkos::atomic_add( &deposition( b, owned, 1 ),
                                average * transit / volume );
            Scalar ne_exit = ne;
            if ( record )
                for ( std::size_t axis = 0; axis < Dim; ++axis )
                {
                    if ( gn[axis] == 0.0 )
                        continue;
                    const Scalar turn = 2.0 * nc * v[axis] /
                                        ( physics::light_speed *
                                          physics::light_speed * gn[axis] );
                    if ( turn > 0.0 && turn < transit &&
                         recorded < static_cast<int>( paths.extent( 1 ) ) )
                    {
                        for ( std::size_t d = 0; d < Dim; ++d )
                            paths( path_slot, recorded, d ) =
                                x[d] + v[d] * turn -
                                physics::light_speed * physics::light_speed *
                                    gn[d] * turn * turn / ( 4.0 * nc );
                        ++recorded;
                    }
                }
            for ( std::size_t d = 0; d < Dim; ++d )
            {
                const Scalar dr = v[d] * transit -
                                  physics::light_speed * physics::light_speed *
                                      gn[d] * transit * transit / ( 4.0 * nc );
                x[d] += dr;
                ne_exit += gn[d] * dr;
                v[d] -= physics::light_speed * physics::light_speed * gn[d] *
                        transit / ( 2.0 * nc );
            }
            power -= lost;
            const int axis = hit / 2;
            const Scalar sign = hit % 2 == 1 ? 1.0 : -1.0;
            for ( std::size_t d = 0; d < Dim; ++d )
            {
                const Scalar lo =
                    geometry.low( leaf, d ) + cell[d] * geometry.dx( leaf, d );
                const Scalar hi = lo + geometry.dx( leaf, d );
                const Scalar eps = nudge * geometry.dx( leaf, d );
                if ( static_cast<int>( d ) == axis )
                    x[d] = ( sign > 0.0 ? hi : lo ) + sign * eps;
                else
                    x[d] = Kokkos::fmin( hi - eps,
                                         Kokkos::fmax( lo + eps, x[d] ) );
            }
            pending = hit;
            // A ray crossing the rotation axis stays in the same plasma.
            if ( geometry.axisymmetric && x[1] < 0 )
            {
                x[1] = -x[1];
                v[1] = -v[1];
                pending = -1;
            }
            leaf = geometry.locate( x );
            ne_previous = Kokkos::fmax( ne_exit, 0.0 );
            if ( leaf < 0 )
            {
                status = Exited;
                break;
            }
            if ( geometry.address( leaf, Dim + 1 ) != rank )
            {
                status = NeedMigrate;
                break;
            }
        }
        if ( record && recorded < static_cast<int>( paths.extent( 1 ) ) )
        {
            for ( std::size_t d = 0; d < Dim; ++d )
                paths( path_slot, recorded, d ) = x[d];
            ++recorded;
        }
        if ( !Kokkos::isfinite( power ) )
            status = Failed;
        if ( status == Exited )
            Kokkos::atomic_add( &terminal_power( 0 ), power );
        if ( status == Absorbed )
            Kokkos::atomic_add( &terminal_power( 1 ), power );
        if ( status == Failed )
            Kokkos::atomic_add( &terminal_power( 2 ), 1.0 );
        destination( r ) = ( status == Active || status == NeedMigrate )
                               ? geometry.address( leaf, Dim + 1 )
                               : -1;
        Cabana::get<Power>( ray ) = power;
        Cabana::get<Leaf>( ray ) = leaf;
        Cabana::get<EntryFace>( ray ) = pending;
        Cabana::get<PreviousDensity>( ray ) = ne_previous;
        Cabana::get<Status>( ray ) = status;
        Cabana::get<Steps>( ray ) = total_steps;
        for ( std::size_t d = 0; d < Dim; ++d )
        {
            Cabana::get<Position>( ray, d ) = x[d];
            Cabana::get<Velocity>( ray, d ) = v[d];
        }
        rays.setTuple( r, ray );
        if ( record )
            path_count( path_slot ) = recorded;
    }
};

struct PositiveDeposition
{
    KOKKOS_INLINE_FUNCTION bool
    operator()( const Scalar* values ) const noexcept
    {
        return Kokkos::isfinite( values[0] ) && values[0] >= 0.0 &&
               Kokkos::isfinite( values[1] ) && values[1] >= 0.0;
    }
};

int cellsPerBlock( const FlowMesh& mesh )
{
    int cells = 1;
    for ( auto n : mesh.blockCells() )
        cells *= n;
    return cells;
}

Kokkos::Array<int, 3> blockShape( const FlowMesh& mesh )
{
    Kokkos::Array<int, 3> shape{ 1, 1, 1 };
    for ( std::size_t d = 0; d < Dim; ++d )
        shape[d] = mesh.blockCells()[d];
    return shape;
}

Scalar heatingRatio( const ConservedField& state, const FlowMesh& mesh,
                     const DiagnosticView& power, Scalar dt )
{
    const auto u = state.view();
    const auto shape = blockShape( mesh );
    const int cells = cellsPerBlock( mesh ), ng = mesh.haloWidth();
    Scalar local = 0.0;
    Kokkos::parallel_reduce(
        "laser_source_increment",
        Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace>(
            0, mesh.numLocalBlocks() * cells ),
        KOKKOS_LAMBDA( int index, Scalar& maximum ) {
            const int b = index / cells, n = index % cells;
            const int i = n % shape[0] + ng,
                      j = ( n / shape[0] ) % shape[1] + ng;
            const int k = Dim == 3 ? n / ( shape[0] * shape[1] ) + ng : 0;
            const Scalar rho = mesh::component(
                u, b, i, j, k, ModelType::ConservedIndex::rho );
            Scalar internal =
                mesh::component( u, b, i, j, k, ModelType::ConservedIndex::E );
            if ( rho > 0.0 )
                for ( std::size_t d = 0; d < Dim; ++d )
                {
                    const Scalar m = mesh::component(
                        u, b, i, j, k, ModelType::ConservedIndex::rhou + d );
                    internal -= 0.5 * m * m / rho;
                }
            maximum =
                Kokkos::fmax( maximum, power( b, n, 0 ) * dt /
                                           Kokkos::fmax( internal, 1.0e-200 ) );
        },
        Kokkos::Max<Scalar>( local ) );
    Scalar global;
    MPI_Allreduce( &local, &global, 1, MPI_DOUBLE, MPI_MAX,
                   mesh.globalGrid()->comm() );
    return global;
}
} // namespace ray_tracing

EnergyDeposition::EnergyDeposition( const LaserConfig& config )
    : _config( config )
{
    if ( _config.metal_optics.enabled )
    {
#if !defined( HELIOSK_MODEL_TWO_PHASE ) || HELIOSK_DIM != 2
        throw std::invalid_argument(
            "metal surface optics requires the 2D two_phase model" );
#endif
        const auto& m = _config.metal_optics;
        if ( !( std::isfinite( m.refractive_index ) &&
                m.refractive_index > 0.0 &&
                std::isfinite( m.extinction_coefficient ) &&
                m.extinction_coefficient > 0.0 &&
                std::isfinite( m.wavelength ) && m.wavelength > 0.0 ) )
            throw std::invalid_argument( "invalid metal optical constants" );
        for ( const auto& beam : _config.beams )
            if ( std::abs( beam.wavelength / m.wavelength - 1.0 ) > 1.0e-6 )
                throw std::invalid_argument( "metal optical constants must "
                                             "match every beam wavelength" );
    }
}

//---------------------------------------------------------------------------//
Rays<MemorySpace> EnergyDeposition::generate( const FlowMesh& mesh, Scalar time,
                                              Scalar dt )
{
    const int rank = mesh.globalGrid()->commRank();
    std::size_t count = 0;
    int generation_error = 0;
    if ( rank == 0 )
        for ( const auto& beam : _config.beams )
        {
            if ( beam.num_rays < 1 ||
                 static_cast<std::size_t>( beam.num_rays ) > 10000000 - count )
            {
                generation_error = 1;
                count = 0;
                break;
            }
            count += beam.num_rays;
        }
    Rays<Kokkos::HostSpace> host( "laser_incident_rays", count );
    auto pos = Cabana::slice<Position>( host );
    auto vel = Cabana::slice<Velocity>( host );
    auto power = Cabana::slice<Power>( host );
    auto initial = Cabana::slice<InitialPower>( host );
    auto nc = Cabana::slice<CriticalDensity>( host );
    auto omega = Cabana::slice<Omega>( host );
    auto prev = Cabana::slice<PreviousDensity>( host );
    auto leaf = Cabana::slice<Leaf>( host );
    auto face = Cabana::slice<EntryFace>( host );
    auto beam_id = Cabana::slice<BeamId>( host );
    auto status = Cabana::slice<Status>( host );
    auto steps = Cabana::slice<Steps>( host );
    auto ids = Cabana::slice<Id>( host );
    const auto geometry = makeLeafGeometry<Kokkos::HostSpace>( mesh );
    std::size_t offset = 0;
    if ( rank == 0 && !generation_error )
    {
        for ( const auto& beam : _config.beams )
        {
            const auto pulse = std::find_if(
                _config.pulses.begin(), _config.pulses.end(),
                [&]( const Pulse& p ) { return p.id == beam.pulse_id; } );
            const auto incident = incidentRays(
                beam, _config.random_seed, _sample_step, mesh.axisymmetric() );
            if ( pulse == _config.pulses.end() || incident.empty() )
            {
                generation_error = 1;
                break;
            }
            const Scalar total_power = pulse->integral( time, time + dt ) / dt;
            if ( !std::isfinite( total_power ) || total_power < 0 )
            {
                generation_error = 1;
                break;
            }
            _audit.input += total_power;
            for ( const auto& ray : incident )
            {
                const std::size_t q = offset++;
                const Scalar p = total_power * ray.weight;
                power( q ) = initial( q ) = p;
                nc( q ) = criticalDensity( beam.wavelength );
                omega( q ) =
                    2.0 * physics::pi * physics::light_speed / beam.wavelength;
                prev( q ) = 0.0;
                beam_id( q ) = beam.id;
                steps( q ) = 0;
                ids( q ) = static_cast<int>( q );
                status( q ) = Active;
                const auto& lens = ray.origin;
                const auto& direction = ray.direction;
                Scalar entry = 0.0, exit = std::numeric_limits<Scalar>::max();
                Scalar target_projection = 0, axial_direction = 0;
                int entry_face = -2;
                bool hit = true;
                for ( std::size_t d = 0; d < Dim; ++d )
                {
                    // Retain the lens-to-target segment when clipping rays.
                    const Scalar axis =
                        beam.target_position[d] - beam.lens_position[d];
                    target_projection +=
                        ( beam.target_position[d] - lens[d] ) * axis;
                    axial_direction += direction[d] * axis;
                    if ( direction[d] == 0.0 )
                    {
                        hit = hit && lens[d] >= geometry.domain_low[d] &&
                              lens[d] < geometry.domain_high[d];
                        continue;
                    }
                    Scalar a =
                        ( geometry.domain_low[d] - lens[d] ) / direction[d];
                    Scalar b =
                        ( geometry.domain_high[d] - lens[d] ) / direction[d];
                    if ( a > b )
                        std::swap( a, b );
                    if ( a >= entry )
                    {
                        entry = a;
                        entry_face = 2 * d + ( direction[d] > 0.0 ? 1 : 0 );
                    }
                    exit = std::min( exit, b );
                }
                hit =
                    hit && exit > entry && axial_direction > 0 &&
                    entry * axial_direction <=
                        target_projection *
                            ( 1 + 8 * std::numeric_limits<Scalar>::epsilon() );
                Scalar x[Dim];
                for ( std::size_t d = 0; d < Dim; ++d )
                {
                    x[d] = lens[d] + entry * direction[d];
                    if ( hit )
                        x[d] = std::clamp(
                            x[d],
                            std::nextafter( geometry.domain_low[d],
                                            geometry.domain_high[d] ),
                            std::nextafter( geometry.domain_high[d],
                                            geometry.domain_low[d] ) );
                    pos( q, d ) = x[d];
                    vel( q, d ) = physics::light_speed * direction[d];
                }
                leaf( q ) = hit ? geometry.locate( x ) : -1;
                face( q ) = entry_face;
                if ( !hit || leaf( q ) < 0 || p == 0.0 )
                {
                    status( q ) = Exited;
                    _audit.missed += p;
                }
            }
        }
    }
    MPI_Bcast( &generation_error, 1, MPI_INT, 0, mesh.globalGrid()->comm() );
    if ( generation_error )
        throw std::runtime_error( "laser: beam generation failed (check "
                                  "aperture/profile parameters)" );
    Rays<MemorySpace> rays( "laser_rays", count );
    Cabana::deep_copy( rays, host );
    auto hl = Cabana::slice<Leaf>( host );
    auto hs = Cabana::slice<Status>( host );
    Kokkos::View<int*, MemorySpace> destinations( "laser_injection_rank",
                                                  count );
    auto target = Kokkos::create_mirror_view( destinations );
    for ( std::size_t i = 0; i < count; ++i )
        target( i ) =
            hs( i ) == Active ? geometry.address( hl( i ), Dim + 1 ) : -1;
    Kokkos::deep_copy( destinations, target );
    migrateRays( mesh.globalGrid()->comm(), rays, destinations,
                 _config.device_aware_mpi );
    return rays;
}

//---------------------------------------------------------------------------//
void EnergyDeposition::restoreSource( const FlowMesh& mesh, Scalar source_dt,
                                      Scalar deposited_energy )
{
    _grid = mesh.globalGrid();
    _geometry = makeLeafGeometry<MemorySpace>( mesh );
    _diagnostics =
        DiagnosticView( "laser_diagnostics", mesh.numLocalBlocks(),
                        ray_tracing::cellsPerBlock( mesh ), num_diagnostics );
    _source_dt = source_dt;
    _deposited_energy = deposited_energy;
    if ( _grid->commRank() == 0 && !_config.summary_csv.empty() )
    {
        std::error_code ec;
        const auto bytes =
            std::filesystem::file_size( _config.summary_csv, ec );
        _summary_started = !ec && bytes > 0;
    }
}

void EnergyDeposition::refresh( const ConservedField& state,
                                const FlowMesh& mesh, const EOSParams& params )
{
    if ( !enabled() )
        return;
    const int cells = ray_tracing::cellsPerBlock( mesh );
    if ( _grid != mesh.globalGrid() )
    {
        using DepositionField = mesh::Field<Scalar, Dim, 2, Cabana::Grid::Cell,
                                            LayoutType, MemorySpace>;
        DepositionField carried;
        if ( _grid )
        {
            const auto old_local =
                Cabana::Grid::createLocalGrid( _grid, mesh.haloWidth() );
            DepositionField previous( "laser_old_source", old_local );
            Kokkos::deep_copy( previous.view(), 0.0 );
            const auto old = previous.view();
            const auto q = _diagnostics;
            const auto shape = ray_tracing::blockShape( mesh );
            const int ng = mesh.haloWidth();
            Kokkos::parallel_for(
                "laser_source_before_regrid",
                Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace>(
                    0, _grid->numLocalLeaves() * cells ),
                KOKKOS_LAMBDA( int index ) {
                    const int b = index / cells, n = index % cells;
                    const int i = n % shape[0] + ng,
                              j = ( n / shape[0] ) % shape[1] + ng;
                    const int k =
                        Dim == 3 ? n / ( shape[0] * shape[1] ) + ng : 0;
                    for ( int f = 0; f < 2; ++f )
                        mesh::component( old, b, i, j, k, f ) = q( b, n, f );
                } );
            previous.fillGhosts();
            carried =
                DepositionField( "laser_regridded_source", mesh.localGrid() );
            Cabana::Grid::transferAdaptiveArrayOnRegrid(
                *old_local, previous.array(), *mesh.localGrid(),
                carried.array(), ray_tracing::PositiveDeposition{} );
        }
        const bool transfer = static_cast<bool>( _grid );
        _grid = mesh.globalGrid();
        _geometry = makeLeafGeometry<MemorySpace>( mesh );
        _diagnostics =
            DiagnosticView( "laser_diagnostics", mesh.numLocalBlocks(), cells,
                            num_diagnostics );
        Kokkos::deep_copy( _diagnostics, 0.0 );
        if ( transfer )
        {
            const auto old = carried.view();
            const auto q = _diagnostics;
            const auto shape = ray_tracing::blockShape( mesh );
            const int ng = mesh.haloWidth();
            Kokkos::parallel_for(
                "laser_source_after_regrid",
                Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace>(
                    0, mesh.numLocalBlocks() * cells ),
                KOKKOS_LAMBDA( int index ) {
                    const int b = index / cells, n = index % cells;
                    const int i = n % shape[0] + ng,
                              j = ( n / shape[0] ) % shape[1] + ng;
                    const int k =
                        Dim == 3 ? n / ( shape[0] * shape[1] ) + ng : 0;
                    for ( int f = 0; f < 2; ++f )
                        q( b, n, f ) = mesh::component( old, b, i, j, k, f );
                } );
        }
    }
    _plasma = buildPlasmaField<ModelType>( state, mesh, params, _config.plasma,
                                           _config.metal_optics );
    const auto plasma = _plasma;
    const auto diagnostics = _diagnostics;
    const auto shape = ray_tracing::blockShape( mesh );
    const Scalar nc = criticalDensity( _config.beams.front().wavelength );
    const int ng = mesh.haloWidth();
    Kokkos::parallel_for(
        "laser_material_diagnostics",
        Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace>(
            0, mesh.numLocalBlocks() * cells ),
        KOKKOS_LAMBDA( int q ) {
            const int b = q / cells, n = q % cells;
            const int i = n % shape[0] + ng,
                      j = ( n / shape[0] ) % shape[1] + ng;
            const int k = Dim == 3 ? n / ( shape[0] * shape[1] ) + ng : 0;
            const int source = plasma.index( i, j, k );
            diagnostics( b, n, 2 ) = plasma.material( b, source, 0 );
            diagnostics( b, n, 3 ) = plasma.material( b, source, 1 );
            diagnostics( b, n, 4 ) = plasma.material( b, source, 0 ) / nc;
            diagnostics( b, n, 5 ) = plasma.material( b, source, 2 );
        } );
}

PowerAudit EnergyDeposition::trace( const ConservedField& state,
                                    const FlowMesh& mesh,
                                    const EOSParams& params, Scalar time,
                                    Scalar dt, int step )
{
    if ( !enabled() )
        return {};
    if ( !( dt > 0.0 ) )
        throw std::invalid_argument( "laser trace requires positive dt" );
    refresh( state, mesh, params );
    const auto diagnostics = _diagnostics;
    const int cells = ray_tracing::cellsPerBlock( mesh );
    Kokkos::parallel_for(
        "laser_clear_power",
        Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace>(
            0, mesh.numLocalBlocks() * cells ),
        KOKKOS_LAMBDA( int q ) {
            diagnostics( q / cells, q % cells, 0 ) = 0.0;
            diagnostics( q / cells, q % cells, 1 ) = 0.0;
        } );
    _audit = {};
    _paths.clear();
    _sample_step = step;
    auto rays = generate( mesh, time, dt );
    const bool record = _config.write_ray_paths_every > 0 &&
                        step % _config.write_ray_paths_every == 0;
    Kokkos::View<Scalar*, MemorySpace> terminal( "laser_terminal_power", 3 );
    Kokkos::deep_copy( terminal, 0.0 );
    MPI_Comm comm = mesh.globalGrid()->comm();
    bool complete = false;
    for ( int hop = 0; hop < _config.max_global_hops; ++hop )
    {
        Kokkos::View<int*, MemorySpace> destinations( "laser_migration_rank",
                                                      rays.size() );
        Kokkos::View<Scalar***, MemorySpace> paths;
        Kokkos::View<int*, MemorySpace> path_count;
        if ( record )
        {
            paths = decltype( paths )( "laser_path_points", 64,
                                       _config.max_path_points, Dim );
            path_count = decltype( path_count )( "laser_path_count", 64 );
        }
        ray_tracing::TraceRay kernel{ rays,
                                      _geometry,
                                      _plasma,
                                      _diagnostics,
                                      terminal,
                                      destinations,
                                      paths,
                                      path_count,
                                      mesh.globalGrid()->commRank(),
                                      _config.max_steps_per_launch,
                                      _config.max_steps_per_ray,
                                      _config.cell_wall_thickness_frac,
                                      _config.power_cutoff_fraction,
                                      _config.plasma.temperature_floor,
                                      _config.coulomb_log_min,
                                      _config.coulomb_log_model,
                                      _config.metal_optics };
        Kokkos::parallel_for(
            "laser_trace_cell_avg",
            Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace>( 0,
                                                                rays.size() ),
            kernel );
        auto h_terminal = Kokkos::create_mirror_view_and_copy(
            Kokkos::HostSpace(), terminal );
        int bad = h_terminal( 2 ) > 0.0 ? 1 : 0, global_bad = 0;
        MPI_Allreduce( &bad, &global_bad, 1, MPI_INT, MPI_MAX, comm );
        if ( global_bad )
            throw std::runtime_error(
                "laser: ray failed (nonfinite state, unresolved crossing, or "
                "max_steps_per_ray); no source applied" );
        if ( record )
        {
            auto hp = Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(),
                                                           paths );
            auto hn = Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(),
                                                           path_count );
            Rays<Kokkos::HostSpace> hr( "laser_path_rays", rays.size() );
            Cabana::deep_copy( hr, rays );
            auto ids = Cabana::slice<Id>( hr );
            auto beams = Cabana::slice<BeamId>( hr );
            for ( std::size_t r = 0; r < rays.size(); ++r )
            {
                if ( ids( r ) >= 64 )
                    continue;
                for ( int n = 0; n < hn( ids( r ) ); ++n )
                {
                    PathPoint point{ ids( r ), beams( r ), {} };
                    for ( std::size_t d = 0; d < Dim; ++d )
                        point.position[d] = hp( ids( r ), n, d );
                    _paths.push_back( point );
                }
            }
        }
        long long alive = 0, global_alive = 0;
        Kokkos::parallel_reduce(
            "laser_active_rays",
            Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace>( 0,
                                                                rays.size() ),
            KOKKOS_LAMBDA( int r, long long& sum ) {
                if ( destinations( r ) >= 0 )
                    ++sum;
            },
            alive );
        MPI_Allreduce( &alive, &global_alive, 1, MPI_LONG_LONG, MPI_SUM, comm );
        if ( global_alive == 0 )
        {
            complete = true;
            break;
        }
        // Cabana's -1 destinations compact finished rays while migrating live
        // ones.
        migrateRays( comm, rays, destinations, _config.device_aware_mpi );
    }
    if ( !complete )
        throw std::runtime_error(
            "laser: max_global_hops exceeded; no source applied" );
    const auto dx = mesh.blockCellSizes<MemorySpace>();
    const auto radial = mesh.radialIndices();
    const int nx = mesh.blockCells()[0], ng = mesh.haloWidth();
    Scalar deposited = 0.0;
    Kokkos::parallel_reduce(
        "laser_deposited_power",
        Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace>(
            0, mesh.numLocalBlocks() * cells ),
        KOKKOS_LAMBDA( int q, Scalar& sum ) {
            const int b = q / cells;
            Scalar volume = 1.0;
            for ( std::size_t d = 0; d < Dim; ++d )
                volume *= dx( b, d );
            if ( radial.data() )
                volume *= 2 * physics::pi *
                          ( radial( b ) + ng + q % cells / nx + 0.5 ) *
                          dx( b, 1 );
            sum += diagnostics( b, q % cells, 0 ) * volume;
        },
        deposited );
    auto terminal_host =
        Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(), terminal );
    Scalar local[5] = { _audit.input, deposited, terminal_host( 0 ),
                        terminal_host( 1 ), _audit.missed };
    Scalar global[5];
    MPI_Allreduce( local, global, 5, MPI_DOUBLE, MPI_SUM, comm );
    _audit = { global[0], global[1], global[2], global[3], global[4], 0.0 };
    if ( _audit.input > 0.0 )
        _audit.relative_error =
            std::abs( _audit.input - _audit.deposited - _audit.escaped -
                      _audit.cutoff - _audit.missed ) /
            _audit.input;
    if ( !std::isfinite( _audit.relative_error ) ||
         _audit.relative_error > 1.0e-9 )
        throw std::runtime_error( "laser: global power audit failed" );
    return _audit;
}

Scalar EnergyDeposition::limitDt( const ConservedField& state,
                                  const FlowMesh& mesh, Scalar time,
                                  Scalar proposed ) const
{
    if ( !enabled() )
        return proposed;
    for ( const auto& pulse : _config.pulses )
        proposed = std::min( proposed, pulse.nextEvent( time ) - time );
    if ( sourceDt( mesh ) == 0.0 )
        return proposed;
    const auto u = state.view();
    const auto q = _diagnostics;
    const auto shape = ray_tracing::blockShape( mesh );
    const int cells = ray_tracing::cellsPerBlock( mesh ), ng = mesh.haloWidth();
    Scalar local = std::numeric_limits<Scalar>::max();
    Kokkos::parallel_reduce(
        "laser_heating_dt",
        Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace>(
            0, mesh.numLocalBlocks() * cells ),
        KOKKOS_LAMBDA( int index, Scalar& minimum ) {
            const int b = index / cells, n = index % cells;
            const int i = n % shape[0] + ng,
                      j = ( n / shape[0] ) % shape[1] + ng;
            const int k = Dim == 3 ? n / ( shape[0] * shape[1] ) + ng : 0;
            const Scalar rho = mesh::component(
                u, b, i, j, k, ModelType::ConservedIndex::rho );
            Scalar internal =
                mesh::component( u, b, i, j, k, ModelType::ConservedIndex::E );
            for ( std::size_t d = 0; d < Dim; ++d )
            {
                const Scalar m = mesh::component(
                    u, b, i, j, k, ModelType::ConservedIndex::rhou + d );
                internal -= 0.5 * m * m / rho;
            }
            if ( q( b, n, 0 ) > 0.0 )
                minimum = Kokkos::fmin( minimum, internal / q( b, n, 0 ) );
        },
        Kokkos::Min<Scalar>( local ) );
    Scalar global;
    MPI_Allreduce( &local, &global, 1, MPI_DOUBLE, MPI_MIN,
                   mesh.globalGrid()->comm() );
    return std::min( proposed, _config.dt_heating_cfl * global );
}

void EnergyDeposition::deposit(
    ConservedField& state, const FlowMesh& mesh, const EOSParams& params,
    Scalar time, Scalar dt, int step,
    const std::function<void( ConservedField& )>& synchronize,
    bool defer_output )
{
    if ( !enabled() )
        return;
    _ray_samples.clear();
    const int cells = ray_tracing::cellsPerBlock( mesh ), ng = mesh.haloWidth();
    const auto shape = ray_tracing::blockShape( mesh );
    DiagnosticView accumulated( "laser_step_average", mesh.numLocalBlocks(),
                                cells, 2 );
    Kokkos::deep_copy( accumulated, 0.0 );
    PowerAudit total;
    Scalar elapsed = 0.0;
    int substeps = 0;
    while ( elapsed < dt )
    {
        if ( ++substeps > _config.max_source_substeps )
            throw hydro::InadmissibleStep(
                "laser: source substep limit exceeded" );
        Scalar subdt = dt - elapsed;
        for ( const auto& pulse : _config.pulses )
            subdt = std::min( subdt, pulse.nextEvent( time + elapsed ) -
                                         ( time + elapsed ) );
        ConservedField midpoint( "laser_midpoint", mesh.localGrid() );
        PowerAudit accepted;
        bool ok = false;
        for ( int retry = 0; retry < 32; ++retry )
        {
            synchronize( state );
            trace( state, mesh, params, time + elapsed, subdt, step );
            const auto power = _diagnostics;
            Scalar ratio =
                ray_tracing::heatingRatio( state, mesh, power, subdt );
            if ( ratio > _config.dt_heating_cfl )
            {
                subdt *= 0.9 * _config.dt_heating_cfl / ratio;
                continue;
            }
            if ( _config.coupling == "strang_midpoint" )
            {
                Kokkos::deep_copy( midpoint.view(), state.view() );
                const auto m = midpoint.view();
                Kokkos::parallel_for(
                    "laser_predict_midpoint",
                    Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace>(
                        0, mesh.numLocalBlocks() * cells ),
                    KOKKOS_LAMBDA( int index ) {
                        const int b = index / cells, n = index % cells;
                        const int i = n % shape[0] + ng,
                                  j = ( n / shape[0] ) % shape[1] + ng;
                        const int k =
                            Dim == 3 ? n / ( shape[0] * shape[1] ) + ng : 0;
                        mesh::component( m, b, i, j, k,
                                         ModelType::ConservedIndex::E ) +=
                            0.5 * subdt * power( b, n, 0 );
                    } );
                synchronize( midpoint );
                // Exact pulse-average power is retained while material
                // coefficients are evaluated at the predicted midpoint.
                trace( midpoint, mesh, params, time + elapsed, subdt, step );
                ratio = ray_tracing::heatingRatio( state, mesh, _diagnostics,
                                                   subdt );
                if ( ratio > _config.dt_heating_cfl )
                {
                    subdt *= 0.9 * _config.dt_heating_cfl / ratio;
                    continue;
                }
            }
            accepted = _audit;
            ok = true;
            break;
        }
        if ( !ok || !( subdt > 0.0 ) || elapsed + subdt == elapsed )
            throw hydro::InadmissibleStep(
                "laser: heating timestep could not be resolved" );
        const auto q = _diagnostics;
        const auto u = state.view();
        Kokkos::parallel_for(
            "laser_apply_energy",
            Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace>(
                0, mesh.numLocalBlocks() * cells ),
            KOKKOS_LAMBDA( int index ) {
                const int b = index / cells, n = index % cells;
                const int i = n % shape[0] + ng,
                          j = ( n / shape[0] ) % shape[1] + ng;
                const int k = Dim == 3 ? n / ( shape[0] * shape[1] ) + ng : 0;
                mesh::component( u, b, i, j, k,
                                 ModelType::ConservedIndex::E ) +=
                    subdt * q( b, n, 0 );
                for ( int f = 0; f < 2; ++f )
                    accumulated( b, n, f ) += subdt / dt * q( b, n, f );
            } );
        total.input += accepted.input * subdt / dt;
        total.deposited += accepted.deposited * subdt / dt;
        total.escaped += accepted.escaped * subdt / dt;
        total.cutoff += accepted.cutoff * subdt / dt;
        total.missed += accepted.missed * subdt / dt;
        if ( _config.write_ray_paths_every > 0 &&
             step % _config.write_ray_paths_every == 0 )
        {
            if ( defer_output )
                _ray_samples.push_back(
                    { time + elapsed, std::move( _paths ) } );
            else
                writePaths( mesh, step, time + elapsed );
        }
        elapsed = std::min( dt, elapsed + subdt );
    }
    const auto q = _diagnostics;
    Kokkos::parallel_for(
        "laser_average_source",
        Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace>(
            0, mesh.numLocalBlocks() * cells ),
        KOKKOS_LAMBDA( int index ) {
            for ( int f = 0; f < 2; ++f )
                q( index / cells, index % cells, f ) =
                    accumulated( index / cells, index % cells, f );
        } );
    _audit = total;
    if ( total.input > 0.0 )
        _audit.relative_error =
            std::abs( total.input - total.deposited - total.escaped -
                      total.cutoff - total.missed ) /
            total.input;
    _source_dt = dt;
    _deposited_energy += dt * total.deposited;
    if ( !defer_output )
        writeSummary( mesh, step, time + dt, dt );
}

void EnergyDeposition::writeDiagnostics( const FlowMesh& mesh, int step,
                                         Scalar time, Scalar dt )
{
    for ( auto& sample : _ray_samples )
    {
        _paths = std::move( sample.paths );
        writePaths( mesh, step, sample.time );
    }
    _ray_samples.clear();
    writeSummary( mesh, step, time + dt, dt );
}

void EnergyDeposition::markRefinement(
    const FlowMesh& mesh, std::vector<Cabana::Grid::RefineFlag>& flags ) const
{
    if ( !enabled() || _grid != mesh.globalGrid() )
        return;
    auto h = Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(),
                                                  _diagnostics );
    for ( int b = 0; b < mesh.numLocalBlocks(); ++b )
    {
        bool refine = false;
        for ( const auto& beam : _config.beams )
        {
            const Scalar nc = criticalDensity( beam.wavelength );
            Scalar low = std::numeric_limits<Scalar>::max(), high = 0.0;
            for ( std::size_t n = 0; n < h.extent( 1 ); ++n )
            {
                low = std::min( low, h( b, n, 2 ) / nc );
                high = std::max( high, h( b, n, 2 ) / nc );
            }
            refine = refine || ( _config.track_critical_surface &&
                                 low <= _config.refine_high &&
                                 high >= _config.refine_low );
        }
        if ( _config.deposition_refine_threshold > 0.0 )
            for ( std::size_t n = 0; n < h.extent( 1 ); ++n )
                refine = refine ||
                         h( b, n, 0 ) >= _config.deposition_refine_threshold;
        if ( refine )
            flags[b] = mesh.globalGrid()->localLeaf( b ).level < mesh.maxLevel()
                           ? Cabana::Grid::RefineFlag::Refine
                           : Cabana::Grid::RefineFlag::Keep;
    }
}

void EnergyDeposition::writeSummary( const FlowMesh& mesh, int step,
                                     Scalar time, Scalar dt )
{
    int error = 0;
    if ( mesh.globalGrid()->commRank() == 0 && !_config.summary_csv.empty() )
    {
        const std::filesystem::path path( _config.summary_csv );
        if ( path.has_parent_path() )
            std::filesystem::create_directories( path.parent_path() );
        std::ofstream f( path,
                         _summary_started ? std::ios::app : std::ios::out );
        if ( !f )
            error = 1;
        else
        {
            if ( !_summary_started )
                f << "step,time,dt,input_power,deposited_power,escaped_power,"
                     "cutoff_power,missed_power,relative_error\n";
            f << std::setprecision( 17 ) << step << ',' << time << ',' << dt
              << ',' << _audit.input << ',' << _audit.deposited << ','
              << _audit.escaped << ',' << _audit.cutoff << ',' << _audit.missed
              << ',' << _audit.relative_error << '\n';
            if ( !f )
                error = 1;
        }
    }
    MPI_Bcast( &error, 1, MPI_INT, 0, mesh.globalGrid()->comm() );
    if ( error )
        throw std::runtime_error( "laser: could not write summary CSV" );
    _summary_started = true;
}

void EnergyDeposition::writePaths( const FlowMesh& mesh, int step,
                                   Scalar time ) const
{
    const std::filesystem::path summary( _config.summary_csv.empty()
                                             ? "output/laser_summary.csv"
                                             : _config.summary_csv );
    const auto directory = summary.has_parent_path()
                               ? summary.parent_path()
                               : std::filesystem::path( "." );
    std::filesystem::create_directories( directory );
    const auto path =
        directory /
        ( "laser_paths_step_" + std::to_string( step ) + "_rank_" +
          std::to_string( mesh.globalGrid()->commRank() ) + ".csv" );
    const bool existing = std::filesystem::exists( path );
    std::ofstream f( path, std::ios::app );
    if ( !existing )
    {
        f << "time,ray_id,beam_id,x,y";
        if constexpr ( Dim == 3 )
            f << ",z";
        f << '\n';
    }
    for ( const auto& p : _paths )
    {
        f << std::setprecision( 17 ) << time << ',' << p.id << ',' << p.beam;
        for ( auto x : p.position )
            f << ',' << x;
        f << '\n';
    }
    int local_error = f ? 0 : 1, global_error = 0;
    MPI_Allreduce( &local_error, &global_error, 1, MPI_INT, MPI_MAX,
                   mesh.globalGrid()->comm() );
    if ( global_error )
        throw std::runtime_error( "laser: could not write ray path CSV" );
}
} // namespace laser
} // namespace heliosk

#include "laser/laser_config.hpp"
#include "physics/physical_constants.hpp"

#ifndef HELIOSK_MODEL_INS_VOF
#include "laser/energy_deposition.hpp"
#include "laser/optics.hpp"
#endif

#include <algorithm>
#include <cmath>
#include <limits>
#include <random>
#include <stdexcept>

/*! \file beam.cpp
    \brief Shared aperture sampling and plasma ray injection. */
namespace heliosk
{
namespace laser
{
//---------------------------------------------------------------------------//
TransverseFrame::TransverseFrame( const std::array<Scalar, 3>& axis )
{
    // Project a fixed lab direction onto the plane normal to the axis.
    const int ref = std::abs( axis[0] ) < 0.8 ? 0 : 1;
    first[ref] = 1;
    Scalar norm = 0;
    for ( int d = 0; d < 3; ++d )
    {
        first[d] -= axis[ref] * axis[d];
        norm += first[d] * first[d];
    }
    for ( auto& a : first )
        a /= std::sqrt( norm );
    second[0] = axis[1] * first[2] - axis[2] * first[1];
    second[1] = axis[2] * first[0] - axis[0] * first[2];
    second[2] = axis[0] * first[1] - axis[1] * first[0];
}

Scalar azimuthalFactor( const std::vector<AzimuthalMode>& modes, Scalar x,
                        Scalar y )
{
    if ( x == 0 && y == 0 )
        return 1;
    const Scalar phi = std::atan2( y, x );
    Scalar factor = 1;
    for ( const auto& mode : modes )
        factor += mode.amplitude * std::cos( mode.m * phi - mode.phase );
    // The amplitude bound guarantees positivity up to roundoff.
    return std::max( Scalar( 0 ), factor );
}

//---------------------------------------------------------------------------//
std::vector<IncidentRay>
incidentRays( const Beam& beam, std::uint64_t random_seed, int sample_step )
{
    if ( beam.num_rays < 1 || beam.num_rays > 10000000 )
        return {};
    std::array<Scalar, Dim> axis{}, basis1{}, basis2{};
    Scalar axis_length2 = 0;
    for ( std::size_t d = 0; d < Dim; ++d )
    {
        axis[d] = beam.target_position[d] - beam.lens_position[d];
        axis_length2 += axis[d] * axis[d];
    }
    if ( !( axis_length2 > 0 ) || !std::isfinite( axis_length2 ) )
        return {};
    for ( auto& a : axis )
        a /= std::sqrt( axis_length2 );
    if constexpr ( Dim == 2 )
    {
        basis1[0] = -axis[1];
        basis1[1] = axis[0];
    }
    else
    {
        const TransverseFrame frame( { axis[0], axis[1], axis[2] } );
        for ( std::size_t d = 0; d < Dim; ++d )
        {
            basis1[d] = frame.first[d];
            basis2[d] = frame.second[d];
        }
    }
    std::mt19937_64 random(
        random_seed ^
        ( static_cast<std::uint64_t>( beam.id ) +
          0x9e3779b97f4a7c15ULL *
              ( static_cast<std::uint64_t>( sample_step ) + 1 ) ) );
    std::uniform_real_distribution<Scalar> uniform( 0.0, 1.0 );
    std::vector<IncidentRay> rays( beam.num_rays );
    Scalar weight_sum = 0.0;
    for ( int r = 0; r < beam.num_rays; ++r )
    {
        Scalar a = 2.0 * ( r + 0.5 ) / beam.num_rays - 1.0, b = 0.0;
        if ( beam.grid_type == "statistical" )
        {
            if constexpr ( Dim == 2 )
                a = 2.0 * uniform( random ) - 1.0;
            else
            {
                const Scalar radius = std::sqrt( uniform( random ) );
                const Scalar angle = 2.0 * physics::pi * uniform( random );
                a = radius * std::cos( angle );
                b = radius * std::sin( angle );
            }
        }
        else if constexpr ( Dim == 3 )
        {
            if ( beam.grid_type == "square" )
            {
                // Concentric equal-area map from the square to the disk.
                const int side = static_cast<int>( std::sqrt( beam.num_rays ) );
                if ( side * side != beam.num_rays )
                    return {};
                const Scalar sx = 2.0 * ( ( r % side ) + 0.5 ) / side - 1.0;
                const Scalar sy = 2.0 * ( ( r / side ) + 0.5 ) / side - 1.0;
                const bool along_x = std::abs( sx ) > std::abs( sy );
                const Scalar radius = along_x ? sx : sy;
                const Scalar phi =
                    along_x ? ( physics::pi / 4.0 ) * ( sy / sx )
                            : physics::pi / 2.0 - ( physics::pi / 4.0 ) *
                                                      ( sy == 0 ? 0 : sx / sy );
                a = radius * std::cos( phi );
                b = radius * std::sin( phi );
            }
            else
            {
                const Scalar radius = std::sqrt( ( r + 0.5 ) / beam.num_rays );
                const Scalar angle =
                    r * physics::pi * ( 3.0 - std::sqrt( 5.0 ) );
                a = radius * std::cos( angle );
                b = radius * std::sin( angle );
            }
        }

        auto& ray = rays[r];
        Scalar scaled_radius = 0;
        if ( beam.profile != "uniform" )
        {
            scaled_radius = std::pow(
                a * beam.target_semi_axes[0] / beam.decay_radii[0], 2 );
            if constexpr ( Dim == 3 )
                scaled_radius += std::pow(
                    b * beam.target_semi_axes[1] / beam.decay_radii[1], 2 );
        }
        ray.weight =
            std::exp( -std::pow( scaled_radius, beam.profile == "super_gaussian"
                                                    ? beam.super_gaussian_exp
                                                    : 1.0 ) );
        // Use physical target-plane angles even for an elliptical spot.
        // Normalize over the entire beam, including rays missing the drop.
        if constexpr ( Dim == 3 )
            if ( !beam.azimuthal_modes.empty() )
                ray.weight *= azimuthalFactor( beam.azimuthal_modes,
                                               a * beam.target_semi_axes[0],
                                               b * beam.target_semi_axes[1] );
        weight_sum += ray.weight;

        Scalar norm = 0;
        for ( std::size_t d = 0; d < Dim; ++d )
        {
            ray.origin[d] =
                beam.lens_position[d] + a * beam.lens_semi_axes[0] * basis1[d];
            Scalar target = beam.target_position[d] +
                            a * beam.target_semi_axes[0] * basis1[d];
            if constexpr ( Dim == 3 )
            {
                ray.origin[d] += b * beam.lens_semi_axes[1] * basis2[d];
                target += b * beam.target_semi_axes[1] * basis2[d];
            }
            ray.direction[d] = target - ray.origin[d];
            norm += ray.direction[d] * ray.direction[d];
        }
        if ( !( norm > 0 ) || !std::isfinite( norm ) )
            return {};
        for ( auto& component : ray.direction )
            component /= std::sqrt( norm );
    }
    if ( !( weight_sum > 0 ) || !std::isfinite( weight_sum ) )
        return {};
    for ( auto& ray : rays )
        ray.weight /= weight_sum;
    return rays;
}

//---------------------------------------------------------------------------//
#ifndef HELIOSK_MODEL_INS_VOF
Rays<MemorySpace> EnergyDeposition::generate( const mesh_type& mesh,
                                              Scalar time, Scalar dt )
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
            const auto incident =
                incidentRays( beam, _config.random_seed, _sample_step );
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
#endif // end HELIOSK_MODEL_INS_VOF
} // namespace laser
} // namespace heliosk

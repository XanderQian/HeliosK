#include "laser/energy_deposition.hpp"

#include "laser/optics.hpp"
#include <algorithm>
#include <cmath>
#include <random>

/*! \file beam.cpp
    \brief Deterministic aperture sampling and domain projection on MPI rank
   zero. */
namespace heliosk
{
namespace laser
{
Rays<MemorySpace> EnergyDeposition::generate( const mesh_type& mesh,
                                              Scalar time, Scalar dt )
{
    const int rank = mesh.globalGrid()->commRank();
    std::size_t count = 0;
    if ( rank == 0 )
        for ( const auto& beam : _config.beams )
            count += beam.num_rays;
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
    int generation_error = 0;
    if ( rank == 0 )
    {
        try
        {
            for ( const auto& beam : _config.beams )
            {
                const auto pulse = std::find_if(
                    _config.pulses.begin(), _config.pulses.end(),
                    [&]( const Pulse& p ) { return p.id == beam.pulse_id; } );
                const Scalar total_power =
                    pulse->integral( time, time + dt ) / dt;
                _audit.input += total_power;
                std::array<Scalar, Dim> axis{}, basis1{}, basis2{};
                Scalar axis_length = 0.0;
                for ( std::size_t d = 0; d < Dim; ++d )
                {
                    axis[d] = beam.target_position[d] - beam.lens_position[d];
                    axis_length += axis[d] * axis[d];
                }
                for ( auto& a : axis )
                    a /= std::sqrt( axis_length );
                if constexpr ( Dim == 2 )
                {
                    basis1[0] = -axis[1];
                    basis1[1] = axis[0];
                }
                else
                {
                    // Select a reference axis away from the beam axis.
                    const int ref = std::abs( axis[0] ) < 0.8 ? 0 : 1;
                    basis1[ref] = 1.0;
                    for ( std::size_t d = 0; d < Dim; ++d )
                        basis1[d] -= axis[ref] * axis[d];
                    Scalar norm = 0.0;
                    for ( auto a : basis1 )
                        norm += a * a;
                    for ( auto& a : basis1 )
                        a /= std::sqrt( norm );
                    basis2[0] = axis[1] * basis1[2] - axis[2] * basis1[1];
                    basis2[1] = axis[2] * basis1[0] - axis[0] * basis1[2];
                    basis2[2] = axis[0] * basis1[1] - axis[1] * basis1[0];
                }
                std::mt19937_64 random(
                    _config.random_seed ^
                    ( static_cast<std::uint64_t>( beam.id ) +
                      0x9e3779b97f4a7c15ULL *
                          static_cast<std::uint64_t>( _sample_step + 1 ) ) );
                std::uniform_real_distribution<Scalar> uniform( 0.0, 1.0 );
                std::vector<std::array<Scalar, 2>> sample( beam.num_rays );
                std::vector<Scalar> weight( beam.num_rays );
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
                            const Scalar radius =
                                std::sqrt( uniform( random ) );
                            const Scalar angle =
                                2.0 * physics::pi * uniform( random );
                            a = radius * std::cos( angle );
                            b = radius * std::sin( angle );
                        }
                    }
                    else if constexpr ( Dim == 3 )
                    {
                        // Both deterministic samplers cover an ellipse with
                        // equal-area points.
                        const Scalar radius =
                            std::sqrt( ( r + 0.5 ) / beam.num_rays );
                        const Scalar angle =
                            r * physics::pi * ( 3.0 - std::sqrt( 5.0 ) );
                        a = radius * std::cos( angle );
                        b = radius * std::sin( angle );
                        if ( beam.grid_type == "square" )
                        {
                            // Concentric square-to-disk map of a stratified 2D
                            // sequence.
                            const int side = static_cast<int>(
                                std::ceil( std::sqrt( beam.num_rays ) ) );
                            const Scalar sx =
                                2.0 * ( ( r % side ) + 0.5 ) / side - 1.0;
                            const Scalar sy =
                                2.0 * ( ( r / side ) + 0.5 ) / side - 1.0;
                            const Scalar rad =
                                std::max( std::abs( sx ), std::abs( sy ) );
                            const Scalar phi =
                                std::abs( sx ) > std::abs( sy )
                                    ? ( physics::pi / 4.0 ) *
                                          ( sy / ( sx == 0.0 ? 1.0 : sx ) )
                                    : physics::pi / 2.0 -
                                          ( physics::pi / 4.0 ) *
                                              ( sx / ( sy == 0.0 ? 1.0 : sy ) );
                            const Scalar signed_rad =
                                std::abs( sx ) > std::abs( sy )
                                    ? std::copysign( rad, sx )
                                    : std::copysign( rad, sy );
                            a = signed_rad * std::cos( phi );
                            b = signed_rad * std::sin( phi );
                        }
                    }
                    sample[r] = { a, b };
                    Scalar scaled_radius = 0.0;
                    if ( beam.profile != "uniform" )
                    {
                        scaled_radius = std::pow( a * beam.target_semi_axes[0] /
                                                      beam.decay_radii[0],
                                                  2 );
                        if constexpr ( Dim == 3 )
                            scaled_radius +=
                                std::pow( b * beam.target_semi_axes[1] /
                                              beam.decay_radii[1],
                                          2 );
                    }
                    weight[r] = std::exp( -std::pow(
                        scaled_radius, beam.profile == "super_gaussian"
                                           ? beam.super_gaussian_exp
                                           : 1.0 ) );
                    weight_sum += weight[r];
                }
                if ( !( weight_sum > 0.0 ) )
                    throw std::runtime_error(
                        "laser: beam profile underflowed; increase "
                        "decay_radii" );
                for ( int r = 0; r < beam.num_rays; ++r )
                {
                    const std::size_t q = offset + r;
                    const Scalar p = total_power * weight[r] / weight_sum;
                    power( q ) = initial( q ) = p;
                    nc( q ) = criticalDensity( beam.wavelength );
                    omega( q ) = 2.0 * physics::pi * physics::light_speed /
                                 beam.wavelength;
                    prev( q ) = 0.0;
                    face( q ) = -2;
                    beam_id( q ) = beam.id;
                    steps( q ) = 0;
                    ids( q ) = static_cast<int>( q );
                    status( q ) = Active;
                    leaf( q ) = -1;
                    Scalar lens[Dim], direction[Dim], norm = 0.0;
                    for ( std::size_t d = 0; d < Dim; ++d )
                    {
                        lens[d] =
                            beam.lens_position[d] +
                            sample[r][0] * beam.lens_semi_axes[0] * basis1[d];
                        Scalar target =
                            beam.target_position[d] +
                            sample[r][0] * beam.target_semi_axes[0] * basis1[d];
                        if constexpr ( Dim == 3 )
                        {
                            lens[d] += sample[r][1] * beam.lens_semi_axes[1] *
                                       basis2[d];
                            target += sample[r][1] * beam.target_semi_axes[1] *
                                      basis2[d];
                        }
                        direction[d] = target - lens[d];
                        norm += direction[d] * direction[d];
                    }
                    Scalar entry = 0.0, exit = 1.0e300;
                    int entry_face = -2;
                    bool hit = norm > 0.0;
                    for ( std::size_t d = 0; d < Dim; ++d )
                    {
                        if ( direction[d] == 0.0 )
                        {
                            hit = hit && lens[d] >= geometry.domain_low[d] &&
                                  lens[d] < geometry.domain_high[d];
                            continue;
                        }
                        Scalar a =
                            ( geometry.domain_low[d] - lens[d] ) / direction[d];
                        Scalar b = ( geometry.domain_high[d] - lens[d] ) /
                                   direction[d];
                        if ( a > b )
                            std::swap( a, b );
                        if ( a >= entry )
                        {
                            entry = a;
                            entry_face = 2 * d + ( direction[d] > 0.0 ? 1 : 0 );
                        }
                        exit = std::min( exit, b );
                    }
                    hit = hit && exit > entry && entry <= 1.0;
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
                        vel( q, d ) = norm > 0.0
                                          ? physics::light_speed *
                                                direction[d] / std::sqrt( norm )
                                          : 0.0;
                    }
                    leaf( q ) = hit ? geometry.locate( x ) : -1;
                    face( q ) = entry_face;
                    if ( !hit || leaf( q ) < 0 || p == 0.0 )
                    {
                        status( q ) = Exited;
                        _audit.missed += p;
                    }
                }
                offset += beam.num_rays;
            }
        }
        catch ( const std::exception& )
        {
            generation_error = 1;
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
} // namespace laser
} // namespace heliosk

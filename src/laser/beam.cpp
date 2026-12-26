#include "laser/laser_source.hpp"
#include "math/vector.hpp"
#include "physics/physical_constants.hpp"

#include <algorithm>
#include <cmath>
#include <random>

/*! \file beam.cpp
    \brief Aperture sampling for compressible heating and surface impulse. */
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
    for ( int d = 0; d < 3; ++d )
        first[d] -= axis[ref] * axis[d];
    const Scalar length = math::norm( first );
    for ( auto& a : first )
        a /= length;
    second = math::cross( axis, first );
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
std::vector<IncidentRay> incidentRays( const Beam& beam,
                                       std::uint64_t random_seed,
                                       int sample_step, bool axisymmetric )
{
    if ( beam.num_rays < 1 || beam.num_rays > 10000000 )
        return {};
    if ( axisymmetric &&
         ( Dim != 2 || beam.lens_position[1] != 0 ||
           beam.target_position[1] != 0 || !beam.azimuthal_modes.empty() ) )
        return {};
    auto axis = math::difference( beam.target_position, beam.lens_position );
    const Scalar axis_length = math::norm( axis );
    if ( !( axis_length > 0 ) || !std::isfinite( axis_length ) )
        return {};
    for ( auto& a : axis )
        a /= axis_length;
    std::array<Scalar, Dim> basis1{}, basis2{};
    if constexpr ( Dim == 2 )
    {
        basis1[0] = -axis[1];
        basis1[1] = axisymmetric ? 1.0 : axis[0];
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
        if ( axisymmetric )
        {
            // Equal-area annuli on the full circular aperture.
            const Scalar fraction = beam.grid_type == "statistical"
                                        ? uniform( random )
                                        : ( r + 0.5 ) / beam.num_rays;
            a = std::sqrt( fraction );
        }
        else if ( beam.grid_type == "statistical" )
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
        }
        const Scalar ray_length = math::norm( ray.direction );
        if ( !( ray_length > 0 ) || !std::isfinite( ray_length ) )
            return {};
        for ( auto& component : ray.direction )
            component /= ray_length;
    }
    if ( !( weight_sum > 0 ) || !std::isfinite( weight_sum ) )
        return {};
    for ( auto& ray : rays )
        ray.weight /= weight_sum;
    return rays;
}

} // namespace laser
} // namespace heliosk

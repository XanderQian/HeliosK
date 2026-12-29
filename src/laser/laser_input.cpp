#include "laser/laser_config.hpp"

#include "physics/physical_constants.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <set>
#include <stdexcept>

/*! \file laser_input.cpp
    \brief Laser input validation and exact host-side pulse integration. */
namespace heliosk
{
namespace laser
{
namespace parameters
{
void require( bool ok, const std::string& text )
{
    if ( !ok )
        throw std::runtime_error( "laser: " + text );
}

template <class T>
void read( const YAML::Node& node, const char* key, T& value )
{
    if ( node[key] )
        value = node[key].as<T>();
}

template <std::size_t N>
void sequence( const YAML::Node& node, const char* key,
               std::array<Scalar, N>& values, bool required = true )
{
    if ( !node[key] && !required )
        return;
    const auto a = node[key];
    require( a && a.IsSequence() && a.size() == N,
             std::string( key ) + " must have " + std::to_string( N ) +
                 " entries" );
    for ( std::size_t i = 0; i < N; ++i )
    {
        values[i] = a[i].as<Scalar>();
        require( std::isfinite( values[i] ),
                 std::string( key ) + " must be finite" );
    }
}

void positive( Scalar value, const char* key )
{
    require( std::isfinite( value ) && value > 0.0,
             std::string( key ) + " must be finite and positive" );
}
} // namespace parameters

Scalar Pulse::integral( Scalar a, Scalar b ) const
{
    if ( b <= a )
        return 0.0;
    if ( type == "piecewise_linear" )
    {
        Scalar energy = 0.0;
        for ( std::size_t i = 1; i < points.size(); ++i )
        {
            const Scalar lo = std::max( a, points[i - 1][0] );
            const Scalar hi = std::min( b, points[i][0] );
            if ( hi <= lo )
                continue;
            const Scalar slope = ( points[i][1] - points[i - 1][1] ) /
                                 ( points[i][0] - points[i - 1][0] );
            const Scalar p0 =
                points[i - 1][1] + slope * ( lo - points[i - 1][0] );
            const Scalar p1 =
                points[i - 1][1] + slope * ( hi - points[i - 1][0] );
            energy += 0.5 * ( p0 + p1 ) * ( hi - lo );
        }
        return energy;
    }
    a = std::max( a, start );
    b = std::min( b, end );
    if ( b <= a )
        return 0.0;
    if ( type == "flat_top" )
        return peak_power * ( b - a );
    const Scalar scale = std::sqrt( 2.0 ) * sigma;
    return peak_power * sigma * std::sqrt( physics::pi / 2.0 ) *
           ( std::erf( ( b - center ) / scale ) -
             std::erf( ( a - center ) / scale ) );
}

Scalar Pulse::nextEvent( Scalar t ) const
{
    Scalar next = std::numeric_limits<Scalar>::max();
    if ( type == "piecewise_linear" )
    {
        for ( const auto& point : points )
            if ( point[0] > t )
                next = std::min( next, point[0] );
    }
    else
    {
        if ( start > t )
            next = start;
        if ( end > t )
            next = std::min( next, end );
    }
    return next;
}

LaserConfig parseLaserInput( const YAML::Node& root, Scalar eos_gamma )
{
    using namespace parameters;
    LaserConfig c;
    const auto node = root["laser"];
    if ( !node )
        return c;
    require( node.IsMap(), "laser must be a mapping" );
    read( node, "enabled", c.enabled );
    if ( !c.enabled )
        return c;
    require( root["units"] && root["units"]["system"] &&
                 root["units"]["system"].as<std::string>() == "SI",
             "enabled laser requires units.system: SI" );
    const auto plasma = root["plasma"];
    require( plasma && plasma.IsMap(), "enabled laser requires plasma" );
#ifdef HELIOSK_MODEL_FEOS
    require( plasma["model"] && plasma["model"].as<std::string>() == "feos",
             "FEOS builds require plasma.model: feos" );
    require( !plasma["ionization_Z"] && !plasma["gamma"],
             "FEOS supplies the ionization and thermodynamics" );
    c.hybrid_helmholtz = true;
#else
    if ( plasma["model"] )
        require( plasma["model"].as<std::string>() == "ideal_1t",
                 "only plasma.model: ideal_1t is implemented" );
#endif
    read( plasma, "atomic_mass_A", c.plasma.atomic_mass_A );
#ifdef HELIOSK_MODEL_FEOS
    require( c.plasma.atomic_mass_A == physics::tin_atomic_weight,
             "FEOS tin requires plasma.atomic_mass_A = 118.69" );
#endif
    read( plasma, "ionization_Z", c.plasma.ionization_Z );
    read( plasma, "T_floor", c.plasma.temperature_floor );
    positive( c.plasma.atomic_mass_A, "atomic_mass_A" );
    require( std::isfinite( c.plasma.ionization_Z ) &&
                 c.plasma.ionization_Z >= 0.0,
             "ionization_Z must be finite and nonnegative" );
    positive( c.plasma.temperature_floor, "T_floor" );
    if ( const auto drop = root["droplet"] )
    {
        require( drop.IsMap(), "droplet must be a mapping" );
        c.droplet.enabled = true;
        sequence( drop, "center", c.droplet.center );
        read( drop, "radius", c.droplet.radius );
        read( drop, "interface_width", c.droplet.interface_width );
        read( drop, "density", c.droplet.density );
        read( drop, "ambient_density", c.droplet.ambient_density );
        read( drop, "temperature", c.droplet.temperature );
        positive( c.droplet.radius, "droplet.radius" );
#ifdef HELIOSK_MODEL_FEOS
        c.droplet.ambient_temperature = c.droplet.temperature;
        read( drop, "ambient_temperature", c.droplet.ambient_temperature );
        positive( c.droplet.ambient_temperature,
                  "droplet.ambient_temperature" );
        require( c.droplet.interface_width >= 0.0,
                 "droplet.interface_width must be nonnegative" );
#else
        positive( c.droplet.interface_width, "droplet.interface_width" );
#endif
        positive( c.droplet.density, "droplet.density" );
        positive( c.droplet.ambient_density, "droplet.ambient_density" );
        positive( c.droplet.temperature, "droplet.temperature" );
        require( c.droplet.interface_width < c.droplet.radius,
                 "droplet.interface_width must be smaller than radius" );
        require( c.droplet.ambient_density < c.droplet.density,
                 "droplet.ambient_density must be smaller than density" );
        require( c.droplet.temperature >= c.plasma.temperature_floor,
                 "droplet.temperature must be at least plasma.T_floor" );
#ifndef HELIOSK_MODEL_FEOS
        const Scalar pressure =
            c.droplet.density /
            ( c.plasma.atomic_mass_A * physics::atomic_mass ) *
            ( 1.0 + c.plasma.ionization_Z ) * physics::boltzmann *
            c.droplet.temperature;
        require( std::isfinite( pressure ) && pressure > 0.0 &&
                     std::isfinite(
                         c.droplet.temperature *
                         ( c.droplet.density / c.droplet.ambient_density ) ),
                 "droplet pressure and ambient temperature must be finite" );
#endif
    }
    if ( plasma["gamma"] )
        require( std::abs( plasma["gamma"].as<Scalar>() - eos_gamma ) < 1.0e-8,
                 "plasma.gamma must agree with eos.gamma" );
    if ( node["scheme"] )
    {
        const auto scheme = node["scheme"].as<std::string>();
        require( scheme == "cell_avg" || scheme == "hybrid_helmholtz",
                 "scheme must be cell_avg or hybrid_helmholtz" );
        c.hybrid_helmholtz = scheme == "hybrid_helmholtz";
    }
    if ( c.hybrid_helmholtz )
    {
        require( !node["metal_optics"],
                 "hybrid_helmholtz already accounts for surface reflection" );
        require( !node["coulomb_log_model"] && !node["coulomb_log_min"],
                 "hybrid_helmholtz sets the Coulomb logarithm through "
                 "collision_model" );
        read( node, "critical_fraction", c.critical_fraction );
        read( node, "p_fraction", c.p_fraction );
        std::string collision_model = "drude_sommerfeld";
        read( node, "collision_model", collision_model );
        if ( collision_model == "drude_sommerfeld" )
        {
            read( node, "Kds", c.kds );
            positive( c.kds, "Kds" );
        }
        else
        {
            require( collision_model == "spitzer" && !node["Kds"],
                     "collision_model must be drude_sommerfeld (optional "
                     "Kds) or spitzer" );
            c.kds = 0;
        }
        require( c.critical_fraction > 0.0 && c.critical_fraction <= 1.0,
                 "critical_fraction must lie in (0,1]" );
        require( c.p_fraction >= 0.0 && c.p_fraction <= 1.0,
                 "p_fraction must lie in [0,1]" );
    }
    else
        require( !node["collision_model"] && !node["Kds"],
                 "collision_model and Kds require hybrid_helmholtz" );
    if ( node["coulomb_log_model"] )
    {
        const auto name = node["coulomb_log_model"].as<std::string>();
        require( name == "spitzer_flash" || name == "quantum_laser",
                 "unknown coulomb_log_model" );
        c.coulomb_log_model = name == "spitzer_flash"
                                  ? CoulombLog::Spitzer
                                  : CoulombLog::QuantumLaser;
    }
    read( node, "coulomb_log_min", c.coulomb_log_min );
    read( node, "cell_wall_thickness_frac", c.cell_wall_thickness_frac );
    read( node, "power_cutoff_fraction", c.power_cutoff_fraction );
    read( node, "max_steps_per_launch", c.max_steps_per_launch );
    read( node, "max_steps_per_ray", c.max_steps_per_ray );
    read( node, "max_global_hops", c.max_global_hops );
    read( node, "dt_heating_cfl", c.dt_heating_cfl );
    read( node, "max_source_substeps", c.max_source_substeps );
    read( node, "coupling", c.coupling );
    read( node, "hydro_scheme", c.hydro_scheme );
    require( c.hydro_scheme == "configured" || c.hydro_scheme == "pcm_hlle",
             "hydro_scheme must be configured or pcm_hlle" );
    read( node, "device_aware_mpi", c.device_aware_mpi );
    require( c.coupling == "lie" || c.coupling == "strang_midpoint",
             "coupling must be lie or strang_midpoint" );
    if ( const auto metal = node["metal_optics"] )
    {
#if !defined( HELIOSK_MODEL_TWO_PHASE ) || HELIOSK_DIM != 2
        throw std::runtime_error(
            "laser.metal_optics requires the 2D two_phase model" );
#endif
        require( metal.IsMap() && metal["model"] &&
                     metal["model"].as<std::string>() == "fresnel",
                 "metal_optics.model must be fresnel" );
        c.metal_optics.enabled = true;
        read( metal, "refractive_index", c.metal_optics.refractive_index );
        read( metal, "extinction_coefficient",
              c.metal_optics.extinction_coefficient );
        read( metal, "wavelength", c.metal_optics.wavelength );
        positive( c.metal_optics.refractive_index,
                  "metal_optics.refractive_index" );
        positive( c.metal_optics.extinction_coefficient,
                  "metal_optics.extinction_coefficient" );
        positive( c.metal_optics.wavelength, "metal_optics.wavelength" );
    }
    positive( c.coulomb_log_min, "coulomb_log_min" );
    require( c.cell_wall_thickness_frac > 0.0 &&
                 c.cell_wall_thickness_frac < 1.0e-3,
             "cell_wall_thickness_frac must lie in (0, 1e-3)" );
    require( c.power_cutoff_fraction >= 0.0 && c.power_cutoff_fraction < 1.0,
             "power_cutoff_fraction must lie in [0,1)" );
    require( c.dt_heating_cfl > 0.0 && c.dt_heating_cfl <= 0.25,
             "dt_heating_cfl must lie in (0,0.25]" );
    require( c.max_steps_per_launch > 0 && c.max_steps_per_ray > 0 &&
                 c.max_global_hops > 0 && c.max_source_substeps > 0,
             "iteration limits must be positive" );
    if ( const auto a = node["amr_refinement"] )
    {
        read( a, "track_critical_surface", c.track_critical_surface );
        if ( a["ne_nc_range"] )
        {
            std::array<Scalar, 2> range;
            sequence( a, "ne_nc_range", range );
            c.refine_low = range[0];
            c.refine_high = range[1];
        }
        read( a, "deposition_threshold", c.deposition_refine_threshold );
        require( c.refine_low >= 0.0 && c.refine_high > c.refine_low &&
                     std::isfinite( c.refine_high ),
                 "invalid ne_nc_range" );
        require( c.deposition_refine_threshold >= 0.0 &&
                     std::isfinite( c.deposition_refine_threshold ),
                 "deposition_threshold must be nonnegative" );
    }
    if ( const auto d = node["diagnostics"] )
    {
        read( d, "write_silo_fields", c.write_silo_fields );
        read( d, "write_ray_paths_every", c.write_ray_paths_every );
        read( d, "max_path_points", c.max_path_points );
        read( d, "summary_csv", c.summary_csv );
        require( c.write_ray_paths_every >= 0 && c.max_path_points >= 2,
                 "invalid ray path sampling limits" );
    }
    parseBeams( node, c );
    for ( std::size_t i = 0; i < c.beams.size(); ++i )
    {
        require( !node["beams"][i]["azimuthal_modes"],
                 "azimuthal_modes requires the ins_vof laser coupling" );
        if ( c.metal_optics.enabled )
            require(
                std::abs( c.beams[i].wavelength / c.metal_optics.wavelength -
                          1.0 ) <= 1.0e-6,
                "metal optical constants must match every beam wavelength" );
    }
    return c;
}

//---------------------------------------------------------------------------//
void parseBeams( const YAML::Node& node, LaserSource& c )
{
    using namespace parameters;
    require( node && node.IsMap(), "laser must be a mapping" );
    read( node, "random_seed", c.random_seed );
    c.pulses.clear();
    c.beams.clear();
    require( node["pulses"] && node["pulses"].IsSequence() &&
                 node["pulses"].size() > 0,
             "pulses must be nonempty" );
    std::set<int> pulse_ids;
    for ( const auto& p : node["pulses"] )
    {
        Pulse pulse;
        read( p, "id", pulse.id );
        require( pulse_ids.insert( pulse.id ).second, "duplicate pulse id" );
        read( p, "type", pulse.type );
        const bool normalize = p["energy"] || p["fwhm"];
        if ( normalize )
            require( pulse.type == "gaussian" && p["energy"] && p["fwhm"] &&
                         !p["peak_power"] && !p["sigma"],
                     "Gaussian energy and fwhm must be supplied together "
                     "without peak_power or sigma" );
        if ( pulse.type == "piecewise_linear" )
        {
            const auto points = p["points"];
            require( points && points.IsSequence() && points.size() >= 2,
                     "piecewise pulse requires at least two points" );
            for ( const auto& point : points )
            {
                require( point.IsSequence() && point.size() == 2,
                         "pulse point must be [time,power]" );
                const Scalar t = point[0].as<Scalar>(),
                             power = point[1].as<Scalar>();
                require(
                    std::isfinite( t ) && std::isfinite( power ) &&
                        power >= 0.0 &&
                        ( pulse.points.empty() || t > pulse.points.back()[0] ),
                    "pulse times must increase and powers must be "
                    "finite/nonnegative" );
                pulse.points.push_back( { t, power } );
            }
        }
        else
        {
            require( pulse.type == "flat_top" || pulse.type == "gaussian",
                     "unknown pulse type" );
            read( p, "peak_power", pulse.peak_power );
            read( p, "start", pulse.start );
            if ( normalize )
            {
                const Scalar fwhm = p["fwhm"].as<Scalar>();
                positive( fwhm, "pulse fwhm" );
                pulse.sigma = fwhm / std::sqrt( 8.0 * std::log( 2.0 ) );
                pulse.center = pulse.start + 3.0 * pulse.sigma;
            }
            require( !p["peak_time"] ||
                         ( !p["center"] && pulse.type == "gaussian" ),
                     "peak_time requires a Gaussian pulse without center" );
            read( p, "center", pulse.center );
            read( p, "peak_time", pulse.center );
            if ( normalize && p["peak_time"] && !p["start"] )
                pulse.start = pulse.center - 3.0 * pulse.sigma;
            if ( normalize )
                pulse.end = pulse.center + 3.0 * pulse.sigma;
            read( p, "end", pulse.end );
            read( p, "sigma", pulse.sigma );
            require( std::isfinite( pulse.start ) &&
                         std::isfinite( pulse.end ) && pulse.end > pulse.start,
                     "pulse end must exceed start" );
            positive( pulse.sigma, "pulse sigma" );
            require( std::isfinite( pulse.center ),
                     "pulse center must be finite" );
            if ( normalize )
            {
                // Normalize over the actual support, including clipped tails.
                const Scalar energy = p["energy"].as<Scalar>();
                positive( energy, "pulse energy" );
                pulse.peak_power = 1.0;
                const Scalar duration =
                    pulse.integral( pulse.start, pulse.end );
                positive( duration, "integrated Gaussian duration" );
                pulse.peak_power = energy / duration;
                positive( pulse.peak_power, "normalized peak_power" );
            }
            require( std::isfinite( pulse.peak_power ) &&
                         pulse.peak_power >= 0.0,
                     "peak_power must be nonnegative" );
        }
        c.pulses.push_back( pulse );
    }
    require( node["beams"] && node["beams"].IsSequence() &&
                 node["beams"].size() > 0,
             "beams must be nonempty" );
    std::set<int> beam_ids;
    for ( const auto& b : node["beams"] )
    {
        Beam beam;
        read( b, "id", beam.id );
        read( b, "pulse_id", beam.pulse_id );
        require( beam_ids.insert( beam.id ).second &&
                     pulse_ids.count( beam.pulse_id ),
                 "duplicate beam id or missing pulse id" );
        read( b, "wavelength", beam.wavelength );
        read( b, "num_rays", beam.num_rays );
        positive( beam.wavelength, "wavelength" );
        require( beam.num_rays > 0 && beam.num_rays <= 10000000,
                 "num_rays must lie in [1,10000000]" );
        read( b, "grid_type", beam.grid_type );
        read( b, "profile", beam.profile );
        read( b, "super_gaussian_exp", beam.super_gaussian_exp );
        positive( beam.super_gaussian_exp, "super_gaussian_exp" );
        require( beam.grid_type == "uniform_1d" || beam.grid_type == "square" ||
                     beam.grid_type == "radial" ||
                     beam.grid_type == "statistical",
                 "unknown grid_type" );
        if constexpr ( Dim == 3 )
        {
            require( beam.grid_type != "uniform_1d",
                     "3D beams require square/radial/statistical sampling" );
            const int side = static_cast<int>( std::sqrt( beam.num_rays ) );
            require( beam.grid_type != "square" || side * side == beam.num_rays,
                     "square sampling requires a perfect-square num_rays" );
        }
        if constexpr ( Dim == 2 )
            require( beam.grid_type == "uniform_1d" ||
                         beam.grid_type == "statistical",
                     "2D beams require uniform_1d/statistical sampling" );
        require( beam.profile == "uniform" || beam.profile == "gaussian" ||
                     beam.profile == "super_gaussian",
                 "unknown beam profile" );
        sequence( b, "lens_position", beam.lens_position );
        sequence( b, "target_position", beam.target_position );
        sequence( b, "lens_semi_axes", beam.lens_semi_axes );
        sequence( b, "target_semi_axes", beam.target_semi_axes );
        beam.decay_radii = beam.target_semi_axes;
        sequence( b, "decay_radii", beam.decay_radii, false );
        Scalar length2 = 0.0;
        for ( std::size_t d = 0; d < Dim; ++d )
            length2 +=
                std::pow( beam.lens_position[d] - beam.target_position[d], 2 );
        positive( length2, "lens-target distance squared" );
        for ( std::size_t d = 0; d < Dim - 1; ++d )
        {
            require( beam.lens_semi_axes[d] >= 0.0 &&
                         beam.target_semi_axes[d] >= 0.0,
                     "beam semi-axes must be nonnegative" );
            if ( beam.profile != "uniform" )
                positive( beam.decay_radii[d], "decay_radii" );
        }
        c.beams.push_back( beam );
    }
    std::size_t total_rays = 0;
    for ( const auto& beam : c.beams )
        total_rays += beam.num_rays;
    require( total_rays <= 10000000, "total beam ray count exceeds 10000000" );
}
} // namespace laser
} // namespace heliosk

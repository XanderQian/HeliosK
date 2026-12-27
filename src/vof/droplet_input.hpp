//---------------------------------------------------------------------------//
/*!
  \file droplet_input.hpp
  \brief SI inputs for the three-dimensional post-impulse two-phase model.
*/
#ifndef HELIOSK_VOF_DROPLET_INPUT_HPP
#define HELIOSK_VOF_DROPLET_INPUT_HPP

#include <algorithm>
#include <array>
#include <cmath>
#include <initializer_list>
#include <stdexcept>
#include <string>
#include <string_view>

#include <yaml-cpp/yaml.h>

#include "amr/amr_config.hpp"
#include "io/checkpoint.hpp"
#include "io/plot_schedule.hpp"
#include "laser/ablation_pressure.hpp"
#include "laser/laser_source.hpp"
#include "laser/surface_absorption.hpp"
#include "linear_solver/elliptic_operator.hpp"
#include "vof/initial_condition.hpp"
#include "vof/sheet_geometry.hpp"

namespace heliosk
{
namespace vof
{

struct DropletInput : io::CheckpointSchedule
{
    std::array<Scalar, 3> low, high;
    std::array<int, 3> cells, blocks;
    Cabana::Grid::AdaptiveBlockOrder order =
        Cabana::Grid::AdaptiveBlockOrder::Morton;
    std::array<bool, 3> periodic{};
    PhaseProperties properties;
    InitialCondition drop;
    GeometryConfig geometry;
    laser::LaserSource illumination;
    laser::SurfaceAbsorption optical_surface;
    laser::AblationPressure ablation;
    linear::MultigridOptions multigrid;
    Scalar end, max_dt, cfl, tolerance;
    int max_steps, iterations, level, interval, fragment_interval,
        geometry_interval;
    io::SiloConfig output;
    bool fragments;

    //! Four height-function layers, a donor and the maximum front travel.
    int padding() const
    {
        return 5 + static_cast<int>( std::ceil( cfl * interval ) );
    }
};

//---------------------------------------------------------------------------//
inline void checkKeys( const YAML::Node& node, const std::string& section,
                       std::initializer_list<std::string_view> keys )
{
    if ( !node.IsMap() )
        throw std::invalid_argument( "Expected a mapping in " + section );
    for ( const auto& item : node )
    {
        const auto key = item.first.as<std::string>();
        if ( std::ranges::find( keys, key ) == keys.end() )
            throw std::invalid_argument( "Unknown " + section +
                                         " key: " + key );
    }
}

//---------------------------------------------------------------------------//
inline DropletInput readDropletInput( const YAML::Node& root )
{
    checkKeys( root, "ins_vof",
               { "mesh", "amr", "phases", "droplet", "time", "projection",
                 "output", "laser", "ablation", "restart", "checkpoint" } );
    const auto mesh = root["mesh"], amr = root["amr"], phases = root["phases"];
    const auto drop = root["droplet"], time = root["time"],
               projection = root["projection"];
    const auto output = root["output"];
    checkKeys( mesh, "mesh",
               { "low_corner", "high_corner", "num_cells", "periodic" } );
    checkKeys( amr, "amr",
               { "enable", "max_level", "order", "block_cells",
                 "regrid_interval", "geometry" } );
    checkKeys( phases, "phases",
               { "rho_liquid", "rho_gas", "mu_liquid", "mu_gas", "sigma" } );
    checkKeys( drop, "droplet",
               { "center", "radius", "length", "velocity", "propulsion",
                 "width", "degree", "mode", "perturbation", "waves",
                 "modulation" } );
    checkKeys( time, "time",
               { "end", "max_dt", "max_steps", "cfl", "segment_steps",
                 "segment_time", "segment_wall_time" } );
    checkKeys(
        projection, "projection",
        { "tolerance", "max_iterations", "solver", "preconditioner", "mlmg" } );
    checkKeys( output, "output",
               { "directory", "plot_interval", "format", "merge_blocks",
                 "asynchronous", "fragments", "fragment_interval",
                 "geometry_interval", "checkpoint_interval",
                 "checkpoint_keep" } );
    DropletInput cfg{};
    cfg.readCheckpoints( root );
    cfg.low = mesh["low_corner"].as<std::array<Scalar, 3>>();
    cfg.high = mesh["high_corner"].as<std::array<Scalar, 3>>();
    cfg.cells = mesh["num_cells"].as<std::array<int, 3>>();
    if ( mesh["periodic"] )
        cfg.periodic = mesh["periodic"].as<std::array<bool, 3>>();
    if ( amr["order"] )
        cfg.order = heliosk::amr::blockOrder( amr["order"].as<std::string>() );
    cfg.blocks = amr["block_cells"].as<std::array<int, 3>>();
    cfg.level = amr["enable"].as<bool>() ? amr["max_level"].as<int>() : 0;
    cfg.interval = amr["regrid_interval"].as<int>( 4 );
    if ( const auto controls = amr["geometry"] )
    {
        checkKeys( controls, "amr.geometry",
                   { "axis", "interface_level", "film_cells", "rim_cells",
                     "ligament_cells", "neck_cells", "structure_level",
                     "hysteresis", "pre_refine_thickness", "film_level",
                     "rim_level", "ligament_level", "neck_level",
                     "predictive" } );
        auto& geometry = cfg.geometry;
        geometry.enabled = true;
        const auto axis = controls["axis"].as<std::string>( "z" );
        geometry.axis = axis == "x"   ? 0
                        : axis == "y" ? 1
                        : axis == "z" ? 2
                                      : -1;
        geometry.interface_level =
            controls["interface_level"].as<int>( std::max( 0, cfg.level - 1 ) );
        geometry.film_cells =
            controls["film_cells"].as<int>( geometry.film_cells );
        geometry.rim_cells =
            controls["rim_cells"].as<int>( geometry.rim_cells );
        geometry.ligament_cells =
            controls["ligament_cells"].as<int>( geometry.ligament_cells );
        geometry.neck_cells =
            controls["neck_cells"].as<int>( geometry.neck_cells );
        geometry.structure_level =
            controls["structure_level"].as<int>( geometry.structure_level );
        geometry.film_level = controls["film_level"].as<int>( -1 );
        geometry.rim_level = controls["rim_level"].as<int>( -1 );
        geometry.ligament_level = controls["ligament_level"].as<int>( -1 );
        geometry.neck_level = controls["neck_level"].as<int>( -1 );
        geometry.predictive = controls["predictive"].as<bool>( false );
        for ( int limit : { geometry.structure_level, geometry.film_level,
                            geometry.rim_level, geometry.ligament_level,
                            geometry.neck_level } )
            if ( limit != -1 &&
                 ( limit < geometry.interface_level || limit > cfg.level ) )
                throw std::invalid_argument(
                    "Geometry level limits must be -1 or between "
                    "interface_level and max_level" );
        geometry.pre_refine_thickness =
            controls["pre_refine_thickness"].as<Scalar>( 0 );
        if ( !std::isfinite( geometry.pre_refine_thickness ) ||
             geometry.pre_refine_thickness < 0 ||
             ( geometry.pre_refine_thickness > 0 &&
               geometry.structure_level == geometry.interface_level ) )
            throw std::invalid_argument(
                "pre_refine_thickness must be finite and nonnegative, "
                "and needs a level above interface_level when enabled" );
        if ( geometry.neck_cells < 0 ||
             ( geometry.neck_cells > 0 &&
               geometry.neck_cells < geometry.ligament_cells ) )
            throw std::invalid_argument(
                "amr.geometry needs neck_cells = 0 or >= ligament_cells" );
        geometry.hysteresis =
            controls["hysteresis"].as<Scalar>( geometry.hysteresis );
        if ( geometry.axis < 0 || geometry.interface_level < 0 ||
             geometry.interface_level >= cfg.level || geometry.film_cells < 1 ||
             geometry.rim_cells < 1 || geometry.ligament_cells < 1 ||
             !std::isfinite( geometry.hysteresis ) || geometry.hysteresis < 1 )
            throw std::invalid_argument(
                "amr.geometry requires an x/y/z axis, 0 <= interface_level < "
                "max_level, positive cell counts and hysteresis >= 1" );
    }
    cfg.properties = {
        phases["rho_liquid"].as<Scalar>(), phases["rho_gas"].as<Scalar>(),
        phases["mu_liquid"].as<Scalar>(), phases["mu_gas"].as<Scalar>(),
        phases["sigma"].as<Scalar>() };
    auto& ic = cfg.drop;
    ic.center = drop["center"].as<std::array<Scalar, 3>>();
    ic.radius = drop["radius"].as<Scalar>();
    if ( drop["velocity"] )
        ic.velocity = drop["velocity"].as<std::array<Scalar, 3>>();
    ic.length = drop["length"].as<Scalar>( 0 );
    ic.waves = drop["waves"].as<int>( 0 );
    ic.modulation = drop["modulation"].as<Scalar>( 0 );
    ic.propulsion = drop["propulsion"].as<Scalar>( 0 );
    ic.width = drop["width"].as<Scalar>( ic.width );
    ic.degree = drop["degree"].as<int>( ic.degree );
    ic.mode = drop["mode"].as<int>( ic.mode );
    ic.perturbation = drop["perturbation"].as<Scalar>( 0 );
    cfg.end = time["end"].as<Scalar>();
    cfg.max_dt = time["max_dt"].as<Scalar>( cfg.end );
    cfg.max_steps = time["max_steps"].as<int>( 100000 );
    cfg.cfl = time["cfl"].as<Scalar>( 0.4 );
    cfg.tolerance = projection["tolerance"].as<Scalar>( 1.e-11 );
    cfg.iterations = projection["max_iterations"].as<int>( 1000 );
    if ( projection["solver"] &&
         projection["solver"].as<std::string>() != "pcg" )
        throw std::invalid_argument( "projection.solver must be pcg" );
    auto& mg = cfg.multigrid;
    if ( const auto method = projection["preconditioner"] )
    {
        const auto preconditioner = method.as<std::string>();
        mg.enabled = preconditioner == "mlmg";
        if ( !mg.enabled && preconditioner != "default" )
            throw std::invalid_argument(
                "projection.preconditioner must be default or mlmg" );
    }
    if ( const auto cycle = projection["mlmg"] )
    {
        if ( !mg.enabled )
            throw std::invalid_argument(
                "projection.mlmg requires projection.preconditioner = mlmg" );
        checkKeys( cycle, "projection.mlmg",
                   { "cycle", "pre_smooth", "post_smooth", "smoother",
                     "prolongation", "bottom_solver", "cuda_graph" } );
        if ( ( cycle["cycle"] && cycle["cycle"].as<std::string>() != "V" ) ||
             ( cycle["bottom_solver"] &&
               cycle["bottom_solver"].as<std::string>() != "direct" ) )
            throw std::invalid_argument(
                "projection.mlmg requires a V cycle with direct bottom solve" );
        if ( cycle["pre_smooth"] )
            mg.sweeps = cycle["pre_smooth"].as<int>();
        if ( mg.sweeps < 1 || ( cycle["post_smooth"] &&
                                cycle["post_smooth"].as<int>() != mg.sweeps ) )
            throw std::invalid_argument(
                "PCG requires equal positive pre_smooth and post_smooth" );
        const auto smoother = cycle["smoother"]
                                  ? cycle["smoother"].as<std::string>()
                                  : "weighted_jacobi";
        if ( smoother == "chebyshev" )
            mg.smoother = linear::Relaxation::Chebyshev;
        else if ( smoother != "weighted_jacobi" )
            throw std::invalid_argument( "projection.mlmg.smoother must be "
                                         "weighted_jacobi or chebyshev" );
        const auto transfer = cycle["prolongation"]
                                  ? cycle["prolongation"].as<std::string>()
                                  : "smoothed";
        if ( transfer == "constant" )
            mg.prolongation = linear::Prolongation::Constant;
        else if ( transfer != "smoothed" )
            throw std::invalid_argument(
                "projection.mlmg.prolongation must be constant or smoothed" );
        if ( cycle["cuda_graph"] )
            mg.cuda_graph = cycle["cuda_graph"].as<bool>();
    }
    cfg.output.output_dir = output["directory"].as<std::string>();
    cfg.output.plot_interval = output["plot_interval"].as<int>( 0 );
    const auto format = output["format"].as<std::string>( "silo" );
    if ( format == "hdf5" )
        cfg.output.format = io::PlotFormat::Hdf5;
    else if ( format != "silo" )
        throw std::invalid_argument( "output.format must be silo or hdf5" );
    cfg.output.merge_blocks = output["merge_blocks"].as<bool>( false );
    cfg.output.asynchronous = output["asynchronous"].as<bool>( false );
    cfg.fragment_interval =
        output["fragment_interval"].as<int>( cfg.output.plot_interval );
    cfg.geometry_interval =
        output["geometry_interval"].as<int>( cfg.output.plot_interval );
    if ( cfg.geometry_interval < 0 ||
         ( output["geometry_interval"] && cfg.geometry_interval > 0 &&
           !cfg.geometry.enabled ) )
        throw std::invalid_argument(
            "Positive output.geometry_interval requires amr.geometry, negative "
            "intervals are invalid" );
    cfg.fragments = output["fragments"].as<bool>( true );

    auto positive = []( Scalar a ) { return a > 0 && std::isfinite( a ); };
    const auto beam = root["laser"];
    if ( beam )
    {
        checkKeys( beam, "laser",
                   { "enabled", "coupling", "surface", "latitudes", "azimuths",
                     "random_seed", "pulses", "beams" } );
        cfg.illumination.enabled = beam["enabled"].as<bool>( true );
    }
    if ( cfg.illumination.enabled )
    {
        if ( beam["coupling"].as<std::string>() != "pressure_impulse" ||
             ic.length != 0 || ic.waves != 0 || ic.modulation != 0 ||
             ic.propulsion != 0 || ic.perturbation != 0 ||
             !positive( ic.radius ) )
            throw std::invalid_argument(
                "Laser impulse requires an initially spherical drop without "
                "prescribed driving" );
        laser::parseBeams( beam, cfg.illumination );
        const auto surface = beam["surface"].as<std::string>( "sphere" );
        auto& grid = cfg.optical_surface;
        grid.use_plic = surface == "plic";
        grid.latitudes = beam["latitudes"].as<int>( grid.latitudes );
        grid.azimuths = beam["azimuths"].as<int>( grid.azimuths );
        if ( ( surface != "sphere" && !grid.use_plic ) || ic.degree < 2 ||
             ic.degree > droplet::SurfaceImpulse::max_degree ||
             grid.latitudes < 2 * ic.degree || grid.latitudes > 512 ||
             grid.azimuths < 2 * ic.degree + 1 || grid.azimuths > 1024 )
            throw std::invalid_argument(
                "Invalid laser surface or spherical resolution" );
        const auto model = root["ablation"];
        checkKeys( model, "ablation",
                   { "model", "absorptance", "reference_intensity",
                     "reference_pressure", "exponent", "impulse_modes",
                     "impulse_axis" } );
        auto modes = [&]( const YAML::Node& list )
        {
            std::vector<laser::AzimuthalMode> result;
            if ( !list )
                return result;
            if ( !list.IsSequence() )
                throw std::invalid_argument(
                    "Expected a list of azimuthal modes" );
            Scalar bound = 0;
            for ( const auto& entry : list )
            {
                checkKeys( entry, "azimuthal mode",
                           { "m", "amplitude", "phase" } );
                if ( !entry["m"] || !entry["amplitude"] )
                    throw std::invalid_argument(
                        "Azimuthal modes require m and amplitude" );
                const int m = entry["m"].as<int>();
                const Scalar amplitude = entry["amplitude"].as<Scalar>();
                const Scalar phase =
                    entry["phase"] ? entry["phase"].as<Scalar>() : 0;
                bound += std::abs( amplitude );
                if ( m < 1 || m > ic.degree || !( bound <= 1 ) ||
                     !std::isfinite( phase ) )
                    throw std::invalid_argument(
                        "Require 1 <= m <= droplet.degree, finite phase and "
                        "sum of absolute amplitudes <= 1" );
                result.push_back( { m, amplitude, phase } );
            }
            return result;
        };
        auto& beams = cfg.illumination.beams;
        for ( std::size_t i = 0; i < beams.size(); ++i )
        {
            auto& light = beams[i];
            light.azimuthal_modes =
                modes( beam["beams"][i]["azimuthal_modes"] );
            for ( const auto& mode : light.azimuthal_modes )
                if ( light.num_rays < 2 * mode.m + 1 )
                    throw std::invalid_argument(
                        "Azimuthal modes need at least 2m+1 beam samples" );
            if ( !light.azimuthal_modes.empty() &&
                 ( light.target_semi_axes[0] <= 0 ||
                   light.target_semi_axes[1] <= 0 ) )
                throw std::invalid_argument(
                    "Azimuthal modes require a finite target spot" );
        }
        grid.absorptance = model["absorptance"].as<Scalar>();
        auto& law = cfg.ablation;
        law.impulse_modes = modes( model["impulse_modes"] );
        auto& axis = law.impulse_axis;
        if ( const auto direction = model["impulse_axis"] )
        {
            if ( !direction.IsSequence() || direction.size() != 3 )
                throw std::invalid_argument(
                    "impulse_axis needs three components" );
            axis = direction.as<std::array<Scalar, 3>>();
        }
        else
            for ( int d = 0; d < 3; ++d )
                axis[d] = beams.front().target_position[d] -
                          beams.front().lens_position[d];
        const Scalar norm = std::hypot( axis[0], axis[1], axis[2] );
        if ( !positive( norm ) )
            throw std::invalid_argument(
                "impulse_axis must be finite and nonzero" );
        for ( auto& a : axis )
            a /= norm;
        law.reference_intensity = model["reference_intensity"].as<Scalar>();
        law.reference_pressure = model["reference_pressure"].as<Scalar>();
        law.exponent = model["exponent"].as<Scalar>();
        if ( model["model"].as<std::string>() != "empirical" ||
             !( grid.absorptance >= 0 && grid.absorptance <= 1 ) ||
             !positive( law.reference_intensity ) ||
             !positive( law.reference_pressure ) || !positive( law.exponent ) )
            throw std::invalid_argument(
                "Invalid surface absorption or ablation parameters" );
    }
    else if ( root["ablation"] )
        throw std::invalid_argument( "Ablation requires an enabled laser" );
    const auto& l = cfg.properties;
    if ( !positive( l.rho_liquid ) || !positive( l.rho_gas ) ||
         !std::isfinite( l.mu_liquid + l.mu_gas + l.sigma ) ||
         l.mu_liquid < 0 || l.mu_gas < 0 || l.sigma < 0 )
        throw std::invalid_argument( "Invalid phase properties" );
    if ( !positive( cfg.end ) || !positive( cfg.max_dt ) ||
         !positive( cfg.cfl ) || cfg.cfl > 0.5 || cfg.max_steps <= 0 ||
         cfg.iterations <= 0 || !positive( cfg.tolerance ) ||
         cfg.tolerance > 1.e-6 || cfg.interval <= 0 || cfg.level < 0 ||
         cfg.level > 16 || cfg.output.plot_interval < 0 ||
         cfg.fragment_interval < 0 || cfg.output.output_dir.empty() )
        throw std::invalid_argument(
            "Invalid time, projection, AMR or output parameters" );
    for ( int d = 0; d < 3; ++d )
    {
        const Scalar extent = cfg.high[d] - cfg.low[d];
        if ( mg.enabled && cfg.blocks[d] % 2 )
            throw std::invalid_argument(
                "MLMG requires even amr.block_cells in every dimension" );
        if ( !positive( extent ) || cfg.blocks[d] < 8 ||
             cfg.cells[d] < cfg.blocks[d] || cfg.cells[d] % cfg.blocks[d] ||
             ( cfg.level && cfg.blocks[d] % 2 ) ||
             !std::isfinite( ic.center[d] ) ||
             !std::isfinite( ic.velocity[d] ) )
            throw std::invalid_argument(
                "Invalid domain, block dimensions or frame velocity" );
        const Scalar dx = extent / cfg.cells[d];
        if ( std::abs( dx - ( cfg.high[0] - cfg.low[0] ) / cfg.cells[0] ) >
             1.e-12 * dx )
            throw std::invalid_argument( "ins_vof needs cubic cells" );
        if ( d == 0 && ic.waves > 0 )
            continue;
        const Scalar reach = ic.radius * ( 1 + ic.modulation ) +
                             ( d == 0 ? 0.5 * ic.length : 0 );
        if ( ic.center[d] - reach < cfg.low[d] ||
             ic.center[d] + reach > cfg.high[d] )
            throw std::invalid_argument(
                "Initial liquid must fit inside the domain" );
    }
    return cfg;
}

} // namespace vof
} // namespace heliosk
#endif // end HELIOSK_VOF_DROPLET_INPUT_HPP

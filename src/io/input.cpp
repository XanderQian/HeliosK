#include "io/input.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <stdexcept>
#include <vector>

#include <Cabana_Grid.hpp>
#include <yaml-cpp/yaml.h>

#include "case/case_registry.hpp"

namespace heliosk
{
namespace io
{

namespace
{

template <class T, std::size_t N>
void readFixedSequence( const YAML::Node& node, const std::string& key_label,
                        std::array<T, N>& dst )
{
    if ( !node.IsSequence() || node.size() != N )
    {
        throw std::runtime_error( "YAML key '" + key_label + "' must be a " +
                                  std::to_string( N ) + "-element sequence" );
    }
    for ( std::size_t i = 0; i < N; ++i )
        dst[i] = node[i].as<T>();
}

SimulationInput parseNode( const YAML::Node& root )
{
    if ( !root || !root.IsMap() )
        throw std::runtime_error( "YAML root must be a mapping" );

    SimulationInput cfg;

    // 1. Dynamic case selection (initial-condition constants live in
    // src/case/).
    if ( root["case"] )
    {
        if ( root["case"].IsScalar() )
            cfg.case_name = root["case"].as<std::string>();
        else if ( root["case"].IsMap() && root["case"]["name"] )
            cfg.case_name = root["case"]["name"].as<std::string>();
    }
    if ( cfg.case_name.empty() )
        throw std::runtime_error( "Missing required YAML key 'case'" );
    if ( !cases::isKnownCase( cfg.case_name ) )
    {
        throw std::runtime_error( "Unknown case '" + cfg.case_name +
                                  "' in YAML input" );
    }

    // 2. Structured mesh geometry and periodicity.
    if ( const YAML::Node mesh = root["mesh"] )
    {
        if ( mesh["low"] )
            readFixedSequence( mesh["low"], "mesh.low", cfg.low_corner );
        if ( mesh["high"] )
            readFixedSequence( mesh["high"], "mesh.high", cfg.high_corner );
        if ( mesh["ncells"] )
            readFixedSequence( mesh["ncells"], "mesh.ncells", cfg.num_cells );
        if ( mesh["periodic"] )
            readFixedSequence( mesh["periodic"], "mesh.periodic",
                               cfg.periodic );
        if ( mesh["decompose"] )
            readFixedSequence( mesh["decompose"], "mesh.decompose",
                               cfg.decompose );
    }
    for ( std::size_t d = 0; d < Dim; ++d )
    {
        if ( !( std::isfinite( cfg.low_corner[d] ) &&
                std::isfinite( cfg.high_corner[d] ) &&
                cfg.high_corner[d] > cfg.low_corner[d] ) )
        {
            throw std::runtime_error(
                "mesh.high must exceed mesh.low with finite bounds" );
        }
        if ( cfg.num_cells[d] <= 0 )
            throw std::runtime_error( "mesh.ncells entries must be positive" );
    }

    // 3. EOS thermodynamic parameters.
    if ( const YAML::Node eos = root["eos"] )
    {
        [&]<class P>( P& params )
        {
            if constexpr ( requires { params.gamma; } )
            {
                if ( eos["gamma"] )
                    params.gamma = eos["gamma"].as<Scalar>();
            }
        }( cfg.eos_params );
    }
    if ( !EOSType::valid( cfg.eos_params ) )
        throw std::runtime_error(
            "Invalid EOS parameters in YAML section eos" );

    // 3b. Optional Navier-Stokes transport coefficients. Presence of the
    // viscosity section enables the terms unless enable is explicitly false;
    // Euler builds reject the section because they contain no viscous flux
    // instantiation at all.
    if ( const YAML::Node viscosity = root["viscosity"] )
    {
#ifdef HELIOSK_MODEL_NAVIER_STOKES
        {
            bool enabled = true;
            if ( viscosity.IsScalar() )
            {
                enabled = viscosity.as<bool>();
            }
            else if ( viscosity.IsMap() )
            {
                if ( viscosity["enable"] )
                    enabled = viscosity["enable"].as<bool>();
                else if ( viscosity["enabled"] )
                    enabled = viscosity["enabled"].as<bool>();

                if ( viscosity["shear"] )
                    cfg.eos_params.shear_viscosity =
                        viscosity["shear"].as<Scalar>();
                else if ( viscosity["shear_viscosity"] )
                    cfg.eos_params.shear_viscosity =
                        viscosity["shear_viscosity"].as<Scalar>();
                else if ( viscosity["mu"] )
                    cfg.eos_params.shear_viscosity =
                        viscosity["mu"].as<Scalar>();

                if ( viscosity["bulk"] )
                    cfg.eos_params.bulk_viscosity =
                        viscosity["bulk"].as<Scalar>();
                else if ( viscosity["bulk_viscosity"] )
                    cfg.eos_params.bulk_viscosity =
                        viscosity["bulk_viscosity"].as<Scalar>();

                if ( viscosity["prandtl"] )
                    cfg.eos_params.prandtl = viscosity["prandtl"].as<Scalar>();
                else if ( viscosity["prandtl_number"] )
                    cfg.eos_params.prandtl =
                        viscosity["prandtl_number"].as<Scalar>();
            }
            else
            {
                throw std::runtime_error(
                    "YAML key 'viscosity' must be a boolean or a mapping" );
            }

            if ( !( std::isfinite( cfg.eos_params.shear_viscosity ) &&
                    cfg.eos_params.shear_viscosity >= Scalar( 0.0 ) ) )
            {
                throw std::runtime_error(
                    "viscosity.shear must be finite and non-negative" );
            }
            if ( !( std::isfinite( cfg.eos_params.bulk_viscosity ) &&
                    cfg.eos_params.bulk_viscosity >= Scalar( 0.0 ) ) )
            {
                throw std::runtime_error(
                    "viscosity.bulk must be finite and non-negative" );
            }
            if ( !( std::isfinite( cfg.eos_params.prandtl ) &&
                    cfg.eos_params.prandtl >= Scalar( 0.0 ) ) )
            {
                throw std::runtime_error(
                    "viscosity.prandtl must be finite and non-negative" );
            }
            cfg.eos_params.enabled = enabled;
        }
#else
        {
            throw std::runtime_error(
                "YAML section 'viscosity' requires configuring HeliosK with "
                "HELIOSK_MODEL=navier_stokes" );
        }
#endif
    }

    // 4. Boundary conditions (default: periodic on periodic axes, else
    // zero_gradient).
    for ( int d = 0; d < static_cast<int>( Dim ); ++d )
    {
        const auto def_type = cfg.periodic[d] ? boundary::Type::Periodic
                                              : boundary::Type::ZeroGradient;
        cfg.boundaries.setFace( d, 0, def_type );
        cfg.boundaries.setFace( d, 1, def_type );
    }

    if ( const YAML::Node bc = root["boundary"] )
    {
        for ( int side = 0; side < 2; ++side )
        {
            const char* side_key = ( side == 0 ) ? "lo" : "hi";
            if ( bc[side_key] )
            {
                std::array<std::string, Dim> names;
                readFixedSequence( bc[side_key],
                                   std::string( "boundary." ) + side_key,
                                   names );
                for ( int d = 0; d < static_cast<int>( Dim ); ++d )
                {
                    cfg.boundaries.setFace( d, side,
                                            boundary::parseType( names[d] ) );
                }
            }
        }

        constexpr const char* axes[3] = { "x", "y", "z" };
        for ( int d = 0; d < static_cast<int>( Dim ); ++d )
        {
            for ( int side = 0; side < 2; ++side )
            {
                const std::string face_tag =
                    std::string( axes[d] ) + ( side == 0 ? "_lo" : "_hi" );
                if ( bc[face_tag] )
                {
                    cfg.boundaries.setFace(
                        d, side,
                        boundary::parseType( bc[face_tag].as<std::string>() ) );
                }

                const int f = boundary::faceIndex( d, side );
                const std::string prim_key = face_tag + "_prim";
                if ( cfg.boundaries.types[f] == boundary::Type::FixedValue ||
                     bc[prim_key] )
                {
                    if ( !bc[prim_key] )
                    {
                        throw std::runtime_error(
                            "FixedValue boundary requires boundary." +
                            prim_key );
                    }
                    std::array<Scalar, ModelType::PIdx::nprim> prim{};
                    readFixedSequence( bc[prim_key], "boundary." + prim_key,
                                       prim );
                    for ( Scalar v : prim )
                    {
                        if ( !std::isfinite( v ) )
                        {
                            throw std::runtime_error(
                                "boundary." + prim_key +
                                " entries must be finite" );
                        }
                    }
                    if constexpr ( requires { ModelType::PIdx::rho; } )
                    {
                        if ( prim[ModelType::PIdx::rho] <= Scalar( 0.0 ) ||
                             prim[ModelType::PIdx::p] <= Scalar( 0.0 ) )
                        {
                            throw std::runtime_error(
                                "boundary." + prim_key +
                                " requires positive density and pressure" );
                        }
                    }
                    std::array<Scalar, ModelType::CIdx::ncons> cons{};
                    ModelType::primToCons( prim.data(), cons.data(),
                                           cfg.eos_params );
                    cfg.boundaries.setFixedFace( d, side, cons );
                }

                const bool is_no_slip =
                    ( cfg.boundaries.types[f] ==
                          boundary::Type::NoSlipAdiabatic ||
                      cfg.boundaries.types[f] ==
                          boundary::Type::NoSlipIsothermal );
                const std::string velocity_key = face_tag + "_velocity";
                if ( bc[velocity_key] )
                {
                    if ( !is_no_slip )
                    {
                        throw std::runtime_error(
                            "boundary." + velocity_key +
                            " requires a no-slip boundary type" );
                    }
                    std::array<Scalar, Dim> wall_velocity{};
                    readFixedSequence( bc[velocity_key],
                                       "boundary." + velocity_key,
                                       wall_velocity );
                    for ( Scalar v : wall_velocity )
                    {
                        if ( !std::isfinite( v ) )
                        {
                            throw std::runtime_error(
                                "boundary." + velocity_key +
                                " entries must be finite" );
                        }
                    }
                    cfg.boundaries.setWallVelocity( d, side, wall_velocity );
                }

                const std::string temperature_key = face_tag + "_temperature";
                if ( bc[temperature_key] )
                {
                    if ( cfg.boundaries.types[f] !=
                         boundary::Type::NoSlipIsothermal )
                    {
                        throw std::runtime_error(
                            "boundary." + temperature_key +
                            " requires a noslip_isothermal boundary type" );
                    }
                    const Scalar wall_temperature =
                        bc[temperature_key].as<Scalar>();
                    if ( !( std::isfinite( wall_temperature ) &&
                            wall_temperature > Scalar( 0.0 ) ) )
                    {
                        throw std::runtime_error(
                            "boundary." + temperature_key +
                            " must be finite and positive" );
                    }
                    cfg.boundaries.setWallTemperature( d, side,
                                                       wall_temperature );
                }
                if ( cfg.boundaries.types[f] ==
                         boundary::Type::NoSlipIsothermal &&
                     !bc[temperature_key] )
                {
                    throw std::runtime_error(
                        "noslip_isothermal boundary requires boundary." +
                        temperature_key );
                }
            }
        }
    }

    for ( int d = 0; d < static_cast<int>( Dim ); ++d )
    {
        for ( int side = 0; side < 2; ++side )
        {
            const int f = boundary::faceIndex( d, side );
            const bool face_is_periodic =
                ( cfg.boundaries.types[f] == boundary::Type::Periodic );
            if ( face_is_periodic != cfg.periodic[d] )
            {
                throw std::runtime_error(
                    "Boundary periodicity mismatch with mesh.periodic along "
                    "dimension " +
                    std::to_string( d ) );
            }
        }
    }

    // 5. Time integration limits and CFL number.
    const YAML::Node time_node = root["time"] ? root["time"] : root["run"];
    bool has_bound = false;
    if ( time_node )
    {
        if ( time_node["cfl"] )
            cfg.cfl = time_node["cfl"].as<Scalar>();
        if ( time_node["max_time"] )
        {
            cfg.max_time = time_node["max_time"].as<Scalar>();
            has_bound = true;
        }
        else if ( time_node["stop_time"] )
        {
            cfg.max_time = time_node["stop_time"].as<Scalar>();
            has_bound = true;
        }
        if ( time_node["max_steps"] )
        {
            cfg.max_steps = time_node["max_steps"].as<int>();
            has_bound = true;
        }
        else if ( time_node["max_step"] )
        {
            cfg.max_steps = time_node["max_step"].as<int>();
            has_bound = true;
        }
    }
    if ( !has_bound )
    {
        throw std::runtime_error(
            "Specify time.max_time or time.max_steps in YAML input" );
    }
    if ( !( std::isfinite( cfg.cfl ) && cfg.cfl > Scalar( 0.0 ) &&
            cfg.cfl <= Scalar( 1.0 ) ) )
    {
        throw std::runtime_error( "time.cfl must be finite and in (0, 1]" );
    }
    if ( !( std::isfinite( cfg.max_time ) && cfg.max_time >= Scalar( 0.0 ) ) )
    {
        throw std::runtime_error(
            "time.max_time must be finite and non-negative" );
    }
    if ( cfg.max_steps < 0 )
        throw std::runtime_error( "time.max_steps must be non-negative" );

    // 6. Output directory, filename prefix, and plot frequency.
    if ( const YAML::Node out = root["output"] )
    {
        if ( out["dir"] )
            cfg.output.output_dir = out["dir"].as<std::string>();
        else if ( out["output_dir"] )
            cfg.output.output_dir = out["output_dir"].as<std::string>();

        if ( out["prefix"] )
            cfg.output.prefix = out["prefix"].as<std::string>();

        if ( out["plot_interval"] )
            cfg.output.plot_interval = out["plot_interval"].as<int>();
        else if ( out["interval"] )
            cfg.output.plot_interval = out["interval"].as<int>();
        else if ( out["frequency"] )
            cfg.output.plot_interval = out["frequency"].as<int>();

        if ( out["num_groups"] )
            cfg.output.num_groups = out["num_groups"].as<int>();
        if ( out["step_digits"] )
            cfg.output.step_digits = out["step_digits"].as<int>();
    }
    if ( cfg.output.plot_interval > 0 &&
         ( cfg.output.output_dir.empty() || cfg.output.prefix.empty() ) )
    {
        throw std::runtime_error(
            "Enabled plot output requires non-empty output.dir and "
            "output.prefix" );
    }

    // 7. Optional octree block-based AMR configuration (disabled by default).
    if ( const YAML::Node amr_node = root["amr"] )
    {
        if ( amr_node.IsScalar() )
        {
            cfg.amr.enabled = amr_node.as<bool>();
        }
        else if ( amr_node.IsMap() )
        {
            if ( amr_node["enable"] )
                cfg.amr.enabled = amr_node["enable"].as<bool>();
            else if ( amr_node["enabled"] )
                cfg.amr.enabled = amr_node["enabled"].as<bool>();

            if ( amr_node["max_level"] )
                cfg.amr.max_level = amr_node["max_level"].as<int>();
            if ( amr_node["block_cells"] )
            {
                readFixedSequence( amr_node["block_cells"], "amr.block_cells",
                                   cfg.amr.block_cells );
            }
            if ( amr_node["refine_dim"] )
            {
                readFixedSequence( amr_node["refine_dim"], "amr.refine_dim",
                                   cfg.amr.refine_dim );
            }
            if ( amr_node["regrid_interval"] )
            {
                cfg.amr.regrid_interval = amr_node["regrid_interval"].as<int>();
            }
            if ( amr_node["refine_threshold"] )
            {
                cfg.amr.refine_threshold =
                    amr_node["refine_threshold"].as<Scalar>();
            }
            if ( amr_node["derefine_threshold"] )
            {
                cfg.amr.derefine_threshold =
                    amr_node["derefine_threshold"].as<Scalar>();
            }
            if ( amr_node["lohner_eps"] )
                cfg.amr.lohner_eps = amr_node["lohner_eps"].as<Scalar>();
            if ( amr_node["safety_zone"] )
                cfg.amr.safety_zone = amr_node["safety_zone"].as<int>();
        }
        else
        {
            throw std::runtime_error(
                "YAML key 'amr' must be a boolean or a mapping" );
        }
    }

    if ( cfg.amr.enabled )
    {
        if ( cfg.amr.regrid_interval < 0 )
        {
            throw std::runtime_error(
                "amr.regrid_interval must be non-negative" );
        }
        if ( cfg.amr.safety_zone < 0 )
            throw std::runtime_error( "amr.safety_zone must be non-negative" );
        if ( !( std::isfinite( cfg.amr.refine_threshold ) &&
                cfg.amr.refine_threshold > Scalar( 0.0 ) &&
                cfg.amr.refine_threshold < Scalar( 1.0 ) ) )
        {
            throw std::runtime_error(
                "amr.refine_threshold must lie in (0, 1)" );
        }
        if ( !( std::isfinite( cfg.amr.derefine_threshold ) &&
                cfg.amr.derefine_threshold >= Scalar( 0.0 ) &&
                cfg.amr.derefine_threshold <= cfg.amr.refine_threshold ) )
        {
            throw std::runtime_error(
                "amr.derefine_threshold must lie in [0, refine_threshold]" );
        }
        if ( !( std::isfinite( cfg.amr.lohner_eps ) &&
                cfg.amr.lohner_eps > Scalar( 0.0 ) ) )
        {
            throw std::runtime_error( "amr.lohner_eps must be positive" );
        }
        (void)Cabana::Grid::resolveAdaptiveBlockShape<Dim>(
            cfg.num_cells, ReconstructorType::requiredNumGhost(),
            cfg.amr.max_level, cfg.amr.block_cells, cfg.amr.refine_dim );
    }

    // 8. Optional cut-cell immersed boundary geometry & solver settings.
    if ( const YAML::Node ibm_node = root["ibm"] )
    {
        if ( ibm_node.IsScalar() )
        {
            cfg.ibm.enable = ibm_node.as<bool>();
        }
        else if ( ibm_node.IsMap() )
        {
            if ( ibm_node["enable"] )
                cfg.ibm.enable = ibm_node["enable"].as<bool>();
            else if ( ibm_node["enabled"] )
                cfg.ibm.enable = ibm_node["enabled"].as<bool>();

            if ( ibm_node["mix_threshold"] )
                cfg.ibm.mix_threshold = ibm_node["mix_threshold"].as<Scalar>();

            if ( ibm_node["extrapolation_order"] )
            {
                std::string ord =
                    ibm_node["extrapolation_order"].as<std::string>();
                for ( char& ch : ord )
                    ch = static_cast<char>(
                        std::tolower( static_cast<unsigned char>( ch ) ) );
                if ( ord == "constant" )
                    cfg.ibm.extrapolation_order =
                        ibm::ExtrapolationOrder::Constant;
                else if ( ord == "linear" )
                    cfg.ibm.extrapolation_order =
                        ibm::ExtrapolationOrder::Linear;
                else
                    throw std::runtime_error(
                        "ibm.extrapolation_order must be 'constant' or "
                        "'linear'" );
            }

            if ( const YAML::Node stls = ibm_node["stl_surfaces"] )
            {
                if ( !stls.IsSequence() )
                    throw std::runtime_error(
                        "ibm.stl_surfaces must be a sequence" );
                for ( const auto& item : stls )
                {
                    if ( !item.IsMap() || !item["path"] )
                        throw std::runtime_error(
                            "Each ibm.stl_surfaces entry requires 'path'" );
                    ibm::StlSurfaceConfig sc;
                    sc.path = item["path"].as<std::string>();
                    if ( sc.path.empty() )
                        throw std::runtime_error(
                            "ibm.stl_surfaces path must not be empty" );
                    if ( item["scale"] )
                        sc.scale = item["scale"].as<Scalar>();
                    if ( !( std::isfinite( sc.scale ) &&
                            sc.scale != Scalar( 0.0 ) ) )
                        throw std::runtime_error(
                            "ibm.stl_surfaces scale must be finite and "
                            "non-zero" );
                    if ( item["translate"] )
                        readFixedSequence( item["translate"],
                                           "ibm.stl_surfaces.translate",
                                           sc.translate );
                    if ( item["invert"] )
                        sc.invert = item["invert"].as<bool>();
                    if ( item["slice_z"] )
                        sc.slice_z = item["slice_z"].as<Scalar>();
                    if ( item["ray_sign_fallback"] )
                        sc.ray_sign_fallback =
                            item["ray_sign_fallback"].as<bool>();
                    cfg.ibm.stl_surfaces.push_back( sc );
                }
            }

            if ( const YAML::Node sps = ibm_node["spheres"] )
            {
                if ( !sps.IsSequence() )
                    throw std::runtime_error(
                        "ibm.spheres must be a sequence" );
                for ( const auto& item : sps )
                {
                    if ( !item.IsMap() || !item["center"] || !item["radius"] )
                        throw std::runtime_error(
                            "Each ibm.spheres entry requires 'center' and "
                            "'radius'" );
                    ibm::SphereConfig sp;
                    readFixedSequence( item["center"], "ibm.spheres.center",
                                       sp.center );
                    sp.radius = item["radius"].as<Scalar>();
                    if ( !( std::isfinite( sp.radius ) &&
                            sp.radius > Scalar( 0.0 ) ) )
                        throw std::runtime_error(
                            "ibm.spheres radius must be finite and positive" );
                    if ( item["invert"] )
                        sp.invert = item["invert"].as<bool>();
                    cfg.ibm.spheres.push_back( sp );
                }
            }

            if ( const YAML::Node bxs = ibm_node["boxes"] )
            {
                if ( !bxs.IsSequence() )
                    throw std::runtime_error( "ibm.boxes must be a sequence" );
                for ( const auto& item : bxs )
                {
                    if ( !item.IsMap() || !item["low"] || !item["high"] )
                        throw std::runtime_error(
                            "Each ibm.boxes entry requires 'low' and 'high'" );
                    ibm::BoxConfig bx;
                    readFixedSequence( item["low"], "ibm.boxes.low", bx.low );
                    readFixedSequence( item["high"], "ibm.boxes.high",
                                       bx.high );
                    for ( std::size_t d = 0; d < Dim; ++d )
                    {
                        if ( !( std::isfinite( bx.low[d] ) &&
                                std::isfinite( bx.high[d] ) &&
                                bx.high[d] > bx.low[d] ) )
                            throw std::runtime_error(
                                "ibm.boxes high must exceed low" );
                    }
                    if ( item["invert"] )
                        bx.invert = item["invert"].as<bool>();
                    cfg.ibm.boxes.push_back( bx );
                }
            }

            if ( const YAML::Node cys = ibm_node["cylinders"] )
            {
                if ( !cys.IsSequence() )
                    throw std::runtime_error(
                        "ibm.cylinders must be a sequence" );
                for ( const auto& item : cys )
                {
                    if ( !item.IsMap() || !item["center"] || !item["radius"] )
                        throw std::runtime_error(
                            "Each ibm.cylinders entry requires 'center' and "
                            "'radius'" );
                    ibm::CylinderConfig cy;
                    readFixedSequence( item["center"], "ibm.cylinders.center",
                                       cy.center );
                    cy.radius = item["radius"].as<Scalar>();
                    if ( !( std::isfinite( cy.radius ) &&
                            cy.radius > Scalar( 0.0 ) ) )
                        throw std::runtime_error(
                            "ibm.cylinders radius must be positive" );
                    if ( item["axis"] )
                        cy.axis = item["axis"].as<int>();
                    if ( cy.axis < 0 || cy.axis > 2 )
                        throw std::runtime_error(
                            "ibm.cylinders axis must be in [0, 2]" );
                    if ( item["half_height"] )
                        cy.half_height = item["half_height"].as<Scalar>();
                    if ( item["invert"] )
                        cy.invert = item["invert"].as<bool>();
                    cfg.ibm.cylinders.push_back( cy );
                }
            }
        }
        else
        {
            throw std::runtime_error(
                "YAML key 'ibm' must be a boolean or a mapping" );
        }

        if ( !( std::isfinite( cfg.ibm.mix_threshold ) &&
                cfg.ibm.mix_threshold > Scalar( 0.0 ) &&
                cfg.ibm.mix_threshold < Scalar( 1.0 ) ) )
        {
            throw std::runtime_error( "ibm.mix_threshold must lie in (0, 1)" );
        }
    }

#ifdef HELIOSK_MODEL_NAVIER_STOKES
    if ( cfg.eos_params.enabled && cfg.ibm.hasGeometry() )
    {
        throw std::runtime_error(
            "viscous Navier-Stokes fluxes are not yet implemented for "
            "cut-cell IBM geometries" );
    }
#endif

    cfg.laser = laser::parseLaserInput( root, cfg.eos_params.gamma );
    if ( cases::normalizeCaseName( cfg.case_name ) == "laser_droplet" )
    {
        if ( !cfg.laser.enabled || !cfg.laser.droplet.enabled ||
             cfg.laser.plasma.ionization_Z <= 0.0 )
            throw std::runtime_error(
                "laser_droplet requires droplet parameters, enabled laser "
                "and positive ionization_Z" );
        const auto& drop = cfg.laser.droplet;
        for ( std::size_t d = 0; d < Dim; ++d )
            if ( drop.center[d] - drop.radius <= cfg.low_corner[d] ||
                 drop.center[d] + drop.radius >= cfg.high_corner[d] )
                throw std::runtime_error(
                    "droplet must fit strictly inside mesh bounds" );
    }
    if ( cfg.laser.enabled && cfg.ibm.hasGeometry() )
        throw std::runtime_error( "laser: heating cut-cell IBM solids is not "
                                  "supported; use a fluid plasma target" );
#ifdef HELIOSK_MODEL_NAVIER_STOKES
    if ( cfg.laser.enabled && cfg.eos_params.enabled )
        throw std::runtime_error(
            "laser: dimensional SI plasma transport is not implemented by the "
            "R=1 Navier-Stokes closure; disable viscosity" );
#endif
    return cfg;
}

} // namespace

//---------------------------------------------------------------------------//
SimulationInput loadInputFile( const std::string& yaml_path )
{
    return parseNode( YAML::LoadFile( yaml_path ) );
}

//---------------------------------------------------------------------------//
SimulationInput parseInputString( const std::string& yaml_content )
{
    return parseNode( YAML::Load( yaml_content ) );
}

} // namespace io
} // namespace heliosk

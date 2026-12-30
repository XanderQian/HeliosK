#include "io/simulation_input.hpp"
#include "solver/compressible_scheme.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

#include <Cabana_Grid.hpp>
#include <yaml-cpp/yaml.h>

#include "hydro/positivity.hpp"
#include "initial_conditions/flow_cases.hpp"

namespace heliosk
{
namespace io
{

namespace parameters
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

//! Validate the prescribed primitive state before and after conversion.
//! Large kinetic energies can lose the internal energy in a round trip.
auto boundaryState(
    const std::array<Scalar, ModelType::PrimitiveIndex::nprim>& prim,
    const EOSParams& params, const std::string& key )
{
    using P = ModelType::PrimitiveIndex;
    for ( Scalar v : prim )
        if ( !std::isfinite( v ) )
            throw std::runtime_error( key + " entries must be finite" );
#ifdef HELIOSK_MODEL_TWO_PHASE
    const bool valid_pressure = EOSType::admissiblePressure(
        prim[P::alpha], prim[P::p], params, hydro::pressure_min );
#else
    const bool valid_pressure = prim[P::p] > hydro::pressure_min;
#endif
    if ( prim[P::rho] <= hydro::density_min || !valid_pressure )
        throw std::runtime_error( "inadmissible primitive boundary state at " +
                                  key );
    std::array<Scalar, ModelType::ConservedIndex::ncons> cons{};
    ModelType::primToCons( prim.data(), cons.data(), params );
    if ( !hydro::isAdmissibleState<ModelType>( cons.data(), params ) )
        throw std::runtime_error( "inadmissible fixed boundary state at " +
                                  key );
    return cons;
}

//! A face uses either static data or a table evaluated at each RK stage.
void readBoundaryFace( const YAML::Node& bc, SimulationInput& cfg, int d,
                       int side, const std::string& tag )
{
    using boundary::Condition;
    using P = ModelType::PrimitiveIndex;
    auto& faces = cfg.boundaries;
    const int f = boundary::faceIndex( d, side );
    const std::string key = "boundary." + tag;
    const auto fail = [&]( const std::string& message )
    { throw std::runtime_error( key + message ); };
    const auto positive = [&]( Scalar x, const std::string& name )
    {
        if ( !std::isfinite( x ) || x <= 0 )
            fail( name + " must be finite and positive" );
    };
    auto& type = faces.types[f];
    if ( bc[tag] )
        type = boundary::parseCondition( bc[tag].as<std::string>() );
    else if ( bc[tag + "_prim"] && !bc[side == 0 ? "lo" : "hi"] )
        type = Condition::FixedValue;

    const bool wall = type == Condition::MovingWall ||
                      type == Condition::NoSlipAdiabatic ||
                      type == Condition::NoSlipIsothermal;
    const bool total = type == Condition::TotalInlet;
    const bool outlet = type == Condition::PressureOutlet;
    const bool primitive = type == Condition::FixedValue ||
                           type == Condition::SupersonicInlet ||
                           type == Condition::CharacteristicFarfield;
    const auto table = bc[tag + "_profile"];
    const auto sponge = bc[tag + "_sponge"];
#ifdef HELIOSK_MODEL_FEOS
    if ( total || outlet || primitive || wall || table || sponge )
        fail(
            " requires an ideal gas or prescribed thermodynamic state. "
            "FEOS supports zero_gradient, symmetry, wall and periodic faces" );
#elif defined( HELIOSK_MODEL_TWO_PHASE ) ||                                    \
    defined( HELIOSK_MODEL_SHARP_INTERFACE ) ||                                \
    defined( HELIOSK_MODEL_SHARP_CUT_CELL )
    if ( total || outlet || type == Condition::CharacteristicFarfield ||
         type == Condition::SupersonicInlet || type == Condition::MovingWall ||
         table || sponge )
        fail( " requires a single-phase ideal gas" );
#endif

    if ( bc[tag + "_temperature"] )
    {
        if ( type != Condition::NoSlipIsothermal )
            fail( "_temperature requires a noslip_isothermal boundary type" );
        const Scalar temperature = bc[tag + "_temperature"].as<Scalar>();
        positive( temperature, "_temperature" );
        faces.setWallTemperature( d, side, temperature );
    }
    else if ( type == Condition::NoSlipIsothermal )
        fail( "_temperature is required for noslip_isothermal" );

    // The inlet direction is fixed even when the reservoir varies in time.
    auto& data = faces.exterior[f];
    if ( total )
    {
        std::array<Scalar, Dim> direction{};
        direction[d] = side == 0 ? 1 : -1;
        if ( bc[tag + "_direction"] )
            readFixedSequence( bc[tag + "_direction"], key + "_direction",
                               direction );
        Scalar norm = 0;
        for ( Scalar component : direction )
            norm = std::hypot( norm, component );
        if ( !std::isfinite( norm ) ||
             ( side == 0 ? direction[d] : -direction[d] ) <= 0 )
            fail( "_direction must point into the domain" );
        for ( std::size_t m = 0; m < Dim; ++m )
            data[m + 2] = direction[m] / norm;
    }
    else if ( bc[tag + "_direction"] )
        fail( "_direction requires total_inlet" );

    const auto prim = bc[tag + "_prim"];
    const auto velocity = bc[tag + "_velocity"];
    const auto pressure = bc[tag + "_pressure"];
    const auto p0 = bc[tag + "_total_pressure"];
    const auto t0 = bc[tag + "_total_temperature"];
    if ( ( prim && !primitive ) || ( velocity && !wall ) ||
         ( pressure && !outlet ) || ( ( p0 || t0 ) && !total ) )
        fail( " has incompatible prescribed data" );

    const auto validate = [&]( const auto& values )
    {
        if ( total || outlet )
        {
            positive( values[0], total ? "_total_pressure" : "_pressure" );
            if ( total )
                positive( values[1], "_total_temperature" );
        }
        else if ( wall )
        {
            if ( type == Condition::MovingWall && values[d] != 0 )
                fail( " moving_wall requires tangential velocity" );
            for ( std::size_t k = 0; k < Dim; ++k )
                if ( !std::isfinite( values[k] ) )
                    fail( "_velocity entries must be finite" );
        }
        else if ( primitive )
        {
            const auto state =
                boundaryState( values, cfg.eos_params, key + "_prim" );
#if !defined( HELIOSK_MODEL_FEOS ) && !defined( HELIOSK_MODEL_SHARP_CUT_CELL )
            if ( type == Condition::SupersonicInlet )
            {
                const Scalar inward = ( side == 0 ? 1 : -1 ) * values[P::u + d];
                if ( !( inward > std::sqrt( cfg.eos_params.gamma *
                                            values[P::p] / values[P::rho] ) ) )
                    fail( " requires supersonic inward normal velocity" );
            }
#endif
            if ( !table && type != Condition::CharacteristicFarfield )
                faces.fixed_states[f] = state;
        }
    };

    if ( table )
    {
        if ( prim || velocity || pressure || p0 || t0 )
            fail( "_profile conflicts with static data" );
        if ( !( primitive || total || outlet || wall ) || !table.IsSequence() ||
             table.size() < 2 )
            fail( "_profile requires a prescribed boundary and two or more "
                  "rows" );
        const std::size_t count = primitive ? data.size()
                                  : wall    ? Dim
                                  : total   ? 2
                                            : 1;
        auto& profile = faces.profiles[f];
        for ( const auto& row : table )
        {
            if ( !row.IsSequence() || row.size() != count + 1 )
                fail( "_profile row requires time and " +
                      std::to_string( count ) + " values" );
            const Scalar time = row[0].as<Scalar>();
            if ( !std::isfinite( time ) ||
                 ( !profile.empty() && time <= profile.back()[0] ) )
                fail( "_profile times must be finite and strictly increasing" );
            auto values = data;
            auto& entry = profile.emplace_back();
            entry[0] = time;
            for ( std::size_t k = 0; k < count; ++k )
                values[k] = entry[k + 1] = row[k + 1].as<Scalar>();
            validate( values );
#if !defined( HELIOSK_MODEL_FEOS ) && !defined( HELIOSK_MODEL_SHARP_CUT_CELL )
            // Supersonic samples need not give a supersonic interpolation.
            // Check the interior minimum of rho*u_n^2 - gamma*p. Its
            // derivative in the interpolation fraction is a*s^2 + b*s + c.
            if ( type != Condition::SupersonicInlet || profile.size() < 2 )
                continue;
            const auto& prev = profile[profile.size() - 2];
            const Scalar rho = prev[1 + P::rho], u = prev[1 + P::u + d];
            const Scalar drho = values[P::rho] - rho;
            const Scalar du = values[P::u + d] - u;
            const Scalar dp = values[P::p] - prev[1 + P::p];
            const Scalar a = 3 * drho * du * du;
            const Scalar b = 2 * du * ( rho * du + 2 * u * drho );
            const Scalar c =
                u * ( drho * u + 2 * rho * du ) - cfg.eos_params.gamma * dp;
            const Scalar discriminant = b * b - 4 * a * c;
            if ( discriminant <= 0 || ( a == 0 && b <= 0 ) )
                continue;
            const Scalar root = std::sqrt( discriminant );
            const Scalar s =
                b > 0 ? -2 * c / ( b + root ) : ( root - b ) / ( 2 * a );
            if ( s > 0 && s < 1 )
            {
                for ( std::size_t k = 0; k < count; ++k )
                    values[k] = std::lerp( prev[k + 1], values[k], s );
                validate( values );
            }
#endif
        }
    }
    else
    {
        if ( primitive )
        {
            if ( !prim )
                fail( "_prim is required" );
            readFixedSequence( prim, key + "_prim", data );
        }
        if ( total )
        {
            if ( !p0 || !t0 )
                fail( " requires total pressure and total temperature" );
            data[0] = p0.as<Scalar>();
            data[1] = t0.as<Scalar>();
        }
        if ( outlet )
        {
            if ( !pressure )
                fail( "_pressure is required" );
            data[0] = pressure.as<Scalar>();
        }
        if ( wall )
        {
            if ( type == Condition::MovingWall && !velocity )
                fail( "_velocity is required" );
            if ( velocity )
                readFixedSequence( velocity, key + "_velocity",
                                   faces.wall_velocities[f] );
            std::copy_n( faces.wall_velocities[f].begin(), Dim, data.begin() );
        }
        validate( data );
    }
    if ( sponge )
    {
        if ( type == Condition::Periodic || !sponge.IsMap() ||
             !sponge["width"] || !sponge["rate"] || !sponge["prim"] )
            fail( "_sponge needs a physical face, width, rate and prim" );
        const Scalar width = sponge["width"].as<Scalar>();
        const Scalar rate = sponge["rate"].as<Scalar>();
        positive( width, "_sponge.width" );
        positive( rate, "_sponge.rate" );
        if ( width > cfg.high_corner[d] - cfg.low_corner[d] )
            fail( "_sponge.width exceeds domain extent" );
        auto reference = data;
        readFixedSequence( sponge["prim"], key + "_sponge.prim", reference );
        faces.sponge_states[f] =
            boundaryState( reference, cfg.eos_params, key + "_sponge.prim" );
        faces.sponge_rate[f] = rate;
        faces.sponge_width[f] = width;
    }
}

SimulationInput parseNode( const YAML::Node& root )
{
    if ( !root || !root.IsMap() )
        throw std::runtime_error( "YAML root must be a mapping" );

    SimulationInput cfg;

    // 1. Dynamic case selection (initial-condition constants live in
    // src/initial_conditions/).
    if ( root["case"] )
    {
        if ( root["case"].IsScalar() )
            cfg.case_name = root["case"].as<std::string>();
        else if ( root["case"].IsMap() && root["case"]["name"] )
            cfg.case_name = root["case"]["name"].as<std::string>();
    }
    if ( cfg.case_name.empty() )
        throw std::runtime_error( "Missing required YAML key 'case'" );
    if ( !initial_conditions::isKnownCase( cfg.case_name ) )
    {
        throw std::runtime_error( "Unknown case '" + cfg.case_name +
                                  "' in YAML input" );
    }

    // 2. Structured mesh geometry and periodicity.
    if ( const YAML::Node mesh = root["mesh"] )
    {
        const auto coordinates =
            mesh["coordinates"].as<std::string>( "cartesian" );
        cfg.axisymmetric = coordinates == "axisymmetric";
        if ( !cfg.axisymmetric && coordinates != "cartesian" )
            throw std::runtime_error(
                "mesh.coordinates must be cartesian or axisymmetric" );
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

    if ( cfg.axisymmetric &&
         ( Dim != 2 || cfg.low_corner[1] != 0 || cfg.periodic[1] ) )
        throw std::runtime_error( "axisymmetric mesh requires 2D (z,r) with a "
                                  "nonperiodic axis at r=0" );

    // 3. EOS thermodynamic parameters.
#if !defined( HELIOSK_MODEL_FEOS ) && !defined( HELIOSK_MODEL_SHARP_CUT_CELL )
    if ( root["radiation"] || ( root["eos"] && root["eos"]["table"] ) )
        throw std::runtime_error(
            "tabulated radiation hydrodynamics requires HELIOSK_MODEL=feos" );
#endif
#ifdef HELIOSK_MODEL_FEOS
    const auto eos = root["eos"];
    if ( !eos || !eos.IsMap() || !eos["table"] || eos["gamma"] ||
         root["multiphase"] ||
         initial_conditions::normalizeCaseName( cfg.case_name ) !=
             "laser_droplet" )
        throw std::runtime_error(
            "FEOS requires case laser_droplet and eos.table, without gamma or "
            "multiphase data" );
    cfg.eos_table = eos["table"].as<std::string>();
    cfg.eos_params = EOSType::load( cfg.eos_table );
    cfg.radiation = radiation::parseInput( root );
#elif defined( HELIOSK_MODEL_TWO_PHASE ) ||                                    \
    defined( HELIOSK_MODEL_SHARP_INTERFACE ) ||                                \
    defined( HELIOSK_MODEL_SHARP_CUT_CELL )
    if ( initial_conditions::normalizeCaseName( cfg.case_name ) !=
         "two_phase_droplet" )
        throw std::runtime_error(
            "two_phase build requires case: two_phase_droplet" );
    const auto phases = root["multiphase"];
    if ( !phases || !phases.IsMap() )
        throw std::runtime_error( "two_phase requires a multiphase mapping" );
#if defined( HELIOSK_MODEL_SHARP_INTERFACE ) ||                                \
    defined( HELIOSK_MODEL_SHARP_CUT_CELL )
#ifdef HELIOSK_MODEL_SHARP_CUT_CELL
    const std::string expected_method = "sharp_cut_cell";
#else
    const std::string expected_method = "sharp_interface_level_set";
#endif
    if ( !phases["method"] ||
         phases["method"].as<std::string>() != expected_method )
        throw std::runtime_error( "required multiphase.method: " +
                                  expected_method );
    for ( const auto key : { "interface_width", "compression_speed",
                             "compressible_volume_fraction" } )
        if ( phases[key] )
            throw std::runtime_error(
                std::string(
                    "sharp_interface has no diffuse-mixture option: " ) +
                key );
    if ( phases["reinitialization_interval"] )
        cfg.eos_params.reinitialization_interval =
            phases["reinitialization_interval"].as<int>();
    if ( phases["reinitialization_steps"] )
        cfg.eos_params.reinitialization_steps =
            phases["reinitialization_steps"].as<int>();
    if ( phases["reinitialization_cfl"] )
        cfg.eos_params.reinitialization_cfl =
            phases["reinitialization_cfl"].as<Scalar>();
#else
    if ( phases["method"] &&
         phases["method"].as<std::string>() != "conservative_level_set" )
        throw std::runtime_error(
            "multiphase.method must be conservative_level_set" );
#endif
    if ( phases["phase_change"] && phases["phase_change"].as<bool>() )
        throw std::runtime_error(
            "multiphase phase change is not implemented" );
#ifdef HELIOSK_MODEL_SHARP_CUT_CELL
    if ( cfg.eos_params.reinitialization_interval != 1 ||
         cfg.eos_params.reinitialization_steps < 1 )
        throw std::runtime_error( "sharp_cut_cell requires signed-distance "
                                  "reinitialization on every step" );
    if ( cfg.axisymmetric || phases["surface_tension"].as<Scalar>( 0 ) != 0 ||
         phases["capillary_cfl"] )
        throw std::runtime_error(
            "sharp_cut_cell requires Cartesian cells without surface tension" );
#else
    if ( phases["surface_tension"] )
        cfg.eos_params.surface_tension = phases["surface_tension"].as<Scalar>();
    if ( phases["capillary_cfl"] )
        cfg.eos_params.capillary_cfl = phases["capillary_cfl"].as<Scalar>();
    if constexpr ( Dim != 2 )
        if ( cfg.eos_params.surface_tension != 0.0 )
            throw std::runtime_error(
                "nonzero surface tension currently requires HELIOSK_DIM=2" );
#endif
    if ( root["eos"] )
        throw std::runtime_error(
            "two_phase uses multiphase.liquid/gas instead of eos" );
    const auto read_material =
#ifdef HELIOSK_MODEL_SHARP_CUT_CELL
        []( const YAML::Node& node, EOSType::Material& material )
    {
        if ( !node || !node.IsMap() )
            throw std::runtime_error(
                "sharp_cut_cell requires liquid and gas materials" );
        const auto law = node["eos"].as<std::string>( "stiffened_gas" );
        if ( law == "feos" )
        {
            if ( !node["table"] || node["gamma"] || node["pressure_offset"] )
                throw std::runtime_error(
                    "feos requires a table without gamma or pressure_offset" );
            material.law = EOSType::Law::Feos;
            material.table =
                model::eos::Feos::load( node["table"].as<std::string>() );
            return;
        }
        if ( node["table"] || ( law != "ideal_gas" && law != "stiffened_gas" ) )
            throw std::runtime_error(
                "choose ideal_gas, stiffened_gas or feos for each material" );
        material.law = law == "ideal_gas" ? EOSType::Law::IdealGas
                                          : EOSType::Law::StiffenedGas;
#else
        []( const YAML::Node& node, model::StiffenedMaterial& material )
    {
#endif
        if ( !node || !node.IsMap() || !node["gamma"] )
            throw std::runtime_error(
                "each multiphase material requires gamma" );
        material.gamma = node["gamma"].as<Scalar>();
        if ( node["pressure_offset"] )
            material.pressure_offset = node["pressure_offset"].as<Scalar>();
        if ( node["heat_capacity"] )
            material.heat_capacity = node["heat_capacity"].as<Scalar>();
        if ( node["atomic_mass_A"] )
            material.atomic_mass_A = node["atomic_mass_A"].as<Scalar>();
        if ( node["ionization_Z"] )
            material.ionization_Z = node["ionization_Z"].as<Scalar>();
        if ( node["ionization_model"] )
        {
            const auto method = node["ionization_model"].as<std::string>();
            if ( method == "fixed" )
                material.ionization_model = physics::IonizationModel::Fixed;
            else if ( method == "neutral" )
                material.ionization_model = physics::IonizationModel::Neutral;
            else if ( method == "thomas_fermi" )
                material.ionization_model =
                    physics::IonizationModel::ThomasFermi;
            else
                throw std::runtime_error(
                    "unknown multiphase ionization_model" );
        }
        if ( node["atomic_number"] )
            material.atomic_number = node["atomic_number"].as<int>();
        if ( material.ionization_model != physics::IonizationModel::Fixed &&
             node["ionization_Z"] )
            throw std::runtime_error(
                "ionization_Z is only valid with ionization_model: fixed" );
    };
    read_material( phases["liquid"], cfg.eos_params.liquid );
    read_material( phases["gas"], cfg.eos_params.gas );
#ifdef HELIOSK_MODEL_TWO_PHASE
    if ( !phases["interface_width"] )
        throw std::runtime_error(
            "multiphase.interface_width is required in coordinate units" );
    cfg.eos_params.interface_width = phases["interface_width"].as<Scalar>();
    if ( phases["compressible_volume_fraction"] )
        cfg.eos_params.compressible_volume_fraction =
            phases["compressible_volume_fraction"].as<bool>();
    if ( phases["compression_speed"] )
        cfg.eos_params.compression_speed =
            phases["compression_speed"].as<Scalar>();
#endif
    const auto drop = phases["droplet"];
    if ( !drop || !drop.IsMap() || !drop["radius"] || !drop["liquid_density"] ||
         !drop["gas_density"] || !drop["pressure"] || !drop["center"] )
        throw std::runtime_error( "multiphase.droplet requires center, radius, "
                                  "liquid_density, gas_density and pressure" );
    readFixedSequence( drop["center"], "multiphase.droplet.center",
                       cfg.two_phase.center );
    if ( drop["velocity"] )
        readFixedSequence( drop["velocity"], "multiphase.droplet.velocity",
                           cfg.two_phase.velocity );
    if ( drop["strain_rate"] )
        cfg.two_phase.strain_rate = drop["strain_rate"].as<Scalar>();
    if ( !std::isfinite( cfg.two_phase.strain_rate ) )
        throw std::runtime_error(
            "multiphase.droplet.strain_rate must be finite" );
    if constexpr ( Dim != 2 )
        if ( cfg.two_phase.strain_rate != 0.0 )
            throw std::runtime_error(
                "droplet strain currently requires HELIOSK_DIM=2" );
    cfg.two_phase.radius = drop["radius"].as<Scalar>();
    cfg.two_phase.liquid_density = drop["liquid_density"].as<Scalar>();
    cfg.two_phase.gas_density = drop["gas_density"].as<Scalar>();
    cfg.two_phase.pressure = drop["pressure"].as<Scalar>();
#if defined( HELIOSK_MODEL_SHARP_INTERFACE ) ||                                \
    defined( HELIOSK_MODEL_SHARP_CUT_CELL )
    if ( const auto shock = root["incident_shock"] )
    {
        if ( !shock.IsMap() || !shock["mach"] || !shock["x"] )
            throw std::runtime_error( "incident_shock requires mach and x" );
#ifdef HELIOSK_MODEL_SHARP_CUT_CELL
        if ( cfg.eos_params.gas.law == EOSType::Law::Feos )
            throw std::runtime_error(
                "incident_shock requires an ideal or stiffened gas" );
#endif
        cfg.two_phase.shock_mach = shock["mach"].as<Scalar>();
        cfg.two_phase.shock_position = shock["x"].as<Scalar>();
        if ( !( std::isfinite( cfg.two_phase.shock_mach ) &&
                cfg.two_phase.shock_mach > 1 &&
                cfg.two_phase.shock_position > cfg.low_corner[0] &&
                cfg.two_phase.shock_position <
                    cfg.two_phase.center[0] - cfg.two_phase.radius ) )
            throw std::runtime_error( "incident_shock requires Mach > 1 and a "
                                      "front between x_lo and the drop" );
    }
#endif
    for ( Scalar value : { cfg.two_phase.radius, cfg.two_phase.liquid_density,
                           cfg.two_phase.gas_density } )
        if ( !std::isfinite( value ) || value <= 0.0 )
            throw std::runtime_error(
                "multiphase droplet scalars must be finite and positive" );
#ifdef HELIOSK_MODEL_SHARP_CUT_CELL
    if ( !EOSType::valid( cfg.eos_params ) ||
         !cfg.eos_params.liquid.supports( cfg.two_phase.liquid_density,
                                          cfg.two_phase.pressure,
                                          hydro::pressure_min ) ||
         !cfg.eos_params.gas.supports( cfg.two_phase.gas_density,
                                       cfg.two_phase.pressure,
                                       hydro::pressure_min ) )
        throw std::runtime_error(
            "sharp_cut_cell initial state outside the material EOS" );
#elif defined( HELIOSK_MODEL_SHARP_INTERFACE )
    const Scalar jump = ( cfg.axisymmetric ? 2 : 1 ) *
                        cfg.eos_params.surface_tension / cfg.two_phase.radius;
    if ( !EOSType::admissiblePressures( cfg.two_phase.pressure + jump,
                                        cfg.two_phase.pressure, cfg.eos_params,
                                        hydro::pressure_min ) )
        throw std::runtime_error(
            "sharp_interface requires positive p + p_inf in each phase" );
#else
if ( !std::isfinite( cfg.two_phase.pressure ) || cfg.two_phase.pressure <= 0 )
    throw std::runtime_error(
        "multiphase droplet scalars must be finite and positive" );
if ( cfg.eos_params.interface_width >= cfg.two_phase.radius )
    throw std::runtime_error(
        "multiphase.interface_width must be smaller than droplet radius" );
#endif
    for ( std::size_t d = 0; d < Dim; ++d )
        if ( !std::isfinite( cfg.two_phase.center[d] ) ||
             !std::isfinite( cfg.two_phase.velocity[d] ) )
            throw std::runtime_error(
                "multiphase droplet requires finite center/velocity" );
#else
    if ( root["multiphase"] )
        throw std::runtime_error(
            "multiphase input requires HELIOSK_MODEL=two_phase" );
    if ( initial_conditions::normalizeCaseName( cfg.case_name ) ==
         "two_phase_droplet" )
        throw std::runtime_error(
            "two_phase_droplet requires HELIOSK_MODEL=two_phase" );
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
#endif
    if ( !EOSType::valid( cfg.eos_params ) )
        throw std::runtime_error(
#if defined( HELIOSK_MODEL_TWO_PHASE ) ||                                      \
    defined( HELIOSK_MODEL_SHARP_INTERFACE ) ||                                \
    defined( HELIOSK_MODEL_SHARP_CUT_CELL )
            "Invalid multiphase material, interface or capillary parameters" );
#else
            "Invalid EOS parameters in YAML section eos" );
#endif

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
        const auto def_type = cfg.periodic[d]
                                  ? boundary::Condition::Periodic
                                  : boundary::Condition::ZeroGradient;
        cfg.boundaries.setFace( d, 0,
                                cfg.axisymmetric && d == 1
                                    ? boundary::Condition::Symmetry
                                    : def_type );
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
                    cfg.boundaries.setFace(
                        d, side, boundary::parseCondition( names[d] ) );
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
                readBoundaryFace( bc, cfg, d, side, face_tag );
            }
        }
    }

    for ( int d = 0; d < static_cast<int>( Dim ); ++d )
    {
        for ( int side = 0; side < 2; ++side )
        {
            const int f = boundary::faceIndex( d, side );
            const bool face_is_periodic =
                ( cfg.boundaries.types[f] == boundary::Condition::Periodic );
            if ( face_is_periodic != cfg.periodic[d] )
            {
                throw std::runtime_error(
                    "Boundary periodicity mismatch with mesh.periodic along "
                    "dimension " +
                    std::to_string( d ) );
            }
        }
    }

#if defined( HELIOSK_MODEL_TWO_PHASE ) ||                                      \
    defined( HELIOSK_MODEL_SHARP_INTERFACE ) ||                                \
    defined( HELIOSK_MODEL_SHARP_CUT_CELL )
    if ( cfg.axisymmetric &&
         ( cfg.two_phase.center[1] != 0 || cfg.two_phase.velocity[1] != 0 ) )
        throw std::runtime_error( "axisymmetric spherical drops require "
                                  "center[1] = velocity[1] = 0" );
    // A centered symmetry plane may cut a droplet in half. Other boundaries
    // retain the original strictly-contained-droplet requirement.
    for ( int d = 0; d < static_cast<int>( Dim ); ++d )
        for ( int side = 0; side < 2; ++side )
        {
            const Scalar plane =
                side == 0 ? cfg.low_corner[d] : cfg.high_corner[d];
            const Scalar extent =
                cfg.two_phase.center[d] +
                ( side == 0 ? -1.0 : 1.0 ) * cfg.two_phase.radius;
            const bool inside = side == 0 ? extent > plane : extent < plane;
            const bool symmetric =
                cfg.boundaries.types[boundary::faceIndex( d, side )] ==
                    boundary::Condition::Symmetry &&
                cfg.two_phase.center[d] == plane &&
                cfg.two_phase.velocity[d] == 0.0;
            if ( !inside && !symmetric )
                throw std::runtime_error(
                    "multiphase droplet must fit inside the domain or be "
                    "centered on a stationary symmetry plane" );
        }
#endif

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
    if ( !time_node["max_time"] && !time_node["stop_time"] )
        cfg.max_time = std::numeric_limits<Scalar>::max();
    cfg.readCheckpoints( root );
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

        if ( out["format"] )
        {
            const auto format = out["format"].as<std::string>();
            if ( format == "hdf5" )
                cfg.output.format = PlotFormat::Hdf5;
            else if ( format != "silo" )
                throw std::runtime_error(
                    "output.format must be silo or hdf5" );
        }
        if ( out["merge_blocks"] )
            cfg.output.merge_blocks = out["merge_blocks"].as<bool>();
        if ( out["asynchronous"] )
            cfg.output.asynchronous = out["asynchronous"].as<bool>();
        if ( out["num_groups"] )
            cfg.output.num_groups = out["num_groups"].as<int>();
        if ( out["plot_time_interval"] )
            cfg.output.plot_time_interval =
                out["plot_time_interval"].as<double>();
        if ( out["step_digits"] )
            cfg.output.step_digits = out["step_digits"].as<int>();
        if ( out["filename_by_time"] )
            cfg.output.filename_by_time = out["filename_by_time"].as<bool>();
        if ( out["time_digits"] )
            cfg.output.time_digits = out["time_digits"].as<int>();
    }
    if ( cfg.output.time_digits < 0 || cfg.output.time_digits > 17 )
        throw std::runtime_error(
            "output.time_digits must be between 0 and 17" );
    if ( !std::isfinite( cfg.output.plot_time_interval ) ||
         cfg.output.plot_time_interval < 0.0 )
        throw std::runtime_error(
            "output.plot_time_interval must be finite and non-negative" );
    if ( ( cfg.output.plot_interval > 0 ||
           cfg.output.plot_time_interval > 0.0 ) &&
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

            if ( amr_node["cuda_graph"] )
                cfg.amr.cuda_graph = amr_node["cuda_graph"].as<bool>();
            if ( amr_node["order"] )
                cfg.amr.order =
                    amr::blockOrder( amr_node["order"].as<std::string>() );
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
#ifdef HELIOSK_MODEL_TWO_PHASE
        constexpr int halo = two_phase_halo_width;
#elif defined( HELIOSK_MODEL_SHARP_INTERFACE ) ||                              \
    defined( HELIOSK_MODEL_SHARP_CUT_CELL )
        constexpr int halo = sharp_halo_width;
#else
            constexpr int halo = ReconstructorType::requiredNumGhost();
#endif
        (void)Cabana::Grid::resolveAdaptiveBlockShape<Dim>(
            cfg.num_cells, halo, cfg.amr.max_level, cfg.amr.block_cells,
            cfg.amr.refine_dim );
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

    if ( cfg.axisymmetric &&
         ( cfg.ibm.hasGeometry() || cfg.ibm.enable ||
           cfg.boundaries.types[boundary::faceIndex( 1, 0 )] !=
               boundary::Condition::Symmetry ) )
        throw std::runtime_error( "axisymmetric flow requires symmetry at y_lo "
                                  "and no Cartesian cut cells" );

    if ( cfg.boundaries.spongeRate() > 0 && cfg.ibm.hasGeometry() )
        throw std::runtime_error(
            "boundary sponge layers cannot overlap an IBM calculation" );
#ifdef HELIOSK_MODEL_FEOS
    cfg.laser = laser::parseLaserInput( root, 0 );
    const auto& drop = cfg.laser.droplet;
    for ( const auto t : { drop.temperature, drop.ambient_temperature } )
        if ( t < EOSType::minimumTemperature( cfg.eos_params ) ||
             t > EOSType::maximumTemperature( cfg.eos_params ) )
            throw std::runtime_error(
                "initial temperature outside FEOS table" );
#elif defined( HELIOSK_MODEL_SHARP_CUT_CELL )
    cfg.laser = laser::parseLaserInput( root, 0 );
#else
    cfg.laser = laser::parseLaserInput( root, cfg.eos_params.gamma );
#endif
    if ( cfg.axisymmetric && cfg.laser.enabled )
        for ( const auto& beam : cfg.laser.beams )
            if ( beam.lens_position[1] != 0 || beam.target_position[1] != 0 ||
                 !beam.azimuthal_modes.empty() )
                throw std::runtime_error( "axisymmetric beams must be coaxial "
                                          "with no azimuthal modes" );
#if defined( HELIOSK_MODEL_SHARP_INTERFACE ) ||                                \
    defined( HELIOSK_MODEL_SHARP_CUT_CELL )
#ifdef HELIOSK_MODEL_SHARP_CUT_CELL
    if ( cfg.ibm.enable || cfg.ibm.hasGeometry() || cfg.laser.enabled ||
         cfg.boundaries.spongeRate() > 0 )
        throw std::runtime_error( "sharp_cut_cell does not support laser, "
                                  "solid IBM or sponge layers" );
#else
    if ( cfg.ibm.hasGeometry() || cfg.laser.enabled )
        throw std::runtime_error( "sharp_interface currently supports "
                                  "2D inviscid flow without laser or IBM" );
#endif
    for ( auto type : cfg.boundaries.types )
        if ( type != boundary::Condition::Symmetry &&
             type != boundary::Condition::ZeroGradient &&
             type != boundary::Condition::Periodic )
            throw std::runtime_error( "sharp_interface supports symmetry, "
                                      "zero_gradient and periodic boundaries" );
#endif
#ifdef HELIOSK_MODEL_TWO_PHASE
    if ( cfg.ibm.hasGeometry() )
        throw std::runtime_error(
            "two_phase with cut-cell IBM is not implemented" );
    if ( cfg.laser.hydro_scheme != "configured" )
        throw std::runtime_error(
            "two_phase uses coupled HLLC material/level-set fluxes; "
            "laser.hydro_scheme must be configured" );
    for ( auto type : cfg.boundaries.types )
        if ( type == boundary::Condition::NoSlipAdiabatic ||
             type == boundary::Condition::NoSlipIsothermal )
            throw std::runtime_error( "two_phase inviscid model does not "
                                      "support no-slip thermal walls" );
    if ( cfg.laser.enabled )
    {
        for ( const auto name : { "liquid", "gas" } )
        {
            for ( const auto key : { "heat_capacity", "atomic_mass_A" } )
                if ( !phases[name][key] )
                    throw std::runtime_error(
                        "two_phase laser requires explicit heat_capacity, "
                        "atomic_mass_A and an ionization prescription for both "
                        "phases" );
            if ( !phases[name]["ionization_model"] &&
                 !phases[name]["ionization_Z"] )
                throw std::runtime_error(
                    "each phase requires an explicit ionization prescription" );
            const auto& material = std::string( name ) == "liquid"
                                       ? cfg.eos_params.liquid
                                       : cfg.eos_params.gas;
            if ( material.ionization_model == physics::IonizationModel::Fixed &&
                 !phases[name]["ionization_Z"] )
                throw std::runtime_error(
                    "fixed ionization requires ionization_Z" );
        }
    }
#endif
    if ( initial_conditions::normalizeCaseName( cfg.case_name ) ==
         "laser_droplet" )
    {
        if ( !cfg.laser.enabled || !cfg.laser.droplet.enabled )
            throw std::runtime_error(
                "laser_droplet requires droplet parameters and enabled laser" );
#if !defined( HELIOSK_MODEL_FEOS ) && !defined( HELIOSK_MODEL_SHARP_CUT_CELL )
        if ( cfg.laser.plasma.ionization_Z <= 0 )
            throw std::runtime_error(
                "laser_droplet requires positive ionization_Z" );
#endif
        const auto& drop = cfg.laser.droplet;
        for ( std::size_t d = 0; d < Dim; ++d )
            if ( ( cfg.axisymmetric && d == 1
                       ? drop.center[d] != 0
                       : drop.center[d] - drop.radius <= cfg.low_corner[d] ) ||
                 drop.center[d] + drop.radius >= cfg.high_corner[d] )
                throw std::runtime_error(
                    "droplet must fit inside the mesh and be centered on the "
                    "axis in axisymmetric mode" );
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

} // namespace parameters

//---------------------------------------------------------------------------//
SimulationInput loadInputFile( const std::string& yaml_path )
{
    return parameters::parseNode( YAML::LoadFile( yaml_path ) );
}

//---------------------------------------------------------------------------//
SimulationInput parseInputString( const std::string& yaml_text )
{
    return parameters::parseNode( YAML::Load( yaml_text ) );
}

} // namespace io
} // namespace heliosk

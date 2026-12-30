#include "io/compressible_checkpoint.hpp"

#include <ranges>

namespace heliosk
{
namespace io
{
namespace checkpoint
{
//---------------------------------------------------------------------------//
static_assert( sizeof( FlowHeader ) == 80 && sizeof( Scalar ) == 8 &&
               sizeof( FlowMesh::BlockId ) == ( Dim + 1 ) * sizeof( int ) );

//! Record physical values individually, excluding padding and host addresses.
template <class Quantity>
void includeQuantity( std::uint64_t& digest, const Quantity& value )
{
    if constexpr ( std::ranges::range<Quantity> )
    {
        includeQuantity( digest, std::uint64_t( value.size() ) );
        for ( const auto& item : value )
            includeQuantity( digest, item );
    }
    else
    {
        static_assert( std::is_arithmetic_v<Quantity> ||
                       std::is_enum_v<Quantity> );
        digest = checksum( &value, sizeof( value ), digest );
    }
}

std::uint64_t flowIdentity( const FlowMesh& mesh, const SimulationInput& input )
{
    std::uint64_t digest = 14695981039346656037ULL;
    const auto record = [&]( const auto&... values )
    { ( includeQuantity( digest, values ), ... ); };

    const auto& shape = mesh.blockShape();
    record( Dim, ModelType::ConservedIndex::ncons, mesh.axisymmetric(),
            input.low_corner, input.high_corner, input.num_cells,
            input.periodic, shape.block_cells, shape.refine_ratio,
            shape.order );

#ifdef HELIOSK_MODEL_FEOS
    const auto& radiation = input.radiation;
    record( 5, radiation.conduction, radiation.flux_limit,
            radiation.vacuum_density );
    std::ifstream table( input.eos_table, std::ios::binary );
    std::array<char, 65536> samples;
    while ( table )
    {
        table.read( samples.data(), samples.size() );
        digest = checksum( samples.data(), table.gcount(), digest );
    }
    requireAll( mesh.globalGrid()->comm(), table.eof(),
                "Cannot read EOS " + input.eos_table );
#elif defined( HELIOSK_MODEL_SHARP_CUT_CELL )
    const auto& p = input.eos_params;
    record( 6, p.reinitialization_interval, p.reinitialization_steps,
            p.reinitialization_cfl );
    for ( const auto& phase : { p.liquid, p.gas } )
    {
        record( phase.law, phase.gamma, phase.pressure_offset );
        if ( phase.law == EOSType::Law::Feos )
        {
            const auto& t = phase.table;
            record( t.nr, t.nt );
            const auto count = model::eos::Feos::tableEntries( t.nr, t.nt );
            digest = checksum( t.host, sizeof( Scalar ) * count, digest );
        }
    }
#else
    const auto& p = input.eos_params;
    record( p.gamma );
#if defined( HELIOSK_MODEL_SHARP_INTERFACE ) ||                                \
    defined( HELIOSK_MODEL_TWO_PHASE )
    for ( const auto& phase : { p.liquid, p.gas } )
        record( phase.gamma, phase.pressure_offset, phase.heat_capacity,
                phase.atomic_mass_A, phase.ionization_Z, phase.ionization_model,
                phase.atomic_number );
    record( p.surface_tension, p.capillary_cfl );
#ifdef HELIOSK_MODEL_SHARP_INTERFACE
    record( 4, p.reinitialization_interval, p.reinitialization_steps,
            p.reinitialization_cfl );
#else
    record( 3, p.interface_width, p.compression_speed,
            p.compressible_volume_fraction );
#endif
#elif defined( HELIOSK_MODEL_NAVIER_STOKES )
    record( 2, p.enabled, p.shear_viscosity, p.bulk_viscosity, p.prandtl );
#else
    record( 1 );
#endif
#endif

    const auto& bc = input.boundaries;
    record( bc.types, bc.fixed_states, bc.wall_velocities, bc.wall_temperatures,
            bc.exterior, bc.profiles, bc.sponge_width, bc.sponge_rate,
            bc.sponge_states );
    const auto& ibm = input.ibm;
    record( ibm.enable, ibm.mix_threshold, ibm.extrapolation_order,
            ibm.spheres.size(), ibm.boxes.size(), ibm.cylinders.size(),
            ibm.stl_surfaces.size() );
    for ( const auto& s : ibm.spheres )
        record( s.center, s.radius, s.invert );
    for ( const auto& b : ibm.boxes )
        record( b.low, b.high, b.invert );
    for ( const auto& c : ibm.cylinders )
        record( c.center, c.axis, c.radius, c.half_height, c.invert );
    for ( const auto& s : ibm.stl_surfaces )
    {
        record( s.scale, s.translate, s.invert, s.slice_z,
                s.ray_sign_fallback );
        std::ifstream in( s.path, std::ios::binary );
        std::array<char, 65536> triangles;
        while ( in )
        {
            in.read( triangles.data(), triangles.size() );
            digest = checksum( triangles.data(), in.gcount(), digest );
        }
        requireAll( mesh.globalGrid()->comm(), in.eof(),
                    "Cannot read solid " + s.path );
    }

    const auto& light = input.laser;
    record( light.enabled );
    if ( light.enabled )
    {
        const auto& metal = light.metal_optics;
        if ( light.hybrid_helmholtz )
            record( light.hybrid_helmholtz, light.critical_fraction,
                    light.p_fraction, light.kds );
        record( light.random_seed, light.coupling, light.hydro_scheme,
                light.plasma.atomic_mass_A, light.plasma.ionization_Z,
                light.plasma.temperature_floor, light.coulomb_log_model,
                light.coulomb_log_min, light.power_cutoff_fraction,
                metal.enabled, metal.refractive_index,
                metal.extinction_coefficient, metal.wavelength,
                light.pulses.size(), light.beams.size() );
        for ( const auto& pulse : light.pulses )
            record( pulse.id, pulse.type, pulse.points, pulse.peak_power,
                    pulse.start, pulse.end, pulse.center, pulse.sigma );
        for ( const auto& b : light.beams )
        {
            record( b.id, b.pulse_id, b.wavelength, b.num_rays, b.grid_type,
                    b.profile, b.super_gaussian_exp, b.lens_position,
                    b.target_position, b.lens_semi_axes, b.target_semi_axes,
                    b.decay_radii, b.azimuthal_modes.size() );
            for ( const auto& m : b.azimuthal_modes )
                record( m.m, m.amplitude, m.phase );
        }
    }
    return digest;
}

//---------------------------------------------------------------------------//
//! All conserved components, including both ghost-fluid extensions, and
//! optionally the two deposited source densities. Plasma fields are derived.
static std::size_t recordSize( const FlowMesh& mesh, bool heated )
{
    std::size_t fields = ModelType::ConservedIndex::ncons + ( heated ? 2 : 0 );
    for ( const int n : mesh.blockCells() )
        fields *= n;
    return fields + 1;
}

FlowHeader restoreMesh( const std::string& path, FlowMesh& mesh,
                        std::uint64_t identity, const SimulationInput& input )
{
    const auto saved = restoreForest<FlowHeader>(
        path, mesh, recordSize( mesh, input.laser.enabled ),
        [&]( const FlowHeader& h )
        {
            return h.identity == identity && h.step >= 1 &&
                   h.step <= input.max_steps && h.dt > 0 && h.dt <= h.time &&
                   h.time <= input.max_time && std::isfinite( h.time ) &&
                   h.source_dt >= 0 && h.source_dt <= h.dt &&
                   h.deposited_energy >= 0 &&
                   std::isfinite( h.deposited_energy );
        } );
    if ( saved.step == input.max_steps || saved.time == input.max_time )
        return saved;

    // After an interrupted job, diagnostic output can be ahead of the
    // checkpoint. Do not append a second trajectory or overwrite frames.
    namespace fs = std::filesystem;
    const auto& grid = *mesh.globalGrid();
    const auto& output = input.output;
    const auto& laser = input.laser;
    bool safe = true;
    if ( grid.commRank() == 0 )
    {
        std::error_code ec;
        if ( ( output.plot_interval || output.plot_time_interval ) &&
             fs::exists( output.output_dir, ec ) )
        {
            const auto prefix =
                output.prefix + ( output.filename_by_time ? "_t" : "" );
            const auto extension =
                output.format == PlotFormat::Silo ? ".silo" : ".h5";
            const Scalar limit =
                output.filename_by_time
                    ? saved.time + 0.5 * std::pow( 10., -output.time_digits )
                    : saved.step;
            for ( fs::directory_iterator it( output.output_dir, ec );
                  !ec && it != fs::directory_iterator(); it.increment( ec ) )
            {
                const auto& plot = it->path();
                const auto name = plot.stem().string();
                if ( plot.extension() != extension ||
                     !name.starts_with( prefix ) )
                    continue;
                Scalar value = 0;
                std::istringstream tag( name.substr( prefix.size() ) );
                tag.imbue( std::locale::classic() );
                if ( ( tag >> value ) && tag.eof() && value > limit )
                {
                    safe = false;
                    break;
                }
            }
        }
        safe = safe && !ec;
        if ( safe && laser.enabled && !laser.summary_csv.empty() &&
             fs::exists( laser.summary_csv, ec ) )
        {
            std::ifstream summary( laser.summary_csv );
            std::string row;
            if ( std::getline( summary, row ) )
            {
                safe = row.starts_with( "step,time,dt," );
                while ( safe && std::getline( summary, row ) )
                {
                    int step = 0;
                    const auto end = row.data() + row.size();
                    const auto result =
                        std::from_chars( row.data(), end, step );
                    safe = result.ec == std::errc{} && result.ptr != end &&
                           *result.ptr == ',' && step <= saved.step &&
                           !summary.eof();
                }
            }
            safe = safe && summary.eof() && !summary.bad();
        }
        safe = safe && !ec;
    }
    requireAll(
        grid.comm(), safe,
        "Output is unreadable or contains results after the checkpoint. "
        "Choose a fresh output.dir and laser diagnostics path to resume." );
    return saved;
}

template <bool Reading>
void transferFlow( const std::string& path, const FlowMesh& mesh,
                   const ConservedField& state,
                   const laser::DiagnosticView& source )
{
    constexpr int ncons = ModelType::ConservedIndex::ncons;
    const bool heated = source.extent( 2 ) > 0;
    const int fields = ncons + ( heated ? 2 : 0 );
    const auto stride = recordSize( mesh, heated );
    const int cells = ( stride - 1 ) / fields;
    const int nx = mesh.blockCells()[0], ny = mesh.blockCells()[1];
    const int g = mesh.haloWidth();
    const auto q = state.view();
    transferRecords<Reading>(
        path, mesh, prefixSize<FlowHeader, FlowMesh>( mesh.numGlobalBlocks() ),
        stride,
        [&]( int first, int count,
             const Kokkos::View<Scalar*, MemorySpace>& records )
        {
            Kokkos::parallel_for(
                "compressible_checkpoint_fields",
                Kokkos::RangePolicy<>( 0, count * cells ),
                KOKKOS_LAMBDA( int index ) {
                    const int l = index / cells, b = first + l,
                              n = index % cells;
                    const int i = g + n % nx, j = g + n / nx % ny;
                    const int k = Dim == 3 ? g + n / ( nx * ny ) : 0;
                    Scalar* row = records.data() + l * stride + n * fields;
                    for ( int c = 0; c < fields; ++c )
                    {
                        Scalar& value =
                            c < ncons ? mesh::component( q, b, i, j, k, c )
                                      : source( b, n, c - ncons );
                        if constexpr ( Reading )
                            value = row[c];
                        else
                            row[c] = value;
                    }
                } );
        } );
}

void readFlow( const std::string& path, const FlowMesh& mesh,
               const ConservedField& state, const FlowHeader& h,
               laser::EnergyDeposition* light )
{
    if ( light )
        light->restoreSource( mesh, h.source_dt, h.deposited_energy );
    transferFlow<true>( path, mesh, state,
                        light ? light->diagnostics()
                              : laser::DiagnosticView{} );
}

std::string writeFlow( const std::string& directory, const FlowMesh& mesh,
                       const ConservedField& state, const EOSParams& params,
                       FlowHeader h, const laser::EnergyDeposition* light )
{
    h.count = mesh.numGlobalBlocks();
    laser::DiagnosticView source;
    if ( light )
    {
        h.deposited_energy = light->depositedEnergy();
        h.source_dt = light->sourceDt( mesh );
        source = light->diagnostics();
        // The next CFL estimate skips stale power after a regrid. Transfer
        // the heat source for output without changing that step's estimate.
        if ( h.source_dt == 0 )
        {
            auto current = *light;
            current.refresh( state, mesh, params );
            source = current.diagnostics();
        }
    }
    return publish( mesh, h, directory, h.step, ".hkc",
                    [&]( const std::string& pending )
                    { transferFlow<false>( pending, mesh, state, source ); } );
}
} // namespace checkpoint
} // namespace io
} // namespace heliosk

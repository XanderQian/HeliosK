//---------------------------------------------------------------------------//
/*!
  \file incompressible_vof.cpp
  \brief Single-clock MPI integration of incompressible geometric VOF on AMR.
*/
#include "solver/incompressible_vof.hpp"

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>

#include "io/vof_checkpoint.hpp"
#include "io/vof_output.hpp"
#include "laser/pressure_impulse.hpp"
#include "vof/advection.hpp"
#include "vof/curvature.hpp"
#include "vof/fragments.hpp"
#include "vof/pressure_projection.hpp"
#include "vof/refinement.hpp"

namespace heliosk
{
namespace vof
{

//---------------------------------------------------------------------------//
//! Mesh-dependent projection graph and storage, rebuilt after repartitioning.
struct ProjectionFields
{
    ProjectionFields( const Mesh& mesh, linear::MultigridOptions options )
        : previous( "vof_previous", mesh.localGrid() )
        , pressure( "pressure", mesh.localGrid() )
        , kappa( "curvature", mesh.localGrid() )
        , patch( "surface_geometry", mesh.localGrid() )
        , velocity( mesh.localGrid() )
        , flux( mesh.localGrid() )
        , projection( mesh, options )
        , mixed_faces(
              Kokkos::ViewAllocateWithoutInitializing( "vof_mixed_faces" ),
              maxSweptFaces( mesh ) + 1 )
    {
        Kokkos::deep_copy( pressure.view(), Scalar( 0 ) );
        Kokkos::deep_copy( kappa.view(), Scalar( 0 ) );
    }

    MixtureState previous;
    Cells<1> pressure, kappa;
    Cells<3> patch;
    Faces<1> velocity;
    Faces<4> flux;
    PressureProjection projection;
    Kokkos::View<int*> mixed_faces;
    CurvatureStencils stencils;
    CurvatureCounts methods{};

    //! The initial impulse is already in q. A remap also contributes no time.
    int project( MixtureState& state, const Mesh& mesh, const DropletInput& cfg,
                 Scalar dt, bool advancing )
    {
        methods = computeCurvature( state, mesh, kappa, patch, stencils );
        PhaseProperties properties = cfg.properties;
        if ( !advancing )
            properties.sigma = 0;
        const int iterations =
            projection.project( state, pressure, kappa, velocity, properties,
                                dt, cfg.tolerance, cfg.iterations );
        if ( !advancing )
            Kokkos::deep_copy( pressure.view(), Scalar( 0 ) );
        return iterations;
    }
};

//---------------------------------------------------------------------------//
//! Local integrals and extrema over owned cells in a single reduction.
struct FlowMoments
{
    Scalar sums[10] = {};
    Scalar maxima[4] = { 0, 0, 0, -1 };

    KOKKOS_INLINE_FUNCTION void operator+=( const FlowMoments& rhs )
    {
        for ( int m = 0; m < 10; ++m )
            sums[m] += rhs.sums[m];
        for ( int m = 0; m < 4; ++m )
            maxima[m] = Kokkos::max( maxima[m], rhs.maxima[m] );
    }
};

//---------------------------------------------------------------------------//
/*!
  \brief Integrate the physical leaf volumes, including sub-threshold liquid.
  Divergence is measured on the projected transport faces used in the sweeps.
*/
inline Scalar writeFlowDiagnostics( std::ostream& out, const Mesh& mesh,
                                    const MixtureState& state,
                                    const ProjectionFields& fields,
                                    const DropletInput& cfg, int step,
                                    Scalar time, Scalar dt, int iterations,
                                    Scalar initial )
{
    const auto q = state.view();
    const auto w = faceViews( fields.velocity );
    const auto h = mesh.blockCellSizes();
    const auto low = mesh.blockLowCorners();
    const auto comm = mesh.globalGrid()->comm();
    const int g = mesh.haloWidth();
    const auto properties = cfg.properties;
    FlowMoments moments;
    Kokkos::parallel_reduce(
        "vof_flow_moments", cellRange( mesh ),
        KOKKOS_LAMBDA( int b, int i, int j, int k, FlowMoments& local ) {
            auto& sums = local.sums;
            auto& maxima = local.maxima;
            const Scalar c = q( b, i, j, k, 0 );
            const Scalar dx = h( b, 0 ), dv = dx * dx * dx;
            const Scalar rho = properties.density( c );
            Scalar div = 0, u2 = 0;
            sums[0] += dv * c;
            maxima[2] = Kokkos::max( maxima[2], c );
            maxima[3] = Kokkos::max( maxima[3], -c );
            for ( int d = 0; d < 3; ++d )
            {
                int p[3] = { i, j, k };
                const Scalar x = low( b, d ) + dx * ( p[d] - g + 0.5 );
                const Scalar u = q( b, i, j, k, d + 1 ) / rho;
                sums[1 + d] += dv * q( b, i, j, k, d + 1 );
                sums[5 + d] += dv * c * x;
                sums[d == 2 ? 9 : 8] += dv * c * x * x;
                u2 += u * u;
                ++p[d];
                div +=
                    ( w[d]( b, p[0], p[1], p[2], 0 ) - w[d]( b, i, j, k, 0 ) ) /
                    dx;
            }
            sums[4] += 0.5 * dv * rho * u2;
            maxima[0] = Kokkos::max( maxima[0], Kokkos::abs( div ) );
            maxima[1] = Kokkos::max( maxima[1], Kokkos::sqrt( u2 ) );
        },
        moments );
    auto& sums = moments.sums;
    auto& maxima = moments.maxima;
    auto counts = fields.methods;
    if ( mesh.globalGrid()->commSize() > 1 )
    {
        MPI_Allreduce( MPI_IN_PLACE, sums, 10, MPI_DOUBLE, MPI_SUM, comm );
        MPI_Allreduce( MPI_IN_PLACE, maxima, 4, MPI_DOUBLE, MPI_MAX, comm );
        MPI_Allreduce( MPI_IN_PLACE, counts.data(),
                       static_cast<int>( counts.size() ), MPI_LONG_LONG_INT,
                       MPI_SUM, comm );
    }
    if ( !( sums[0] > 0 ) || !std::isfinite( sums[0] + sums[4] ) )
        throw std::runtime_error( "Invalid liquid volume or kinetic energy" );
    if ( step == 0 )
        initial = sums[0];
    int rank;
    MPI_Comm_rank( comm, &rank );
    if ( rank == 0 )
    {
        const Scalar drift = ( sums[0] - initial ) / initial;
        const Scalar x = sums[5] / sums[0], y = sums[6] / sums[0],
                     z = sums[7] / sums[0];
        const Scalar radial =
            std::sqrt( std::max( 0., sums[8] / sums[0] - x * x - y * y ) );
        const Scalar axial =
            std::sqrt( std::max( 0., sums[9] / sums[0] - z * z ) );
        out << step << ',' << time << ',' << dt << ',' << mesh.numGlobalBlocks()
            << ',' << iterations << ',' << sums[0] << ',' << drift << ','
            << -maxima[3] << ',' << maxima[2] << ',' << maxima[0] << ','
            << maxima[1] << ',' << sums[1] << ',' << sums[2] << ',' << sums[3]
            << ',' << sums[4] << ',' << x << ',' << y << ',' << z << ','
            << radial << ',' << axial;
        for ( const auto count : counts )
            out << ',' << count;
        out << std::endl;
        std::cout << "step=" << step << " t=" << time << " dt=" << dt
                  << " leaves=" << mesh.numGlobalBlocks()
                  << " pcg=" << iterations << " dV/V=" << drift
                  << " max_div=" << maxima[0] << std::endl;
    }
    return initial;
}

} // namespace vof

namespace solver
{
//---------------------------------------------------------------------------//
IncompressibleVof::IncompressibleVof( MPI_Comm comm,
                                      const std::string& yaml_path )
    : _comm( comm )
    , _input( vof::readDropletInput( YAML::LoadFile( yaml_path ) ) )
{
}

//---------------------------------------------------------------------------//
void IncompressibleVof::run()
{
    const double start = MPI_Wtime();
    auto cfg = _input;
    const auto comm = _comm;
    int rank;
    MPI_Comm_rank( comm, &rank );
#ifdef KOKKOS_ENABLE_CUDA
    int ranks;
    MPI_Comm_size( comm, &ranks );
    if ( ranks != 1 )
        throw std::invalid_argument(
            "CUDA ins_vof requires a single MPI rank" );
#endif
    io::PlotSeries plots( cfg.output, comm );
    const auto& directory = cfg.output.output_dir;
    if ( cfg.restart == "latest" )
        cfg.restart = io::checkpoint::latest( comm,
                                              cfg.checkpoint_directory.empty()
                                                  ? directory
                                                  : cfg.checkpoint_directory,
                                              ".hkv" );
    vof::Mesh mesh( comm, cfg.low, cfg.high, cfg.cells, cfg.periodic, 4,
                    cfg.level, cfg.blocks, vof::Mesh::defaultRefineDim(),
                    cfg.order );
    const bool restarting = !cfg.restart.empty();
    vof::checkpoint::Instant instant;
    if ( restarting )
        instant = vof::checkpoint::restoreMesh( mesh, cfg );
    else
        vof::refineInitial( mesh, cfg.drop, cfg.padding(), cfg.geometry );
    int& step = instant.step;
    Scalar& time = instant.time;
    const int first_step = step;
    vof::MixtureState state( "vof_state", mesh.localGrid() );
    if ( !restarting && cfg.geometry.enabled )
    {
        // Select the initial mesh before tracing rays. Reintegrate the
        // analytic shape on the final leaves before applying any impulse.
        vof::initialize( state, mesh, cfg.properties, cfg.drop );
        vof::regrid( mesh, state, cfg.properties, cfg.padding(), cfg.geometry );
    }
    laser::PressureImpulse load;
    if ( !restarting && cfg.illumination.enabled )
    {
        // Reconstruct the frozen interface only when tracing actual leaf
        // polygons. Apply recoil once, before the divergence-free projection.
        if ( cfg.optical_surface.use_plic )
            vof::initialize( state, mesh, cfg.properties, cfg.drop );
        load = laser::pressureImpulse( cfg.illumination, cfg.optical_surface,
                                       cfg.ablation, cfg.drop,
                                       cfg.properties.rho_liquid, mesh, state );
    }
    auto fields =
        std::make_unique<vof::ProjectionFields>( mesh, cfg.multigrid );
    const Scalar startup = std::min( cfg.max_dt, cfg.end );
    if ( restarting )
    {
        vof::checkpoint::transferFields<true>(
            cfg.restart, mesh, state, fields->pressure, fields->velocity );
        // Refresh diagnostics only. Another projection would change the
        // saved cell momenta and invalidate the pressure initial guess.
        fields->methods = vof::computeCurvature(
            state, mesh, fields->kappa, fields->patch, fields->stencils );
        if ( rank == 0 )
            std::cout << "Restarting from " << cfg.restart << " at step "
                      << step << ", skipping initial impulse" << std::endl;
    }
    else
    {
        vof::initialize( state, mesh, cfg.properties, cfg.drop, load.field );
        instant.iterations =
            fields->project( state, mesh, cfg, startup, false );
    }
    std::ofstream history, fragments, geometry;
    std::error_code ec;
    bool load_written = true;
    if ( rank == 0 )
    {
        std::filesystem::create_directories( directory, ec );
        if ( !ec && restarting && !std::filesystem::is_empty( directory, ec ) )
            ec = std::make_error_code( std::errc::directory_not_empty );
    }
    io::checkpoint::requireAll( comm, !ec,
                                "Cannot create VOF output directory " +
                                    directory +
                                    " (restart requires an empty directory)" );
    if ( rank == 0 )
    {
        if ( !restarting && cfg.illumination.enabled )
            load_written = load.write( directory, cfg.optical_surface );
        history.open( directory + "/history.csv" );
        history << std::setprecision( 17 )
                << "step,time,dt,blocks,iterations,liquid_volume,relative_"
                   "volume_error,"
                   "c_min,c_max,max_abs_div,max_speed,px,py,pz,kinetic_energy,"
                   "x,y,z,r_rms,z_rms,height,partial,fallback,paraboloid,"
                   "extended,aligned\n";
        if ( cfg.fragments )
        {
            fragments.open( directory + "/fragments.csv" );
            fragments << std::setprecision( 17 );
        }
        if ( cfg.geometry.enabled )
        {
            geometry.open( directory + "/geometry.csv" );
            geometry << std::setprecision( 17 )
                     << "step,time,x,y,z,dx,thickness,kind,level,target";
            if ( cfg.geometry.predictive )
                geometry << ",half_span,predicted_thickness";
            geometry << '\n';
        }
    }
    auto check_output = [&]()
    {
        int ok = rank != 0 || ( !ec && load_written && history.good() &&
                                ( !cfg.fragments || fragments.good() ) &&
                                ( !cfg.geometry.enabled || geometry.good() ) );
        MPI_Bcast( &ok, 1, MPI_INT, 0, comm );
        if ( !ok )
            throw std::runtime_error( "Cannot write VOF diagnostics in " +
                                      directory );
    };
    check_output();
    io::checkpoint::Series checkpoints( comm, cfg, first_step, time );
    const auto finished = [&]()
    { return time >= cfg.end || checkpoints.finished(); };
    auto output = [&]()
    {
        if ( checkpoints.due( step, time,
                              time >= cfg.end || step >= cfg.max_steps ) )
        {
            check_output();
            const auto file = vof::checkpoint::write(
                mesh, state, fields->pressure, fields->velocity, cfg, instant );
            checkpoints.keep( step, file );
            if ( rank == 0 )
                std::cout << "checkpoint=" << file << std::endl;
        }
        // Sample connectivity near pinch-off independently of full plots.
        const bool endpoint = step == first_step || finished();
        const bool fragments_due =
            cfg.fragments &&
            ( endpoint ||
              ( cfg.fragment_interval && step % cfg.fragment_interval == 0 ) );
        const bool plot_due =
            cfg.output.plot_interval &&
            ( endpoint || step % cfg.output.plot_interval == 0 );
        const bool geometry_due =
            cfg.geometry.enabled &&
            ( endpoint || plot_due ||
              ( cfg.geometry_interval && step % cfg.geometry_interval == 0 ) );
        if ( !endpoint && !fragments_due && !plot_due && !geometry_due )
            return;
        if ( fragments_due )
        {
            vof::writeFragments( fragments, state, mesh, cfg.properties, time,
                                 step, step == first_step );
            if ( rank == 0 )
                fragments.flush();
        }
        if ( geometry_due )
        {
            vof::writeGeometry( geometry, mesh, state, cfg.geometry, step, time,
                                &fields->velocity, instant.dt * cfg.interval );
            if ( rank == 0 )
                geometry.flush();
        }
        check_output();
        if ( plot_due )
            vof::writePlot( mesh, state, fields->pressure, fields->kappa,
                            fields->patch, fields->velocity, cfg.properties,
                            plots, step, time );
    };
    instant.initial_volume = vof::writeFlowDiagnostics(
        history, mesh, state, *fields, cfg, step, time, instant.dt,
        instant.iterations, instant.initial_volume );
    output();
    while ( !finished() )
    {
        if ( step >= cfg.max_steps )
            throw std::runtime_error( "Reached max_steps before time.end" );
        if ( step > 0 && step % cfg.interval == 0 &&
             vof::regrid( mesh, state, cfg.properties, cfg.padding(),
                          cfg.geometry, &fields->velocity,
                          instant.dt * cfg.interval ) )
        {
            fields.reset();
            fields =
                std::make_unique<vof::ProjectionFields>( mesh, cfg.multigrid );
            fields->project( state, mesh, cfg, startup, false );
        }
        const Scalar dt =
            vof::stableStep( mesh, fields->velocity, cfg.properties, cfg.cfl,
                             std::min( cfg.end - time, cfg.max_dt ),
                             cfg.geometry.enabled ? &fields->flux : nullptr );
        if ( !( time + dt > time ) )
            throw std::runtime_error( "Time step underflow" );
        vof::advect( state, fields->previous, fields->flux, fields->velocity,
                     mesh, cfg.properties, dt, step, cfg.geometry.enabled,
                     fields->mixed_faces );
        vof::diffuse( state, fields->flux, mesh, cfg.properties, dt );
        instant.iterations = fields->project( state, mesh, cfg, dt, true );
        instant.dt = dt;
        time += dt;
        ++step;
        // The accumulated clock can miss the requested endpoint by several
        // ulps. A roundoff-sized extra step would accept an unprojected face
        // field because the convergence test scales the divergence by dt.
        if ( cfg.end - time <= std::max( 8, step ) *
                                   std::numeric_limits<Scalar>::epsilon() *
                                   cfg.end )
            time = cfg.end;
        vof::writeFlowDiagnostics( history, mesh, state, *fields, cfg, step,
                                   time, dt, instant.iterations,
                                   instant.initial_volume );
        output();
    }
    plots.finish();
    if ( rank == 0 )
        std::cout << "VOF elapsed time including output: "
                  << MPI_Wtime() - start << " s\n";
}

} // namespace solver
} // namespace heliosk

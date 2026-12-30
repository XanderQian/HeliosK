#include "solver/compressible_flow.hpp"

#include <algorithm>
#include <cmath>
#include <functional>
#include <iomanip>
#include <iostream>
#include <limits>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <type_traits>
#include <utility>

#include <Kokkos_Core.hpp>
#ifdef KOKKOS_ENABLE_CUDA
#include <cuda_runtime_api.h>
#endif

#include "amr/refinement_indicator.hpp"
#include "finite_volume/flux_divergence.hpp"
#include "ibm/cut_cell_flux_balance.hpp"
#include "ibm/ghost_extrapolation.hpp"
#include "initial_conditions/flow_cases.hpp"
#include "io/compressible_checkpoint.hpp"
#include "io/silo_writer.hpp"
#include "physics/physical_constants.hpp"
#include "solver/time_step_progress.hpp"
#include "time_integrator/cfl.hpp"
#include "time_integrator/time_step.hpp"
#if defined( KOKKOS_ENABLE_CUDA ) && CUDART_VERSION >= 12040 &&                \
    !defined( HELIOSK_MODEL_FEOS )
#define HELIOSK_SSPRK3_GRAPH
#include "solver/ssprk3_graph.hpp"
#endif
#ifdef HELIOSK_MODEL_SHARP_INTERFACE
#include "multiphase/ghost_fluid.hpp"
#elif defined( HELIOSK_MODEL_SHARP_CUT_CELL )
#include "multiphase/sharp_cut_cell.hpp"
#endif

namespace heliosk
{
namespace solver
{

//---------------------------------------------------------------------------//
CompressibleFlow::CompressibleFlow(
    const FlowMesh& mesh, const EOSParams& params,
    const BoundaryConditions& boundaries, const amr::AmrConfig& amr_cfg,
    const ibm::IbmConfig& ibm_cfg,
    std::shared_ptr<ibm::SolidGeometry<Dim, MemorySpace>> ibm_scene )
    : _params( params )
    , _boundaries( boundaries )
    , _amr_cfg( amr_cfg )
    , _ibm_cfg( ibm_cfg )
    , _ibm_scene( std::move( ibm_scene ) )
    , _mesh( mesh )
    , _state( "conserved_state", _mesh.localGrid() )
    , _stage( "rk_stage", _mesh.localGrid() )
    , _rhs( "rhs", _mesh.localGrid() )
    , _face_flux( _mesh.localGrid() )
{
#ifdef HELIOSK_MODEL_FEOS
    if ( !EOSType::valid( _params ) || _ibm_cfg.enable ||
         _ibm_cfg.hasGeometry() )
        throw std::invalid_argument(
            "FEOS requires an equilibrium table and no cut cells" );
#endif
    if ( _mesh.axisymmetric() &&
         ( _ibm_cfg.enable || _ibm_cfg.hasGeometry() ||
           _boundaries.types[boundary::faceIndex( 1, 0 )] !=
               boundary::Condition::Symmetry ) )
        throw std::invalid_argument( "axisymmetric flow requires symmetry at "
                                     "y_lo and no Cartesian cut cells" );
#if defined( HELIOSK_MODEL_SHARP_INTERFACE ) ||                                \
    defined( HELIOSK_MODEL_SHARP_CUT_CELL )
    if ( _mesh.haloWidth() < sharp_halo_width )
        throw std::invalid_argument(
            "sharp interface halo is too narrow for the phase donor stencil" );
#endif
#if defined( HELIOSK_MODEL_TWO_PHASE ) ||                                      \
    defined( HELIOSK_MODEL_SHARP_INTERFACE ) ||                                \
    defined( HELIOSK_MODEL_SHARP_CUT_CELL )
    if ( _params.surface_tension > 0.0 && _mesh.haloWidth() < 2 )
        throw std::invalid_argument(
            "surface tension requires at least two ghost layers" );
    if ( _ibm_cfg.enable || !EOSType::valid( _params ) )
        throw std::invalid_argument( "two_phase requires valid material "
                                     "parameters and no cut-cell IBM" );
#endif
#ifdef HELIOSK_MODEL_SHARP_CUT_CELL
    if ( _mesh.axisymmetric() || _ibm_cfg.hasGeometry() ||
         _boundaries.spongeRate() > 0 )
        throw std::invalid_argument( "sharp_cut_cell requires Cartesian flow "
                                     "without IBM or sponge layers" );
    _distance_band = multiphase::sharp::DistanceBand( _mesh );
    _tentative_state = ConservedField( "phase_stencils", _mesh.localGrid() );
#endif
    if ( _mesh.haloWidth() < ReconstructorType::requiredNumGhost() )
    {
        throw std::runtime_error(
            "CompressibleFlow: mesh halo width is smaller than "
            "ReconstructorType::requiredNumGhost()" );
    }
    if ( useIbm() )
    {
        _cut_mesh =
            std::make_unique<ibm::CutCellMesh<Scalar, Dim, MemorySpace>>();
        _tentative_state =
            ConservedField( "tentative_conserved_state", _mesh.localGrid() );
        rebuildCutCells();
    }
}

//---------------------------------------------------------------------------//
CompressibleFlow::CompressibleFlow( MPI_Comm comm,
                                    const io::SimulationInput& input )
    : _params( input.eos_params )
    , _boundaries( input.boundaries )
    , _amr_cfg( input.amr )
    , _ibm_cfg( input.ibm )
    , _mesh( comm, input.low_corner, input.high_corner, input.num_cells,
             input.periodic,
#if defined( HELIOSK_MODEL_SHARP_INTERFACE ) ||                                \
    defined( HELIOSK_MODEL_SHARP_CUT_CELL )
             sharp_halo_width,
#elif defined( HELIOSK_MODEL_TWO_PHASE )
             two_phase_halo_width,
#else
             input.laser.enabled && input.laser.hydro_scheme == "pcm_hlle"
                 ? hydro::Weno1::requiredNumGhost()
                 : ReconstructorType::requiredNumGhost(),
#endif
             input.amr.effectiveMaxLevel(), input.amr.block_cells,
             input.amr.refine_dim, input.amr.order, input.axisymmetric )
    , _state( "conserved_state", _mesh.localGrid() )
    , _stage( "rk_stage", _mesh.localGrid() )
    , _rhs( "rhs", _mesh.localGrid() )
    , _face_flux( _mesh.localGrid() )
    , _cfl( input.cfl )
    , _max_time( input.max_time )
    , _max_steps( input.max_steps )
    , _output_cfg( input.output )
    , _checkpoints( input )
{
#ifdef HELIOSK_MODEL_FEOS
    if ( !EOSType::valid( _params ) || _ibm_cfg.enable ||
         _ibm_cfg.hasGeometry() )
        throw std::invalid_argument(
            "FEOS requires an equilibrium table and no cut cells" );
    if ( input.radiation.enabled &&
         ( _checkpoints.writesCheckpoints() || !_checkpoints.restart.empty() ) )
        throw std::invalid_argument(
            "Compressible checkpoints do not store the radiation groups" );
    if ( input.radiation.enabled || input.radiation.conduction )
        _transport = std::make_unique<radiation::Transport>( input.radiation );
#endif
    if ( _mesh.axisymmetric() &&
         ( _ibm_cfg.enable || _ibm_cfg.hasGeometry() ||
           _boundaries.types[boundary::faceIndex( 1, 0 )] !=
               boundary::Condition::Symmetry ) )
        throw std::invalid_argument( "axisymmetric flow requires symmetry at "
                                     "y_lo and no Cartesian cut cells" );
#ifdef HELIOSK_MODEL_SHARP_CUT_CELL
    if ( !EOSType::valid( _params ) || input.laser.enabled ||
         _mesh.axisymmetric() || _ibm_cfg.enable || _ibm_cfg.hasGeometry() ||
         _boundaries.spongeRate() > 0 )
        throw std::invalid_argument(
            "sharp_cut_cell requires Cartesian flow, valid materials and no "
            "laser, solid IBM or sponge layers" );
    _distance_band = multiphase::sharp::DistanceBand( _mesh );
    _tentative_state = ConservedField( "phase_stencils", _mesh.localGrid() );
#elif defined( HELIOSK_MODEL_SHARP_INTERFACE )
    if ( input.laser.enabled || _ibm_cfg.hasGeometry() ||
         !EOSType::valid( _params ) )
        throw std::invalid_argument(
            "sharp_interface requires a 2D mesh, valid materials, no "
            "laser and no IBM" );
#endif
#ifdef HELIOSK_MODEL_TWO_PHASE
    if ( _ibm_cfg.enable || !EOSType::valid( _params ) ||
         input.laser.hydro_scheme != "configured" )
        throw std::invalid_argument(
            "two_phase requires valid materials, no cut-cell IBM and "
            "configured laser hydro scheme" );
#endif
    if ( _ibm_cfg.hasGeometry() )
    {
        _ibm_scene = std::make_shared<ibm::SolidGeometry<Dim, MemorySpace>>(
            ibm::SolidGeometry<Dim, MemorySpace>::fromConfig( _ibm_cfg ) );
        _cut_mesh =
            std::make_unique<ibm::CutCellMesh<Scalar, Dim, MemorySpace>>();
        _tentative_state =
            ConservedField( "tentative_conserved_state", _mesh.localGrid() );
    }

    if ( input.laser.enabled )
        _laser = std::make_unique<laser::EnergyDeposition>( input.laser );

    if ( _checkpoints.checkpoint_directory.empty() )
        _checkpoints.checkpoint_directory = _output_cfg.output_dir;
    if ( _checkpoints.writesCheckpoints() || !_checkpoints.restart.empty() )
        _checkpoint_identity = io::checkpoint::flowIdentity( _mesh, input );
    if ( !_checkpoints.restart.empty() )
    {
        auto& path = _checkpoints.restart;
        if ( path == "latest" )
            path = io::checkpoint::latest(
                comm, _checkpoints.checkpoint_directory, ".hkc" );
        const auto h = io::checkpoint::restoreMesh(
            path, _mesh, _checkpoint_identity, input );
        allocateFieldsForMesh( true );
        rebuildCutCells();
        io::checkpoint::readFlow( path, _mesh, _state, h, _laser.get() );
#ifdef HELIOSK_MODEL_FEOS
        if ( _transport )
            _transport->regrid( _mesh, _state, _params );
#endif
        _time = h.time;
        _step = h.step;
        _boundaries.setTime( _time );
        validateState( _state, "restart" );
        // Do not extend the inactive GFM material twice on a restart.
        exchangeGhosts( _state, {}, {} );
        if ( _laser )
            _laser->refresh( _state, _mesh, _params );
        if ( _mesh.globalGrid()->commRank() == 0 )
        {
            // Only rank zero carries the pre-restart global totals.
            const auto limits = _face_flux.limitCounts();
            auto counts = Kokkos::create_mirror_view( limits );
            std::copy( h.limits.begin(), h.limits.end(), counts.data() );
            Kokkos::deep_copy( limits, counts );
            std::cout << "Restarting from " << path << " at step " << _step
                      << ", time=" << _time << std::endl;
        }
        return;
    }

    const auto initialize = [&]
    {
        initial_conditions::initializeCaseByName<ModelType>(
            input.case_name, _mesh, _state, _params, input.laser,
            input.two_phase );
#ifdef HELIOSK_MODEL_SHARP_CUT_CELL
        exchangeGhosts( _state, {}, {} );
        multiphase::cut_cell::initializeVolumes( _state, _mesh );
        validateState( _state, "initial material volumes" );
#endif
        if ( useIbm() )
        {
            rebuildCutCells();
            ibm::fillSolidReferenceState<ModelType>( _state, *_cut_mesh,
                                                     _params );
        }
        prepareStateForRhs( _state );
    };
    initialize();

    const int max_lvl = _mesh.maxLevel();
    for ( int pass = 0; pass < max_lvl; ++pass )
    {
        const auto flags = refinementFlags();
        if ( !_mesh.adapt( flags, _amr_cfg.safety_zone ) )
            break;

        allocateFieldsForMesh( true );
        initialize();
    }
#ifdef HELIOSK_MODEL_FEOS
    if ( _transport )
        _transport->regrid( _mesh, _state, _params );
#endif
    if ( _laser )
        _laser->refresh( _state, _mesh, _params );
}

//---------------------------------------------------------------------------//
CompressibleFlow::CompressibleFlow( MPI_Comm comm,
                                    const std::string& yaml_path )
    : CompressibleFlow( comm, io::loadInputFile( yaml_path ) )
{
}

//---------------------------------------------------------------------------//
void CompressibleFlow::allocateFieldsForMesh( const bool allocate_state )
{
    auto lg = _mesh.localGrid();
    if ( allocate_state )
        _state = ConservedField( "conserved_state", lg );
    _stage = ConservedField( "rk_stage", lg );
    _rhs = ConservedField( "rhs", lg );
#ifdef HELIOSK_MODEL_SHARP_CUT_CELL
    _distance_band = multiphase::sharp::DistanceBand( _mesh );
    _tentative_state = ConservedField( "phase_stencils", lg );
#else
    if ( useIbm() )
        _tentative_state = ConservedField( "tentative_conserved_state", lg );
#endif
    const auto counts = _face_flux.limitCounts();
    _face_flux = FaceFluxes( lg );
    Kokkos::deep_copy( _face_flux.limitCounts(), counts );
}

//---------------------------------------------------------------------------//
void CompressibleFlow::rebuildCutCells()
{
    if ( useIbm() && _cut_mesh )
    {
        _cut_mesh->rebuild( _mesh, *_ibm_scene,
                            ReconstructorType::requiredNumGhost() );
    }
}

//---------------------------------------------------------------------------//
//! A collective acceptance decision is essential before the next halo
//! exchange. Only a failing rank copies one cell out of device memory.
void CompressibleFlow::validateState( const ConservedField& state,
                                      const char* operation, int stage,
                                      const ConservedField* rhs,
                                      Scalar dt ) const
{
    using C = ModelType::ConservedIndex;
    constexpr int n = ModelType::ncons();
    const auto u = state.view();
    const auto r = rhs ? rhs->view() : u;
    const bool forward_euler = rhs && dt != 0;
    const auto params = _params;
    const auto shape = _mesh.blockCells();
    const int nx = shape[0], ny = shape[1], ng = _mesh.haloWidth();
    int cells = nx * ny;
    if constexpr ( Dim == 3 )
        cells *= shape[Dim - 1];
    const bool cut = hasIbm();
    Kokkos::View<int*, MemorySpace> classes, to_cut;
    ibm::CutCellMesh<Scalar, Dim, MemorySpace>::CellScalars alpha;
    if ( cut )
    {
        classes = _cut_mesh->blockClasses();
        to_cut = _cut_mesh->blockToCutIndex();
        alpha = _cut_mesh->volumeFraction();
    }
    const auto trial = KOKKOS_LAMBDA( int index, Scalar* q )
    {
        const int b = index / cells, offset = index % cells;
        const int i = ng + offset % nx, j = ng + offset / nx % ny,
                  k = Dim == 3 ? ng + offset / ( nx * ny ) : 0;
        if ( cut )
        {
            if ( classes( b ) ==
                 static_cast<int>( ibm::BlockClass::PureSolid ) )
                return false;
            const int cb = to_cut( b );
            if ( cb >= 0 && ibm::fluidVolume( alpha, cb, i, j, k ) <= 0 )
                return false;
        }
        for ( int c = 0; c < n; ++c )
        {
            q[c] = mesh::component( u, b, i, j, k, c );
            if ( forward_euler )
                q[c] += dt * mesh::component( r, b, i, j, k, c );
        }
        return true;
    };
    const int none = std::numeric_limits<int>::max();
    int first = none;
    const int blocks = _mesh.numLocalBlocks();
    using Policy = Kokkos::RangePolicy<ConservedField::ExecutionSpace>;
    constexpr bool blocks_contiguous =
        std::is_same_v<ConservedField::FieldLayout, Kokkos::LayoutLeft>;
    if ( blocks > 0 )
        Kokkos::parallel_reduce(
            "check_compressible_state", Policy( 0, blocks * cells ),
            KOKKOS_LAMBDA( int slot, int& bad ) {
                // On LayoutLeft consecutive blocks are contiguous. Preserve
                // the block-major error index used by the diagnostic below.
                const int index =
                    blocks_contiguous
                        ? ( slot % blocks ) * cells + slot / blocks
                        : slot;
                Scalar q[n];
                if ( trial( index, q ) &&
                     !hydro::isAdmissibleState<ModelType>( q, params ) )
                    bad = Kokkos::min( bad, index );
            },
            Kokkos::Min<int>( first ) );
    const auto comm = _mesh.globalGrid()->comm();
    const int rank = _mesh.globalGrid()->commRank();
    const int local = first == none ? none : rank;
    int owner = none;
    MPI_Allreduce( &local, &owner, 1, MPI_INT, MPI_MIN, comm );
    if ( owner == none )
        return;
    std::string message;
    if ( owner == rank )
    {
        Kokkos::View<Scalar*, MemorySpace> bad( "rejected_cell", n );
        Kokkos::parallel_for(
            "rejected_state",
            Kokkos::RangePolicy<ConservedField::ExecutionSpace>( 0, 1 ),
            KOKKOS_LAMBDA( int ) { trial( first, bad.data() ); } );
        const auto host =
            Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(), bad );
        const auto error = hydro::stateError<ModelType>( host.data(), params );
        const int idx = first % cells;
        std::ostringstream out;
        out << std::setprecision( 17 ) << "inadmissible " << operation
            << " step=" << _step << " stage=" << stage << " time=" << _time
            << " dt=" << dt << " rank=" << rank << " block=" << first / cells
            << " cell=(" << idx % nx << ',' << idx / nx % ny << ','
            << idx / ( nx * ny ) << ") rho=" << host( C::rho )
            << " E=" << host( C::E );
        if ( error == hydro::StateError::Nonfinite )
            out << " nonfinite component";
        else if ( error == hydro::StateError::Composition )
            out << " invalid composition";
        else if ( error == hydro::StateError::Phase )
            out << " invalid phase";
        else if ( error == hydro::StateError::ThermalEnergy )
            out << " density or internal energy outside the EOS table";
        else if ( error == hydro::StateError::Pressure )
        {
            Scalar p[ModelType::nprim()];
            ModelType::consToPrim( host.data(), p, params );
            out << " pressure=" << p[ModelType::PrimitiveIndex::p];
#ifdef HELIOSK_MODEL_SHARP_CUT_CELL
            using P = ModelType::PrimitiveIndex;
            out << " liquid_pressure=" << p[P::liquid + P::p]
                << " gas_pressure=" << p[P::gas + P::p];
#elif defined( HELIOSK_MODEL_SHARP_INTERFACE )
            using P = ModelType::PrimitiveIndex;
            out << " liquid_shifted_pressure="
                << p[P::liquid + P::p] + params.liquid.pressure_offset
                << " gas_shifted_pressure="
                << p[P::gas + P::p] + params.gas.pressure_offset;
#elif defined( HELIOSK_MODEL_TWO_PHASE )
            if ( !params.compressible_volume_fraction )
                out << " shifted_pressure="
                    << p[ModelType::PrimitiveIndex::p] +
                           ModelType::EOSType::frozenPressureOffset(
                               host( C::alpha ), params );
#endif
        }
#if defined( HELIOSK_MODEL_TWO_PHASE ) ||                                      \
    defined( HELIOSK_MODEL_SHARP_INTERFACE ) ||                                \
    defined( HELIOSK_MODEL_SHARP_CUT_CELL )
        out << " alpha=" << host( C::alpha );
#ifdef HELIOSK_MODEL_TWO_PHASE
        out << " liquid_mass=" << host( C::liquid_mass );
#else
        out << " gas_rho=" << host( C::gas ) << " phi=" << host( C::phi );
#endif
#endif
        message = out.str();
    }
    int size = static_cast<int>( message.size() );
    MPI_Bcast( &size, 1, MPI_INT, owner, comm );
    message.resize( size );
    MPI_Bcast( message.data(), size, MPI_CHAR, owner, comm );
    throw hydro::InadmissibleStep( message );
}

void CompressibleFlow::exchangeGhosts(
    ConservedField& u, const std::function<void()>& interior,
    const ConservedField::ExecutionSpace& exec, int width ) const
{
    // Device-copyable predicate: params held by value so halo pack kernels
    // can invoke it on any execution space.
    const amr::AdmissibleProlongation<ModelType> is_admissible{ _params };
    auto fill_level_bc = [this, &u, &exec]( const int level )
    { _boundaries.fillPhysicalBoundaries( _mesh, u, _params, level, exec ); };
    u.fillGhosts( width < 0 ? u.haloWidth() : width, is_admissible,
                  fill_level_bc, interior, exec );
}

void CompressibleFlow::prepareGhosts(
    ConservedField& u, const std::function<void()>& interior,
    const ConservedField::ExecutionSpace& exec ) const
{
    exchangeGhosts( u, interior, exec );
#ifdef HELIOSK_MODEL_SHARP_INTERFACE
    Kokkos::deep_copy( exec, _phase_error, 0 );
    multiphase::sharp::extendPhaseStates<ReconstructorType>(
        u, _mesh, _params, exec, _phase_error.data() );
    int bad = 0;
    Kokkos::deep_copy( exec, bad, _phase_error );
    exec.fence( "sharp phase admissibility before MPI" );
    int global_bad = bad;
    if ( _mesh.globalGrid()->commSize() > 1 )
        MPI_Allreduce( &bad, &global_bad, 1, MPI_INT, MPI_BOR,
                       _mesh.globalGrid()->comm() );
    if ( global_bad & multiphase::sharp::invalid_extension )
        throw hydro::InadmissibleStep( "sharp_interface: invalid material "
                                       "extension or vacuum Riemann problem" );
    // Repeat the check only to locate and report the failing rank and cell.
    if ( global_bad & multiphase::sharp::invalid_material )
        validateState( u, "material state" );
#elif defined( HELIOSK_MODEL_TWO_PHASE )
    validateState( u, "material state" );
#endif
}

//---------------------------------------------------------------------------//
void CompressibleFlow::prepareStateForRhs(
    ConservedField& u, const ConservedField::ExecutionSpace& exec ) const
{
    prepareGhosts( u, {}, exec );
    if ( hasIbm() )
    {
        const std::function<void( ConservedField& )> sync_fn =
            [this, &exec]( ConservedField& fld )
        { prepareGhosts( fld, {}, exec ); };
        ibm::extrapolateSolidGhosts<ModelType>( u, *_cut_mesh, _params,
                                                _ibm_cfg.extrapolation_order,
                                                sync_fn, exec );
    }
}

//---------------------------------------------------------------------------//
Scalar CompressibleFlow::computeDt( const Scalar cfl ) const
{
    Scalar dt;
#ifdef HELIOSK_MODEL_FEOS
    if ( _transport && !_transport->groups().empty() )
        dt = _transport->computeDt( _state, _mesh, _params, cfl );
    else
#endif
        dt = time_integrator::StabilityLimit<
            ModelType, SoundSpeedType>::computeDt( _state, _mesh, _params, cfl,
                                                   _cut_mesh.get(),
                                                   _ibm_cfg.mix_threshold );
    const Scalar sponge_rate = _boundaries.spongeRate();
    if ( sponge_rate > 0 )
        // Add inverse time scales so the forward Euler stage is a convex
        // combination of the advective update and explicit relaxation.
        dt = Scalar( 1 ) / ( Scalar( 1 ) / dt + sponge_rate );
    return _laser ? _laser->limitDt( _state, _mesh, _params, _time, dt ) : dt;
}

//---------------------------------------------------------------------------//
bool CompressibleFlow::applyAdaptation(
    const std::vector<Cabana::Grid::RefineFlag>& local_flags )
{
    auto old_local_grid = _mesh.localGrid();
    if ( !_mesh.adapt( local_flags, _amr_cfg.safety_zone ) )
        return false;

    ConservedField next_state( "conserved_state", _mesh.localGrid() );
    const amr::AdmissibleProlongation<ModelType> is_admissible{ _params };
    Cabana::Grid::transferAdaptiveArrayOnRegrid(
        *old_local_grid, _state.array(), *_mesh.localGrid(), next_state.array(),
        is_admissible );

    _state = std::move( next_state );
    allocateFieldsForMesh( false );
#ifdef HELIOSK_MODEL_FEOS
    if ( _transport )
        _transport->regrid( _mesh, _state, _params );
#endif
    if ( useIbm() )
    {
        rebuildCutCells();
        ibm::fillSolidReferenceState<ModelType>( _state, *_cut_mesh, _params );
    }
    validateState( _state, "regrid" );
    prepareStateForRhs( _state );
    return true;
}

//---------------------------------------------------------------------------//
std::vector<Cabana::Grid::RefineFlag> CompressibleFlow::refinementFlags()
{
    auto flags = amr::evaluateLohnerFlags<ModelType>(
        _mesh, _state, _params, _amr_cfg, _cut_mesh.get() );
    if ( _laser )
    {
        _laser->refresh( _state, _mesh, _params );
        _laser->markRefinement( _mesh, flags );
    }
#ifdef HELIOSK_MODEL_TWO_PHASE
    if ( _params.surface_tension > 0.0 ||
         ( _laser && _laser->config().metal_optics.enabled ) )
        amr::markMaterialInterface<ModelType>( _mesh, _state, flags );
#endif
#if defined( HELIOSK_MODEL_SHARP_INTERFACE ) ||                                \
    defined( HELIOSK_MODEL_SHARP_CUT_CELL )
    amr::markMaterialInterface<ModelType>( _mesh, _state, flags );
#endif
    if ( useIbm() )
    {
        ibm::CutCellMesh<Scalar, Dim, MemorySpace>::
            evaluateGeometryRefinementFlags(
                _mesh, *_ibm_scene, ReconstructorType::requiredNumGhost(),
                flags );
    }
    return flags;
}

//---------------------------------------------------------------------------//
bool CompressibleFlow::regrid()
{
    if ( _mesh.maxLevel() == 0 )
        return false;
    prepareGhosts( _state );
    return applyAdaptation( refinementFlags() );
}

//---------------------------------------------------------------------------//
bool CompressibleFlow::regridWithFlags(
    const std::vector<Cabana::Grid::RefineFlag>& local_flags )
{
    if ( _mesh.maxLevel() == 0 )
        return false;

    prepareGhosts( _state );
#if defined( HELIOSK_MODEL_SHARP_INTERFACE ) ||                                \
    defined( HELIOSK_MODEL_SHARP_CUT_CELL )
    if ( local_flags.size() !=
         static_cast<std::size_t>( _mesh.numLocalBlocks() ) )
        throw std::invalid_argument(
            "refinement flags must match local block count" );
    auto protected_flags = local_flags;
    amr::markMaterialInterface<ModelType>( _mesh, _state, protected_flags );
    return applyAdaptation( protected_flags );
#else
    return applyAdaptation( local_flags );
#endif
}

//---------------------------------------------------------------------------//
void CompressibleFlow::samplePlot( io::PlotFrame& frame ) const
{
    if ( _laser )
        _laser->refresh( _state, _mesh, _params );
    io::samplePlotFrame<WritePolicy>(
        frame, _mesh, _state, _params, _step, _time, _cut_mesh.get(),
        _laser && _laser->config().write_silo_fields ? &_laser->diagnostics()
                                                     : nullptr );
#ifdef HELIOSK_MODEL_FEOS
    if ( _transport && !_transport->groups().empty() )
    {
        const int nx = _mesh.blockCells()[0];
        const int count = nx * _mesh.blockCells()[1];
        const int ng = _mesh.haloWidth();
        frame.names.emplace_back( "radiation_energy_density" );
        const auto size = frame.values.front().size();
        Kokkos::View<Scalar*, MemorySpace> total( "radiation_energy_density",
                                                  size );
        for ( const auto& group : _transport->groups() )
        {
            const auto values = group.view();
            Kokkos::parallel_for(
                "sample_radiation", size, KOKKOS_LAMBDA( int n ) {
                    total( n ) += values( n / count, ng + n % nx,
                                          ng + n % count / nx, 0 );
                } );
        }
        auto& energy = frame.values.emplace_back( size );
        Kokkos::deep_copy(
            Kokkos::View<Scalar*, Kokkos::HostSpace, Kokkos::MemoryUnmanaged>(
                energy.data(), size ),
            total );
    }
#endif
}

std::string
CompressibleFlow::writePlotFile( const io::SiloConfig& io_cfg ) const
{
    io::PlotFrame frame;
    samplePlot( frame );
    return io::writePlotFrame( frame, io_cfg, _mesh.globalGrid()->comm() );
}

//---------------------------------------------------------------------------//
void CompressibleFlow::evolve( const Scalar t_end, const Scalar cfl,
                               const io::SiloConfig& io_cfg,
                               const int max_steps )
{
    validateState( _state, "initial state" );
    if ( _step > 0 && ( _time >= t_end || _step >= max_steps ) )
        return;
    const bool timed_output = io_cfg.plot_time_interval > 0.0;
    const bool output_enabled = io_cfg.plot_interval > 0 || timed_output;
    long long output_index =
        timed_output ? static_cast<long long>(
                           std::floor( _time / io_cfg.plot_time_interval ) ) +
                           1
                     : 0;
    Scalar next_output =
        timed_output ? output_index * io_cfg.plot_time_interval : t_end;
    if ( timed_output && next_output - _time <=
                             16 * std::numeric_limits<Scalar>::epsilon() *
                                 std::max( _time, io_cfg.plot_time_interval ) )
        next_output = ++output_index * io_cfg.plot_time_interval;
    io::checkpoint::Series checkpoints( _mesh.globalGrid()->comm(),
                                        _checkpoints, _step, _time );
    io::PlotSeries plots( io_cfg, _mesh.globalGrid()->comm() );
    const auto publish = [&]
    {
        samplePlot( plots.nextFrame() );
        plots.publish();
    };
    if ( output_enabled && _step == 0 )
        publish();

    int last_written_step = ( output_enabled && _step == 0 ) ? 0 : -1;
    TimeStepProgress progress( _mesh.globalGrid()->commRank(), _time, t_end,
                               _step, max_steps );
    Scalar last_dt = Scalar( 0.0 );

#ifdef HELIOSK_SSPRK3_GRAPH
    std::optional<SSPRK3Graph> graph;
    if ( _amr_cfg.cuda_graph && !_laser && !_boundaries.timeDependent() &&
         _boundaries.spongeRate() == 0 && _mesh.globalGrid()->commSize() == 1 )
        graph.emplace();
#endif

    int stage_number = 0;
#ifdef HELIOSK_MODEL_SHARP_CUT_CELL
    // The SSPRK weights act on both subcell integrals and swept apertures.
    // Complete one geometric stage before reconstructing the next one.
    auto spatial_rate = [this]( int stage, TimeStep dt,
                                const ConservedField::ExecutionSpace& exec,
                                int* rejected )
    {
        exchangeGhosts( stage == 1 ? _state : _stage, {}, exec );
        multiphase::cut_cell::advanceStage(
            stage, _state, _stage, _rhs, _tentative_state, _face_flux, _mesh,
            _distance_band, _params, _boundaries, dt, exec, rejected );
    };
#else
    auto spatial_rate = [this]( ConservedField& stage_state,
                                ConservedField& rhs_out, TimeStep dt,
                                const ConservedField::ExecutionSpace& exec )
    {
#if !defined( HELIOSK_MODEL_TWO_PHASE ) &&                                     \
    !defined( HELIOSK_MODEL_SHARP_INTERFACE ) &&                               \
    !defined( HELIOSK_MODEL_FEOS )
        if ( hasIbm() )
        {
            prepareStateForRhs( stage_state, exec );
            ibm::computeCutCellFluxBalance<ModelType, ReconstructorType,
                                           RiemannType, SoundSpeedType>(
                rhs_out, stage_state, _face_flux, _tentative_state, _mesh,
                *_cut_mesh, _params, dt, _ibm_cfg.mix_threshold, exec );
        }
        else
#endif
        {
            if ( _laser && _laser->config().hydro_scheme == "pcm_hlle" )
            {
                prepareStateForRhs( stage_state, exec );
                using RoeWaves = riemann::RoeAverage<ModelType, SoundSpeedType>;
                using EinfeldtFlux = riemann::HLLE<ModelType, RoeWaves>;
                finite_volume::computeFluxBalance<ModelType, hydro::Weno1,
                                                  EinfeldtFlux>(
                    rhs_out, stage_state, _face_flux, _mesh, _params, dt,
                    finite_volume::FaceRegion::All, exec );
            }
            else
            {
                // The regular Euler stencil reads only owned cells on the
                // interior. Material extension and IBM ghosts have additional
                // dependencies and retain their established ordering.
                auto remaining = finite_volume::FaceRegion::All;
#if !defined( HELIOSK_MODEL_TWO_PHASE ) &&                                     \
    !defined( HELIOSK_MODEL_SHARP_INTERFACE )
                if constexpr ( !Kokkos::SpaceAccessibility<
                                   Kokkos::HostSpace, MemorySpace>::accessible )
                    prepareGhosts(
                        stage_state,
                        [&]
                        {
                            finite_volume::computeEulerFlux<
                                ModelType, ReconstructorType, RiemannType>(
                                _face_flux, stage_state, _params,
                                finite_volume::FaceRegion::Interior, exec,
                                nullptr, 0,
                                _mesh.physicalBoundaryMasks<MemorySpace>() );
                            remaining = finite_volume::FaceRegion::Boundary;
                        },
                        exec );
                else
                    prepareStateForRhs( stage_state, exec );
#endif
                finite_volume::computeFluxBalance<ModelType, ReconstructorType,
                                                  RiemannType>(
                    rhs_out, stage_state, _face_flux, _mesh, _params, dt,
                    remaining, exec );
            }
        }
    };

    Scalar step_dt = 0;
    auto rhs_fn = [&]( ConservedField& stage_state, ConservedField& rhs_out,
                       Scalar stage_time )
    {
        _boundaries.setTime( stage_time );
        // Graphs schedule material preparation before admitting the fluxes.
        if constexpr ( model::SharpInterface<ModelType> ||
                       model::ConservativeLevelSet<ModelType> )
            prepareStateForRhs( stage_state );
        spatial_rate( stage_state, rhs_out, step_dt, {} );
#ifdef HELIOSK_MODEL_FEOS
        if ( _transport && !_transport->groups().empty() )
            _transport->stage( stage_state, rhs_out, _face_flux, _mesh, _params,
                               stage_number % 3 + 1, step_dt );
#endif
        _boundaries.addSponge( _mesh, stage_state, rhs_out );
        validateState( stage_state, "forward Euler", ++stage_number, &rhs_out,
                       step_dt );
#ifdef HELIOSK_MODEL_FEOS
        // SSPRK3 quadrature, repeated for each half-step when splitting.
        _outflow_energy += step_dt *
                           ( stage_number % 3 == 0 ? 2.0 / 3 : 1.0 / 6 ) *
                           boundaryPower();
#endif
    };
#endif

    while ( _time < t_end && _step < max_steps )
    {
        Scalar dt;
#ifdef HELIOSK_SSPRK3_GRAPH
        if ( graph && graph->ready( _state ) )
            dt = graph->advance( *this, _stage, _rhs, spatial_rate, cfl,
                                 std::min( t_end, next_output ) );
        else
#endif
        {
            dt = computeDt( cfl );
            if ( _time + dt > t_end )
                dt = t_end - _time;
            if ( timed_output && _time + dt > next_output )
                dt = next_output - _time;
            if ( !( dt > 0 ) || !std::isfinite( dt ) || _time + dt == _time )
                throw std::runtime_error(
                    "invalid or unresolvable hydrodynamic time step" );

#ifdef HELIOSK_MODEL_SHARP_CUT_CELL
            for ( int s = 1; s <= 3; ++s )
            {
                _boundaries.setTime( _time + ( s == 1   ? 0
                                               : s == 2 ? dt
                                                        : 0.5 * dt ) );
                spatial_rate( s, dt, {}, nullptr );
                stage_number = s;
                if ( s < 3 )
                    validateState( _stage, "material redistribution", s,
                                   nullptr, dt );
            }
#else
            stage_number = 0;
            const bool split =
                _laser && _laser->config().coupling == "strang_midpoint";
            step_dt = split ? 0.5 * dt : dt;
            IntegratorType::advance( rhs_fn, _state, _stage, _rhs, _time,
                                     step_dt );
            if ( _laser )
            {
                validateState( _state, "pre-deposition", stage_number );
                _boundaries.setTime( _time + step_dt );
                _laser->deposit(
                    _state, _mesh, _params, _time, dt, _step + 1,
                    [this]( ConservedField& u ) { prepareGhosts( u ); },
                    /*defer_output=*/true );
                validateState( _state, "laser source", stage_number );
            }
#ifdef HELIOSK_MODEL_FEOS
            if ( _transport )
            {
                _transport->advance( _state, _mesh, _params, dt );
                validateState( _state, "radiation and conduction",
                               stage_number );
            }
#endif
            if ( split )
                IntegratorType::advance( rhs_fn, _state, _stage, _rhs,
                                         _time + step_dt, step_dt );
#endif
            _boundaries.setTime( _time + dt );
#ifdef HELIOSK_MODEL_SHARP_CUT_CELL
            multiphase::sharp::reinitialize(
                _state, _stage, _mesh, _params, [this]( ConservedField& u )
                { exchangeGhosts( u, {}, {}, 1 ); }, &_distance_band );
#elif defined( HELIOSK_MODEL_SHARP_INTERFACE )
            if ( _params.reinitialization_interval > 0 &&
                 ( _step + 1 ) % _params.reinitialization_interval == 0 )
                multiphase::sharp::reinitialize( _state, _stage, _mesh, _params,
                                                 [this]( ConservedField& u )
                                                 { prepareGhosts( u ); } );
#endif
            validateState( _state, "completed step", stage_number, nullptr,
                           dt );
            if ( _laser )
                _laser->writeDiagnostics( _mesh, _step + 1, _time, dt );
        }
        last_dt = dt;
        _time += dt;
        ++_step;

        if ( _mesh.maxLevel() > 0 && _amr_cfg.regrid_interval > 0 &&
             ( _step % _amr_cfg.regrid_interval == 0 ) )
        {
            regrid();
        }

        const Scalar time_tolerance =
            16.0 * std::numeric_limits<Scalar>::epsilon() *
            std::max( std::abs( _time ), io_cfg.plot_time_interval );
        const bool output_due =
            timed_output && _time >= next_output - time_tolerance;
        if ( output_due || ( io_cfg.plot_interval > 0 &&
                             ( _step % io_cfg.plot_interval == 0 ) ) )
        {
#ifdef HELIOSK_MODEL_SHARP_INTERFACE
            prepareGhosts( _state );
#endif
            publish();
            last_written_step = _step;
        }
        if ( output_due )
            next_output = ++output_index * io_cfg.plot_time_interval;

        progress.update( _step, _time, dt, _mesh.numGlobalBlocks() );
        if ( checkpoints.due( _step, _time,
                              _time >= t_end || _step >= max_steps ) )
        {
            const auto counts = positivityCounts();
            io::checkpoint::FlowHeader h;
            h.identity = _checkpoint_identity;
            h.time = _time;
            h.dt = dt;
            h.step = _step;
            h.limits = { counts.reconstructions, counts.fluxes,
                         counts.inconclusive_splits };
            const auto path = io::checkpoint::writeFlow(
                _checkpoints.checkpoint_directory, _mesh, _state, _params, h,
                _laser.get() );
            checkpoints.keep( _step, path );
            if ( _mesh.globalGrid()->commRank() == 0 )
                std::cout << "checkpoint=" << path << std::endl;
            if ( checkpoints.finished() )
                break;
        }
    }
    prepareStateForRhs( _state );

    if ( output_enabled && _step != last_written_step )
        publish();

    plots.finish();
    progress.finish( _step, _time, last_dt, _mesh.numGlobalBlocks() );
}

//---------------------------------------------------------------------------//
CompressibleFlow::PositivityCounts CompressibleFlow::positivityCounts() const
{
    const auto local = Kokkos::create_mirror_view_and_copy(
        Kokkos::HostSpace(), _face_flux.limitCounts() );
    unsigned long long global[3]{};
    MPI_Allreduce( local.data(), global, 3, MPI_UNSIGNED_LONG_LONG, MPI_SUM,
                   _mesh.globalGrid()->comm() );
    return { global[0], global[1], global[2] };
}

//---------------------------------------------------------------------------//
#ifdef HELIOSK_MODEL_FEOS
//! Signed outward energy flux on physical faces only. In (z,r) the area
//! is the annulus at a z-face and the cylindrical wall at an r-face.
Scalar CompressibleFlow::boundaryPower() const
{
    const auto physical = _mesh.physicalBoundaryMasks();
    const auto axial = _face_flux.flux<0>().view();
    const auto radial = _face_flux.flux<1>().view();
    const auto dr = _mesh.blockCellSizes();
    const auto radius = _mesh.radialIndices();
    const int ng = _mesh.haloWidth();
    const int nz = _mesh.blockCells()[0], nr = _mesh.blockCells()[1];
    constexpr int energy = ModelType::ConservedIndex::E;
    Scalar power;
    Kokkos::parallel_reduce(
        "boundary_energy_flux", _mesh.numLocalBlocks() * ( nz + nr ),
        KOKKOS_LAMBDA( int n, Scalar& sum ) {
            const int b = n / ( nz + nr ), m = n % ( nz + nr );
            const int d = m < nr ? 0 : 1;
            for ( int side = 0; side < 2; ++side )
            {
                if ( !physical( b, 2 * d + side ) )
                    continue;
                const int i = ng + ( d == 0 ? side * nz : m - nr );
                const int j = ng + ( d == 0 ? m : side * nr );
                Scalar area = dr( b, 1 - d );
                if ( radius.data() )
                    area *= 2 * physics::pi * dr( b, 1 ) *
                            ( radius( b ) + j + ( d == 0 ? 0.5 : 0 ) );
                sum += ( 2 * side - 1 ) * area *
                       ( d == 0 ? axial( b, i, j, energy )
                                : radial( b, i, j, energy ) );
            }
        },
        power );
    return power;
}

//---------------------------------------------------------------------------//
CompressibleFlow::Ablation CompressibleFlow::ablation() const
{
    const auto x0 = _mesh.blockLowCorners();
    const auto dx = _mesh.blockCellSizes();
    const int ng = _mesh.haloWidth();
    const bool cylindrical = _mesh.axisymmetric();
    const auto u = _state.view();
    const auto params = _params;
    const auto drop =
        _laser ? _laser->config().droplet : laser::DropletConfig{};
    const Scalar z0 = drop.center[0], r0 = drop.center[1], radius = drop.radius;
    const auto owned = _mesh.localGrid()->indexSpace(
        Cabana::Grid::Own(), Cabana::Grid::Cell(), Cabana::Grid::Local() );
    Scalar local[7]{ 0, 0, 0, 0, 0, 0, _outflow_energy }, peak = 0;
    using C = ModelType::ConservedIndex;
    if ( owned.size() )
        Kokkos::parallel_reduce(
            "tin_ablation",
            Cabana::Grid::createExecutionPolicy(
                owned, ConservedField::ExecutionSpace{} ),
            KOKKOS_LAMBDA( int b, int i, int j, Scalar& mass, Scalar& energy,
                           Scalar& vapor, Scalar& plume, Scalar& charge,
                           Scalar& outside, Scalar& maximum ) {
                const Scalar z = x0( b, 0 ) + ( i - ng + 0.5 ) * dx( b, 0 );
                const Scalar r = x0( b, 1 ) + ( j - ng + 0.5 ) * dx( b, 1 );
                const Scalar volume = dx( b, 0 ) * dx( b, 1 ) *
                                      ( cylindrical ? 2 * physics::pi * r : 1 );
                const Scalar rho = u( b, i, j, C::rho ), e = u( b, i, j, C::E );
                const Scalar pz = u( b, i, j, C::rhou ),
                             pr = u( b, i, j, C::rhou + 1 );
                const Scalar t = EOSType::temperature(
                    rho, e - 0.5 * ( pz * pz + pr * pr ) / rho, params );
                mass += volume * rho;
                energy += volume * e;
                vapor +=
                    volume * rho * EOSType::vaporFraction( rho, t, params );
                if ( ( z - z0 ) * ( z - z0 ) + ( r - r0 ) * ( r - r0 ) >
                     radius * radius )
                {
                    outside += volume * rho;
                    if ( t >= EOSType::criticalTemperature( params ) &&
                         rho < EOSType::criticalDensity( params ) )
                    {
                        plume += volume * rho;
                        charge += volume * rho *
                                  EOSType::meanCharge( rho, t, params );
                    }
                }
                maximum = Kokkos::max( maximum, t );
            },
            Kokkos::Sum<Scalar>( local[0] ), Kokkos::Sum<Scalar>( local[1] ),
            Kokkos::Sum<Scalar>( local[2] ), Kokkos::Sum<Scalar>( local[3] ),
            Kokkos::Sum<Scalar>( local[4] ), Kokkos::Sum<Scalar>( local[5] ),
            Kokkos::Max<Scalar>( peak ) );
    Scalar sum[7], temperature;
    const auto comm = _mesh.globalGrid()->comm();
    MPI_Allreduce( local, sum, 7, MPI_DOUBLE, MPI_SUM, comm );
    MPI_Allreduce( &peak, &temperature, 1, MPI_DOUBLE, MPI_MAX, comm );
    return { sum[0],
             sum[1],
             sum[2],
             sum[3],
             sum[3] > 0 ? sum[4] / sum[3] : 0,
             sum[5],
             temperature,
             sum[6],
             _transport ? _transport->storedEnergy() : 0,
             _transport ? _transport->escapedEnergy() : 0,
             _transport ? _transport->advectedEnergy() : 0 };
}
#endif

//---------------------------------------------------------------------------//
void CompressibleFlow::run()
{
#ifdef HELIOSK_MODEL_FEOS
    const auto before = ablation();
    const Scalar deposited = depositedEnergy();
#endif
    evolve( _max_time, _cfl, _output_cfg, _max_steps );
#ifdef HELIOSK_MODEL_FEOS
    const auto after = ablation();
    const Scalar heat = depositedEnergy() - deposited;
    const Scalar out = after.outflow - before.outflow;
    const Scalar change = after.energy - before.energy;
    const Scalar photons = after.radiation - before.radiation;
    const Scalar escape = after.escaped - before.escaped;
    const Scalar advected = after.advected - before.advected;
    if ( _mesh.globalGrid()->commRank() == 0 )
        std::cout << std::setprecision( 16 ) << "\nFEOS step=" << _step
                  << " time_s=" << _time << " mass_kg=" << after.mass
                  << " dm_kg=" << after.mass - before.mass
                  << " peak_K=" << after.peak_temperature
                  << " vapor_change_kg=" << after.vapor_mass - before.vapor_mass
                  << " plume_change_kg=" << after.plume_mass - before.plume_mass
                  << " plume_Z=" << after.plume_charge << " exterior_change_kg="
                  << after.exterior_mass - before.exterior_mass
                  << " deposition_J=" << heat << " matter_change_J=" << change
                  << " radiation_change_J=" << photons << " escape_J=" << escape
                  << " photon_advection_J=" << advected
                  << " photon_diffusion_J=" << escape - advected
                  << " hydro_outflow_J=" << out
                  << " residual_J=" << change + photons + escape + out - heat
                  << '\n';
#endif
    const auto counts = positivityCounts();
    if ( _mesh.globalGrid()->commRank() == 0 &&
         ( counts.reconstructions || counts.fluxes ) )
        std::cout << "positivity: limited reconstructions="
                  << counts.reconstructions
                  << " limited fluxes=" << counts.fluxes
                  << " inconclusive LF splits=" << counts.inconclusive_splits
                  << '\n';
}

} // namespace solver
} // namespace heliosk

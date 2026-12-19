#include "run/solver.hpp"

#include <algorithm>
#include <cmath>
#include <functional>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <utility>

#include <Kokkos_Core.hpp>

#include "amr/refinement_indicator.hpp"
#include "case/case_registry.hpp"
#include "equation/rhs.hpp"
#include "ibm/cut_cell_rhs.hpp"
#include "ibm/ghost_extrapolation.hpp"
#include "io/silo_writer.hpp"
#include "run/cfl.hpp"
#include "run/progress_display.hpp"
#ifdef HELIOSK_MODEL_SHARP_INTERFACE
#include "multiphase/sharp_interface.hpp"
#endif

namespace heliosk
{
namespace run
{

//---------------------------------------------------------------------------//
Solver::Solver(
    const mesh_type& mesh, const params_type& params,
    const boundary_set_type& boundaries, const amr::AmrConfig& amr_cfg,
    const ibm::IbmConfig& ibm_cfg,
    std::shared_ptr<ibm::GeometryScene<Dim, MemorySpace>> ibm_scene )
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
#ifdef HELIOSK_MODEL_SHARP_INTERFACE
    if ( _mesh.haloWidth() < 4 )
        throw std::invalid_argument(
            "sharp_interface requires four ghost layers" );
#endif
#if defined( HELIOSK_MODEL_TWO_PHASE ) ||                                      \
    defined( HELIOSK_MODEL_SHARP_INTERFACE )
    if ( _params.surface_tension > 0.0 && _mesh.haloWidth() < 2 )
        throw std::invalid_argument(
            "surface tension requires at least two ghost layers" );
    if ( _ibm_cfg.enable || !EOSType::valid( _params ) )
        throw std::invalid_argument( "two_phase requires valid material "
                                     "parameters and no cut-cell IBM" );
#endif
    if ( _mesh.haloWidth() < ReconstructorType::requiredNumGhost() )
    {
        throw std::runtime_error( "Solver: mesh halo width is smaller than "
                                  "ReconstructorType::requiredNumGhost()" );
    }
    if ( useIbm() )
    {
        _cut_mesh =
            std::make_unique<ibm::CutCellMesh<Scalar, Dim, MemorySpace>>();
        _tentative_state =
            field_type( "tentative_conserved_state", _mesh.localGrid() );
        rebuildCutCells();
    }
}

//---------------------------------------------------------------------------//
Solver::Solver( MPI_Comm comm, const io::SimulationInput& input )
    : _params( input.eos_params )
    , _boundaries( input.boundaries )
    , _amr_cfg( input.amr )
    , _ibm_cfg( input.ibm )
    , _mesh( comm, input.low_corner, input.high_corner, input.num_cells,
             input.periodic,
#ifdef HELIOSK_MODEL_SHARP_INTERFACE
             4, // MUSCL's two ghost cells plus the ghost-extension radius.
#elif defined( HELIOSK_MODEL_TWO_PHASE )
             two_phase_halo_width,
#else
             input.laser.enabled && input.laser.hydro_scheme == "pcm_hlle"
                 ? hydro::Weno1::requiredNumGhost()
                 : ReconstructorType::requiredNumGhost(),
#endif
             input.amr.effectiveMaxLevel(), input.amr.block_cells,
             input.amr.refine_dim, input.amr.order )
    , _state( "conserved_state", _mesh.localGrid() )
    , _stage( "rk_stage", _mesh.localGrid() )
    , _rhs( "rhs", _mesh.localGrid() )
    , _face_flux( _mesh.localGrid() )
    , _cfl( input.cfl )
    , _max_time( input.max_time )
    , _max_steps( input.max_steps )
    , _output_cfg( input.output )
{
#ifdef HELIOSK_MODEL_SHARP_INTERFACE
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
        _ibm_scene = std::make_shared<ibm::GeometryScene<Dim, MemorySpace>>(
            ibm::GeometryScene<Dim, MemorySpace>::fromConfig( _ibm_cfg ) );
        _cut_mesh =
            std::make_unique<ibm::CutCellMesh<Scalar, Dim, MemorySpace>>();
        _tentative_state =
            field_type( "tentative_conserved_state", _mesh.localGrid() );
    }

    cases::initializeCaseByName<ModelType>(
        input.case_name, _mesh, _state, _params, input.laser, input.two_phase );
    if ( useIbm() )
    {
        rebuildCutCells();
        sanitizeSolidCells( _state );
    }
    prepareStateForRhs( _state );

    if ( input.laser.enabled )
    {
        _laser = std::make_unique<laser::EnergyDeposition>( input.laser );
        _laser->refresh( _state, _mesh, _params );
    }
    const int max_lvl = _mesh.maxLevel();
    for ( int pass = 0; pass < max_lvl; ++pass )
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
#ifdef HELIOSK_MODEL_SHARP_INTERFACE
        amr::markMaterialInterface<ModelType>( _mesh, _state, flags );
#endif
        if ( useIbm() )
        {
            ibm::CutCellMesh<Scalar, Dim, MemorySpace>::
                evaluateGeometryRefinementFlags(
                    _mesh, *_ibm_scene, ReconstructorType::requiredNumGhost(),
                    flags );
        }
        if ( !_mesh.adapt( flags, _amr_cfg.safety_zone ) )
            break;

        allocateFieldsForMesh( true );
        if ( useIbm() )
            rebuildCutCells();
        cases::initializeCaseByName<ModelType>( input.case_name, _mesh, _state,
                                                _params, input.laser,
                                                input.two_phase );
        if ( useIbm() )
            sanitizeSolidCells( _state );
        prepareStateForRhs( _state );
    }
    if ( _laser )
        _laser->refresh( _state, _mesh, _params );
}

//---------------------------------------------------------------------------//
Solver::Solver( MPI_Comm comm, const std::string& yaml_path )
    : Solver( comm, io::loadInputFile( yaml_path ) )
{
}

//---------------------------------------------------------------------------//
void Solver::allocateFieldsForMesh( const bool allocate_state )
{
    auto lg = _mesh.localGrid();
    if ( allocate_state )
        _state = field_type( "conserved_state", lg );
    _stage = field_type( "rk_stage", lg );
    _rhs = field_type( "rhs", lg );
    if ( useIbm() )
        _tentative_state = field_type( "tentative_conserved_state", lg );
    const auto counts = _face_flux.limitCounts();
    _face_flux = face_flux_type( lg );
    Kokkos::deep_copy( _face_flux.limitCounts(), counts );
}

//---------------------------------------------------------------------------//
void Solver::rebuildCutCells()
{
    if ( useIbm() && _cut_mesh )
    {
        _cut_mesh->rebuild( _mesh, *_ibm_scene,
                            ReconstructorType::requiredNumGhost() );
    }
}

namespace solid_cells
{

template <std::size_t NSD, int NCons, class ViewType, class CutMeshType>
void sanitizeSolidCellsImpl( ViewType u_view, const CutMeshType& cut_mesh,
                             const int ng,
                             const std::array<int, NSD>& block_cells,
                             const Kokkos::Array<Scalar, NCons>& c_ref )
{
    using exec_space = typename ViewType::execution_space;

    const int nps = cut_mesh.numPureSolidBlocks();
    if ( nps > 0 )
    {
        const auto ps_ids = cut_mesh.pureSolidBlockIds();
        if constexpr ( NSD == 3 )
        {
            const int nx = block_cells[0];
            const int ny = block_cells[1];
            const int nz = block_cells[2];
            Kokkos::parallel_for(
                "solver_sanitize_pure_solid_3d",
                Kokkos::MDRangePolicy<exec_space, Kokkos::Rank<4>>(
                    { 0, ng, ng, ng }, { nps, ng + nx, ng + ny, ng + nz } ),
                KOKKOS_LAMBDA( const int sb, const int i, const int j,
                               const int k ) {
                    const int b = ps_ids( sb );
                    for ( int m = 0; m < NCons; ++m )
                        u_view( b, i, j, k, m ) = c_ref[m];
                } );
        }
        else
        {
            const int nx = block_cells[0];
            const int ny = block_cells[1];
            Kokkos::parallel_for(
                "solver_sanitize_pure_solid_2d",
                Kokkos::MDRangePolicy<exec_space, Kokkos::Rank<3>>(
                    { 0, ng, ng }, { nps, ng + nx, ng + ny } ),
                KOKKOS_LAMBDA( const int sb, const int i, const int j ) {
                    const int b = ps_ids( sb );
                    for ( int m = 0; m < NCons; ++m )
                        u_view( b, i, j, m ) = c_ref[m];
                } );
        }
    }

    const int ncb = cut_mesh.numCutBlocks();
    if ( ncb > 0 )
    {
        const auto cut_ids = cut_mesh.cutBlockIds();
        const auto alpha_v = cut_mesh.volumeFraction();
        if constexpr ( NSD == 3 )
        {
            const int nx = block_cells[0];
            const int ny = block_cells[1];
            const int nz = block_cells[2];
            Kokkos::parallel_for(
                "solver_sanitize_cut_solid_3d",
                Kokkos::MDRangePolicy<exec_space, Kokkos::Rank<4>>(
                    { 0, ng, ng, ng }, { ncb, ng + nx, ng + ny, ng + nz } ),
                KOKKOS_LAMBDA( const int cb, const int i, const int j,
                               const int k ) {
                    if ( alpha_v( cb, i, j, k ) <= Scalar( 0.0 ) )
                    {
                        const int b = cut_ids( cb );
                        for ( int m = 0; m < NCons; ++m )
                            u_view( b, i, j, k, m ) = c_ref[m];
                    }
                } );
        }
        else
        {
            const int nx = block_cells[0];
            const int ny = block_cells[1];
            Kokkos::parallel_for(
                "solver_sanitize_cut_solid_2d",
                Kokkos::MDRangePolicy<exec_space, Kokkos::Rank<3>>(
                    { 0, ng, ng }, { ncb, ng + nx, ng + ny } ),
                KOKKOS_LAMBDA( const int cb, const int i, const int j ) {
                    if ( alpha_v( cb, i, j ) <= Scalar( 0.0 ) )
                    {
                        const int b = cut_ids( cb );
                        for ( int m = 0; m < NCons; ++m )
                            u_view( b, i, j, m ) = c_ref[m];
                    }
                } );
        }
    }
}

} // namespace solid_cells

//---------------------------------------------------------------------------//
void Solver::sanitizeSolidCells( field_type& u ) const
{
    if ( !hasIbm() )
        return;

    constexpr int ncons = ModelType::ncons();
    constexpr int nprim = ModelType::nprim();
    Scalar P_ref[nprim]{};
    P_ref[ModelType::PIdx::rho] = Scalar( 1.0 );
    P_ref[ModelType::PIdx::p] = Scalar( 1.0 );
    Scalar C_ref_raw[ncons]{};
    ModelType::primToCons( P_ref, C_ref_raw, _params );
    Kokkos::Array<Scalar, ncons> C_ref{};
    for ( int m = 0; m < ncons; ++m )
        C_ref[m] = C_ref_raw[m];

    solid_cells::sanitizeSolidCellsImpl<Dim, ncons>(
        u.view(), *_cut_mesh, _mesh.haloWidth(), _mesh.blockCells(), C_ref );
}

//---------------------------------------------------------------------------//
//! A collective acceptance decision is essential before the next halo
//! exchange. Only a failing rank copies one cell out of device memory.
void Solver::validateState( const field_type& state, const char* operation,
                            int stage, const field_type* rhs, Scalar dt ) const
{
    using C = ModelType::CIdx;
    constexpr int n = ModelType::ncons();
    const auto u = state.view();
    const auto r = rhs ? rhs->view() : u;
    const auto params = _params;
    const auto shape = _mesh.blockCells();
    const int nx = shape[0], ny = shape[1], ng = _mesh.haloWidth();
    int cells = nx * ny;
    if constexpr ( Dim == 3 )
        cells *= shape[Dim - 1];
    const bool cut = hasIbm();
    Kokkos::View<int*, MemorySpace> classes, to_cut;
    ibm::CutCellMesh<Scalar, Dim, MemorySpace>::scalar_cell_view alpha;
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
            if ( cb >= 0 && ibm::impl::fluidVolume( alpha, cb, i, j, k ) <= 0 )
                return false;
        }
        for ( int c = 0; c < n; ++c )
        {
            q[c] = field::component( u, b, i, j, k, c );
            if ( dt != 0 )
                q[c] += dt * field::component( r, b, i, j, k, c );
        }
        return true;
    };
    const int none = std::numeric_limits<int>::max();
    int first = none;
    if ( _mesh.numLocalBlocks() > 0 )
        Kokkos::parallel_reduce(
            "check_compressible_state",
            Kokkos::RangePolicy<field_type::execution_space>(
                0, _mesh.numLocalBlocks() * cells ),
            KOKKOS_LAMBDA( int index, int& bad ) {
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
            Kokkos::RangePolicy<field_type::execution_space>( 0, 1 ),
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
        else if ( error == hydro::StateError::Pressure )
        {
            Scalar p[ModelType::nprim()];
            ModelType::consToPrim( host.data(), p, params );
            out << " pressure=" << p[ModelType::PIdx::p];
#ifdef HELIOSK_MODEL_TWO_PHASE
            if ( !params.compressible_volume_fraction )
                out << " shifted_pressure="
                    << p[ModelType::PIdx::p] +
                           ModelType::EOSType::frozenPressureOffset(
                               host( C::alpha ), params );
#endif
        }
#if defined( HELIOSK_MODEL_TWO_PHASE ) ||                                      \
    defined( HELIOSK_MODEL_SHARP_INTERFACE )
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

void Solver::prepareGhosts( field_type& u,
                            const std::function<void()>& interior ) const
{
    // Device-copyable predicate: params held by value so halo pack kernels
    // can invoke it on any execution space.
    const amr::AdmissibleStatePred<ModelType> is_admissible{ _params };
    auto fill_level_bc = [this, &u]( const int level )
    { _boundaries.fillPhysicalBoundaries( _mesh, u, _params, level ); };
    u.fillGhosts( is_admissible, fill_level_bc, interior );
#ifdef HELIOSK_MODEL_SHARP_INTERFACE
    int bad = multiphase::sharp::extendPhaseStates( u, _mesh, _params );
    int global_bad = 0;
    MPI_Allreduce( &bad, &global_bad, 1, MPI_INT, MPI_SUM,
                   _mesh.globalGrid()->comm() );
    if ( global_bad )
        throw hydro::InadmissibleStep( "sharp_interface: invalid material "
                                       "extension or vacuum Riemann problem" );
#endif
#if defined( HELIOSK_MODEL_SHARP_INTERFACE ) ||                                \
    defined( HELIOSK_MODEL_TWO_PHASE )
    validateState( u, "material state" );
#endif
}

//---------------------------------------------------------------------------//
void Solver::prepareStateForRhs( field_type& u ) const
{
    prepareGhosts( u );
    if ( hasIbm() )
    {
        const std::function<void( field_type& )> sync_fn =
            [this]( field_type& fld ) { prepareGhosts( fld ); };
        ibm::extrapolateSolidGhosts<ModelType>(
            u, *_cut_mesh, _params, _ibm_cfg.extrapolation_order, sync_fn );
    }
}

//---------------------------------------------------------------------------//
Scalar Solver::computeDt( const Scalar cfl ) const
{
    using hyperbolic_type = HyperbolicCFL<ModelType, SoundSpeedType>;
    const Scalar dt_hyperbolic = hyperbolic_type::computeDt(
        _state, _mesh, _params, cfl, _cut_mesh.get() );

#ifdef HELIOSK_MODEL_NAVIER_STOKES
    if ( _params.enabled )
    {
        const Scalar dt_parabolic = ParabolicCFL<ModelType>::computeDt(
            _state, _mesh, _params, cfl, _cut_mesh.get(),
            _ibm_cfg.mix_threshold );
        const Scalar dt =
            dt_hyperbolic < dt_parabolic ? dt_hyperbolic : dt_parabolic;
        return _laser ? _laser->limitDt( _state, _mesh, _time, dt ) : dt;
    }
#endif
    return _laser ? _laser->limitDt( _state, _mesh, _time, dt_hyperbolic )
                  : dt_hyperbolic;
}

//---------------------------------------------------------------------------//
bool Solver::applyAdaptation(
    const std::vector<Cabana::Grid::RefineFlag>& local_flags )
{
    auto old_local_grid = _mesh.localGrid();
    if ( !_mesh.adapt( local_flags, _amr_cfg.safety_zone ) )
        return false;

    field_type next_state( "conserved_state", _mesh.localGrid() );
    const amr::AdmissibleStatePred<ModelType> is_admissible{ _params };
    Cabana::Grid::transferAdaptiveArrayOnRegrid(
        *old_local_grid, _state.array(), *_mesh.localGrid(), next_state.array(),
        is_admissible );

    _state = std::move( next_state );
    allocateFieldsForMesh( false );
    if ( useIbm() )
    {
        rebuildCutCells();
        sanitizeSolidCells( _state );
    }
    validateState( _state, "regrid" );
    prepareStateForRhs( _state );
    return true;
}

//---------------------------------------------------------------------------//
bool Solver::regrid()
{
    if ( _mesh.maxLevel() == 0 )
        return false;

    prepareGhosts( _state );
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
#ifdef HELIOSK_MODEL_SHARP_INTERFACE
    amr::markMaterialInterface<ModelType>( _mesh, _state, flags );
#endif
    if ( useIbm() )
    {
        ibm::CutCellMesh<Scalar, Dim, MemorySpace>::
            evaluateGeometryRefinementFlags(
                _mesh, *_ibm_scene, ReconstructorType::requiredNumGhost(),
                flags );
    }
    return applyAdaptation( flags );
}

//---------------------------------------------------------------------------//
bool Solver::regridWithFlags(
    const std::vector<Cabana::Grid::RefineFlag>& local_flags )
{
    if ( _mesh.maxLevel() == 0 )
        return false;

    prepareGhosts( _state );
#ifdef HELIOSK_MODEL_SHARP_INTERFACE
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
std::string Solver::writePlotFile( const io::SiloConfig& io_cfg ) const
{
    if ( _laser )
        _laser->refresh( _state, _mesh, _params );
    return io::writeSiloPlotfile<WritePolicy>(
        _mesh, _state, _params, _step, _time, io_cfg, _cut_mesh.get(),
        _laser && _laser->config().write_silo_fields ? &_laser->diagnostics()
                                                     : nullptr );
}

//---------------------------------------------------------------------------//
void Solver::evolve( const Scalar t_end, const Scalar cfl,
                     const io::SiloConfig& io_cfg, const int max_steps )
{
    validateState( _state, "initial state" );
    const bool timed_output = io_cfg.plot_time_interval > 0.0;
    const bool output_enabled = io_cfg.plot_interval > 0 || timed_output;
    long long output_index =
        timed_output ? static_cast<long long>(
                           std::floor( _time / io_cfg.plot_time_interval ) ) +
                           1
                     : 0;
    Scalar next_output =
        timed_output ? output_index * io_cfg.plot_time_interval : t_end;
    if ( output_enabled && _step == 0 )
        writePlotFile( io_cfg );

    int last_written_step = ( output_enabled && _step == 0 ) ? 0 : -1;
    ProgressDisplay progress( _mesh.globalGrid()->commRank(), _time, t_end,
                              _step, max_steps );
    Scalar last_dt = Scalar( 0.0 );
    Scalar step_dt = Scalar( 0.0 );

    int stage_number = 0;
    auto rhs_fn = [this, &step_dt, &stage_number]( field_type& stage_state,
                                                   field_type& rhs_out,
                                                   const Scalar /*stage_time*/ )
    {
#if !defined( HELIOSK_MODEL_TWO_PHASE ) &&                                     \
    !defined( HELIOSK_MODEL_SHARP_INTERFACE )
        if ( hasIbm() )
        {
            prepareStateForRhs( stage_state );
            ibm::computeCutCellEulerRHS<ModelType, ReconstructorType,
                                        RiemannType, SoundSpeedType>(
                rhs_out, stage_state, _face_flux, _tentative_state, _mesh,
                *_cut_mesh, _params, step_dt, _ibm_cfg.mix_threshold );
        }
        else
#endif
        {
            if ( _laser && _laser->config().hydro_scheme == "pcm_hlle" )
            {
                prepareGhosts( stage_state );
                using robust_wave =
                    riemann::RoeAverage<ModelType, SoundSpeedType>;
                using robust_flux = riemann::HLLE<ModelType, robust_wave>;
                equation::computeRHS<ModelType, hydro::Weno1, robust_flux>(
                    rhs_out, stage_state, _face_flux, _mesh, _params, step_dt );
            }
            else
            {
                // The regular Euler stencil reads only owned cells on the
                // interior. Material extension and IBM ghosts have additional
                // dependencies and retain their established ordering.
                auto remaining = equation::FaceRegion::All;
#if !defined( HELIOSK_MODEL_TWO_PHASE ) &&                                     \
    !defined( HELIOSK_MODEL_SHARP_INTERFACE )
                if constexpr ( !Kokkos::SpaceAccessibility<
                                   Kokkos::HostSpace, MemorySpace>::accessible )
                    prepareGhosts(
                        stage_state,
                        [&]
                        {
                            equation::computeEulerFlux<
                                ModelType, ReconstructorType, RiemannType>(
                                _face_flux, stage_state, _params,
                                equation::FaceRegion::Interior );
                            remaining = equation::FaceRegion::Boundary;
                        } );
                else
#endif
                    prepareGhosts( stage_state );
                equation::computeRHS<ModelType, ReconstructorType, RiemannType>(
                    rhs_out, stage_state, _face_flux, _mesh, _params, step_dt,
                    remaining );
            }
        }
        validateState( stage_state, "forward Euler", ++stage_number, &rhs_out,
                       step_dt );
    };

    while ( _time < t_end && _step < max_steps )
    {
        Scalar dt = computeDt( cfl );
        if ( _time + dt > t_end )
            dt = t_end - _time;
        if ( timed_output && _time + dt > next_output )
            dt = next_output - _time;
        if ( !( dt > 0 ) || !std::isfinite( dt ) || _time + dt == _time )
            throw std::runtime_error(
                "invalid or unresolvable hydrodynamic time step" );

        stage_number = 0;
        const bool split =
            _laser && _laser->config().coupling == "strang_midpoint";
        step_dt = split ? 0.5 * dt : dt;
        IntegratorType::advance( rhs_fn, _state, _stage, _rhs, _time, step_dt );
        if ( _laser )
        {
            validateState( _state, "pre-deposition", stage_number );
            _laser->deposit(
                _state, _mesh, _params, _time, dt, _step + 1,
                [this]( field_type& u ) { prepareGhosts( u ); },
                /*defer_output=*/true );
            validateState( _state, "laser source", stage_number );
            if ( split )
                IntegratorType::advance( rhs_fn, _state, _stage, _rhs,
                                         _time + step_dt, step_dt );
        }
#ifdef HELIOSK_MODEL_SHARP_INTERFACE
        if ( _params.reinitialization_interval > 0 &&
             ( _step + 1 ) % _params.reinitialization_interval == 0 )
            multiphase::sharp::reinitialize( _state, _stage, _mesh, _params,
                                             [this]( field_type& u )
                                             { prepareGhosts( u ); } );
#endif
        validateState( _state, "completed step", stage_number );
        if ( _laser )
            _laser->writeDiagnostics( _mesh, _step + 1, _time, dt );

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
            writePlotFile( io_cfg );
            last_written_step = _step;
        }
        if ( output_due )
            next_output = ++output_index * io_cfg.plot_time_interval;

        progress.update( _step, _time, dt, _mesh.numGlobalBlocks() );
    }
    prepareStateForRhs( _state );

    if ( output_enabled && _step != last_written_step )
        writePlotFile( io_cfg );

    progress.finish( _step, _time, last_dt, _mesh.numGlobalBlocks() );
}

//---------------------------------------------------------------------------//
Solver::PositivityCounts Solver::positivityCounts() const
{
    const auto local = Kokkos::create_mirror_view_and_copy(
        Kokkos::HostSpace(), _face_flux.limitCounts() );
    unsigned long long global[3]{};
    MPI_Allreduce( local.data(), global, 3, MPI_UNSIGNED_LONG_LONG, MPI_SUM,
                   _mesh.globalGrid()->comm() );
    return { global[0], global[1], global[2] };
}

//---------------------------------------------------------------------------//
void Solver::run()
{
    evolve( _max_time, _cfl, _output_cfg, _max_steps );
    const auto counts = positivityCounts();
    if ( _mesh.globalGrid()->commRank() == 0 &&
         ( counts.reconstructions || counts.fluxes ) )
        std::cout << "positivity: limited reconstructions="
                  << counts.reconstructions
                  << " limited fluxes=" << counts.fluxes
                  << " inconclusive LF splits=" << counts.inconclusive_splits
                  << '\n';
}

} // namespace run
} // namespace heliosk

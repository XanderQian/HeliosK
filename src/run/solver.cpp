#include "run/solver.hpp"

#include <stdexcept>
#include <utility>

#include <Kokkos_Core.hpp>

#include "amr/refinement_indicator.hpp"
#include "case/case_registry.hpp"
#include "equation/rhs.hpp"
#include "io/silo_writer.hpp"
#include "run/cfl.hpp"
#include "run/progress_display.hpp"

namespace heliosk
{
namespace run
{

//---------------------------------------------------------------------------//
Solver::Solver( const mesh_type& mesh, const params_type& params,
                const boundary_set_type& boundaries,
                const amr::AmrConfig& amr_cfg )
    : _params( params )
    , _boundaries( boundaries )
    , _amr_cfg( amr_cfg )
    , _mesh( mesh )
    , _state( "conserved_state", _mesh.localGrid() )
    , _stage( "rk_stage", _mesh.localGrid() )
    , _rhs( "rhs", _mesh.localGrid() )
    , _face_flux( _mesh.localGrid() )
{
    if ( _mesh.haloWidth() < ReconstructorType::requiredNumGhost() )
    {
        throw std::runtime_error( "Solver: mesh halo width is smaller than "
                                  "ReconstructorType::requiredNumGhost()" );
    }
}

//---------------------------------------------------------------------------//
Solver::Solver( MPI_Comm comm, const io::SimulationInput& input )
    : _params( input.eos_params )
    , _boundaries( input.boundaries )
    , _amr_cfg( input.amr )
    , _mesh( comm, input.low_corner, input.high_corner, input.num_cells,
             input.periodic, ReconstructorType::requiredNumGhost(),
             input.amr.effectiveMaxLevel(), input.amr.block_cells,
             input.amr.refine_dim )
    , _state( "conserved_state", _mesh.localGrid() )
    , _stage( "rk_stage", _mesh.localGrid() )
    , _rhs( "rhs", _mesh.localGrid() )
    , _face_flux( _mesh.localGrid() )
    , _cfl( input.cfl )
    , _max_time( input.max_time )
    , _max_steps( input.max_steps )
    , _output_cfg( input.output )
{
    cases::initializeCaseByName<ModelType>( input.case_name, _mesh, _state,
                                            _params );
    prepareGhosts( _state );

    const int max_lvl = _mesh.maxLevel();
    for ( int pass = 0; pass < max_lvl; ++pass )
    {
        const auto flags = amr::evaluateLohnerFlags<ModelType>(
            _mesh, _state, _params, _amr_cfg );
        if ( !_mesh.adapt( flags, _amr_cfg.safety_zone ) )
            break;

        allocateFieldsForMesh( true );
        cases::initializeCaseByName<ModelType>( input.case_name, _mesh, _state,
                                                _params );
        prepareGhosts( _state );
    }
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
    _face_flux = face_flux_type( lg );
}

//---------------------------------------------------------------------------//
void Solver::prepareGhosts( field_type& u ) const
{
    // Device-copyable predicate: params held by value so halo pack kernels
    // can invoke it on any execution space.
    const amr::AdmissibleStatePred<ModelType> is_admissible{ _params };
    auto fill_level_bc = [this, &u]( const int level )
    { _boundaries.fillPhysicalBoundaries( _mesh, u, level ); };
    u.fillGhosts( is_admissible, fill_level_bc );
}

//---------------------------------------------------------------------------//
Scalar Solver::computeDt( const Scalar cfl ) const
{
    using cfl_type = HyperbolicCFL<ModelType, SoundSpeedType>;
    return cfl_type::computeDt( _state, _mesh, _params, cfl );
}

//---------------------------------------------------------------------------//
bool Solver::applyAdaptation(
    const std::vector<Cabana::Grid::RefineFlag>& local_flags )
{
    auto old_local_grid = _mesh.localGrid();
    if ( !_mesh.adapt( local_flags, _amr_cfg.safety_zone ) )
        return false;

    field_type next_state( "conserved_state", _mesh.localGrid() );
    auto is_admissible = [this]( const Scalar* cons ) noexcept
    { return amr::isAdmissibleState<ModelType>( cons, _params ); };
    Cabana::Grid::transferAdaptiveArrayOnRegrid(
        *old_local_grid, _state.array(), *_mesh.localGrid(), next_state.array(),
        is_admissible );

    _state = std::move( next_state );
    allocateFieldsForMesh( false );
    prepareGhosts( _state );
    return true;
}

//---------------------------------------------------------------------------//
bool Solver::regrid()
{
    if ( _mesh.maxLevel() == 0 )
        return false;

    prepareGhosts( _state );
    const auto flags =
        amr::evaluateLohnerFlags<ModelType>( _mesh, _state, _params, _amr_cfg );
    return applyAdaptation( flags );
}

//---------------------------------------------------------------------------//
bool Solver::regridWithFlags(
    const std::vector<Cabana::Grid::RefineFlag>& local_flags )
{
    if ( _mesh.maxLevel() == 0 )
        return false;

    prepareGhosts( _state );
    return applyAdaptation( local_flags );
}

//---------------------------------------------------------------------------//
std::string Solver::writePlotFile( const io::SiloConfig& io_cfg ) const
{
    return io::writeSiloPlotfile<WritePolicy>( _mesh, _state, _params, _step,
                                               _time, io_cfg );
}

//---------------------------------------------------------------------------//
void Solver::evolve( const Scalar t_end, const Scalar cfl,
                     const io::SiloConfig& io_cfg, const int max_steps )
{
    if ( io_cfg.plot_interval > 0 && _step == 0 )
        writePlotFile( io_cfg );

    int last_written_step = ( io_cfg.plot_interval > 0 && _step == 0 ) ? 0 : -1;
    ProgressDisplay progress( _mesh.globalGrid()->commRank(), _time, t_end,
                              _step, max_steps );
    Scalar last_dt = Scalar( 0.0 );

    auto rhs_fn = [this]( field_type& stage_state, field_type& rhs_out,
                          const Scalar /*stage_time*/ )
    {
        prepareGhosts( stage_state );
        equation::computeRHS<ModelType, ReconstructorType, RiemannType>(
            rhs_out, stage_state, _face_flux, _mesh, _params );
    };

    while ( _time < t_end && _step < max_steps )
    {
        Scalar dt = computeDt( cfl );
        if ( _time + dt > t_end )
            dt = t_end - _time;
        last_dt = dt;

        IntegratorType::advance( rhs_fn, _state, _stage, _rhs, _time, dt );
        _time += dt;
        ++_step;

        if ( _mesh.maxLevel() > 0 && _amr_cfg.regrid_interval > 0 &&
             ( _step % _amr_cfg.regrid_interval == 0 ) )
        {
            regrid();
        }

        if ( io_cfg.plot_interval > 0 && ( _step % io_cfg.plot_interval == 0 ) )
        {
            writePlotFile( io_cfg );
            last_written_step = _step;
        }

        progress.update( _step, _time, dt, _mesh.numGlobalBlocks() );
    }
    prepareGhosts( _state );

    if ( io_cfg.plot_interval > 0 && _step != last_written_step )
        writePlotFile( io_cfg );

    progress.finish( _step, _time, last_dt, _mesh.numGlobalBlocks() );
}

//---------------------------------------------------------------------------//
void Solver::run() { evolve( _max_time, _cfl, _output_cfg, _max_steps ); }

} // namespace run
} // namespace heliosk

#include "run/solver.hpp"

#include <stdexcept>

#include "case/case_registry.hpp"
#include "equation/rhs.hpp"
#include "io/silo_writer.hpp"
#include "mesh/partitioner.hpp"
#include "run/cfl.hpp"

namespace heliosk
{
namespace run
{

//---------------------------------------------------------------------------//
Solver::Solver( const mesh_type& mesh, const params_type& params,
                const boundary_set_type& boundaries )
    : _mesh( mesh )
    , _params( params )
    , _boundaries( boundaries )
    , _state( "conserved_state", mesh.localGrid() )
    , _stage( "rk_stage", mesh.localGrid() )
    , _rhs( "rhs", mesh.localGrid() )
    , _face_flux( mesh.localGrid() )
{
    if ( _mesh.haloWidth() < ReconstructorType::requiredNumGhost() )
    {
        throw std::runtime_error( "Solver: mesh halo width is smaller than "
                                  "ReconstructorType::requiredNumGhost()" );
    }
}

//---------------------------------------------------------------------------//
Solver::Solver( MPI_Comm comm, const io::SimulationInput& input )
    : Solver( mesh_type( comm, input.low_corner, input.high_corner,
                         input.num_cells, input.periodic,
                         ReconstructorType::requiredNumGhost(),
                         mesh::makeBlockPartitioner<Dim>(
                             comm, input.num_cells,
                             ReconstructorType::requiredNumGhost(),
                             input.decompose ) ),
              input.eos_params, input.boundaries )
{
    _cfl = input.cfl;
    _max_time = input.max_time;
    _max_steps = input.max_steps;
    _output_cfg = input.output;

    cases::initializeCaseByName<ModelType>( input.case_name, _mesh, _state,
                                            _params );
    prepareGhosts( _state );
}

//---------------------------------------------------------------------------//
Solver::Solver( MPI_Comm comm, const std::string& yaml_path )
    : Solver( comm, io::loadInputFile( yaml_path ) )
{
}

//---------------------------------------------------------------------------//
void Solver::prepareGhosts( field_type& u ) const
{
    u.fillGhosts();
    _boundaries.fillPhysicalBoundaries( _mesh, u );
}

//---------------------------------------------------------------------------//
Scalar Solver::computeDt( const Scalar cfl ) const
{
    using cfl_type = HyperbolicCFL<ModelType, SoundSpeedType>;
    return cfl_type::computeDt( _state, _mesh, _params, cfl );
}

//---------------------------------------------------------------------------//
void Solver::advanceTimeStep( const Scalar dt )
{
    auto rhs_fn = [this]( field_type& stage_state, field_type& rhs_out,
                          const Scalar /*stage_time*/ )
    {
        prepareGhosts( stage_state );
        equation::computeRHS<ModelType, ReconstructorType, RiemannType>(
            rhs_out, stage_state, _face_flux, _mesh, _params );
    };

    IntegratorType::advance( rhs_fn, _state, _stage, _rhs, _time, dt );
    _time += dt;
    ++_step;
}

//---------------------------------------------------------------------------//
void Solver::advanceTo( const Scalar t_end, const Scalar cfl,
                        const int max_steps )
{
    while ( _time < t_end && _step < max_steps )
    {
        Scalar dt = computeDt( cfl );
        if ( _time + dt > t_end )
            dt = t_end - _time;
        advanceTimeStep( dt );
    }
    prepareGhosts( _state );
}

//---------------------------------------------------------------------------//
std::string Solver::writePlotFile( const io::SiloConfig& io_cfg ) const
{
    return io::writeSiloPlotfile<WritePolicy>( _mesh, _state, _params, _step,
                                               _time, io_cfg );
}

//---------------------------------------------------------------------------//
void Solver::advanceToWithOutput( const Scalar t_end, const Scalar cfl,
                                  const io::SiloConfig& io_cfg,
                                  const int max_steps )
{
    if ( io_cfg.plot_interval > 0 && _step == 0 )
        writePlotFile( io_cfg );

    int last_written_step = ( io_cfg.plot_interval > 0 && _step == 0 ) ? 0 : -1;
    while ( _time < t_end && _step < max_steps )
    {
        Scalar dt = computeDt( cfl );
        if ( _time + dt > t_end )
            dt = t_end - _time;
        advanceTimeStep( dt );

        if ( io_cfg.plot_interval > 0 && ( _step % io_cfg.plot_interval == 0 ) )
        {
            writePlotFile( io_cfg );
            last_written_step = _step;
        }
    }
    prepareGhosts( _state );
    if ( io_cfg.plot_interval > 0 && _step != last_written_step )
        writePlotFile( io_cfg );
}

//---------------------------------------------------------------------------//
void Solver::run()
{
    advanceToWithOutput( _max_time, _cfl, _output_cfg, _max_steps );
}

} // namespace run
} // namespace heliosk

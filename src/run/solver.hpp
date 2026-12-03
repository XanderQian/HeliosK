#ifndef HELIOSK_RUN_SOLVER_HPP
#define HELIOSK_RUN_SOLVER_HPP

#include <string>

#include <mpi.h>

#include "boundary/boundary_set.hpp"
#include "config.hpp"
#include "equation/flux_workspace.hpp"
#include "field/field.hpp"
#include "io/input.hpp"
#include "io/io_config.hpp"
#include "mesh/mesh.hpp"

namespace heliosk
{
namespace run
{

//---------------------------------------------------------------------------//
/*!
  \file solver.hpp
  \brief Non-templated time-marching driver configured via config.hpp + YAML.

  Physics, reconstruction, Riemann solver, time integrator, and output policy
  are selected at compile time in config.hpp; problem case selection, mesh
  sizing, boundary conditions, CFL/stop limits, and output schedule are loaded
  at runtime from YAML via io::SimulationInput.
*/
class Solver
{
  public:
    using model_type = ModelType;
    using params_type = EOSParams;
    using mesh_type = mesh::Mesh<Scalar, Dim>;
    using field_type =
        field::Field<Scalar, Dim, ModelType::CIdx::ncons, Cabana::Grid::Cell,
                     LayoutType, MemorySpace>;
    using workspace_type = equation::FaceFluxWorkspace<field_type>;
    using boundary_set_type = boundary::BoundarySet<ModelType, Dim>;

    //! Construct directly from an existing mesh (programmatic / unit tests).
    Solver( const mesh_type& mesh, const params_type& params,
            const boundary_set_type& boundaries = {} );

    //! Construct mesh, boundaries, and case initial state from parsed YAML.
    Solver( MPI_Comm comm, const io::SimulationInput& input );

    //! Load a YAML input file, initialize the selected case, and prepare to
    //! run.
    Solver( MPI_Comm comm, const std::string& yaml_path );

    field_type& state() { return _state; }
    const field_type& state() const { return _state; }
    const mesh_type& mesh() const { return _mesh; }
    const params_type& params() const { return _params; }
    const io::SiloConfig& outputConfig() const { return _output_cfg; }

    Scalar time() const { return _time; }
    int stepCount() const { return _step; }

    //! Synchronize MPI ghosts and physical boundaries on a conservative field.
    void prepareGhosts( field_type& u ) const;

    //! Compute stable time step from the current state.
    Scalar computeDt( Scalar cfl ) const;

    //! Advance one step with a caller-supplied dt.
    void advanceTimeStep( Scalar dt );

    //! Advance until t_end (clamping the final step to land on t_end).
    void advanceTo( Scalar t_end, Scalar cfl, int max_steps = 1000000 );

    //! Write a plotfile snapshot of the current owned state via WritePolicy.
    std::string writePlotFile( const io::SiloConfig& io_cfg = {} ) const;

    //! Advance until t_end while writing plotfiles every io_cfg.plot_interval
    //! steps (plus step 0 and the final step when plot_interval > 0).
    void advanceToWithOutput( Scalar t_end, Scalar cfl,
                              const io::SiloConfig& io_cfg,
                              int max_steps = 1000000 );

    //! Execute the full simulation configured by YAML / SimulationInput.
    void run();

  private:
    mesh_type _mesh;
    params_type _params;
    boundary_set_type _boundaries;
    field_type _state;
    field_type _stage;
    field_type _rhs;
    workspace_type _workspace;
    Scalar _cfl = 0.4;
    Scalar _max_time = 0.0;
    int _max_steps = 1000000;
    io::SiloConfig _output_cfg{};
    Scalar _time = 0.0;
    int _step = 0;
};

} // namespace run
} // namespace heliosk

#endif // end HELIOSK_RUN_SOLVER_HPP

#ifndef HELIOSK_RUN_SOLVER_HPP
#define HELIOSK_RUN_SOLVER_HPP

#include <functional>
#include <memory>
#include <string>
#include <vector>

#include <Cabana_Grid.hpp>
#include <mpi.h>

#include "amr/amr_config.hpp"
#include "boundary/boundary_set.hpp"
#include "config.hpp"
#include "equation/face_flux.hpp"
#include "field/field.hpp"
#include "ibm/cut_cell_mesh.hpp"
#include "ibm/geometry_scene.hpp"
#include "ibm/ibm_config.hpp"
#include "io/input.hpp"
#include "io/io_config.hpp"
#include "laser/energy_deposition.hpp"
#include "mesh/mesh.hpp"

namespace heliosk
{
namespace run
{

//---------------------------------------------------------------------------//
/*!
  \file solver.hpp
  \brief Unified block-parallel time-marching solver driver.

  Physics, reconstruction, Riemann solver, time integrator, and output policy
  are selected at compile time in config.hpp; problem case selection, mesh
  sizing, boundary conditions, adaptive refinement parameters, CFL/stop limits,
  and output schedule are loaded at runtime from YAML via io::SimulationInput.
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
#ifdef HELIOSK_MODEL_TWO_PHASE
    // Contact velocity, capillary pressure and surface-tension curvature.
    using face_flux_type = equation::FaceFlux<field_type, 3>;
#else
    using face_flux_type = equation::FaceFlux<field_type>;
#endif
    using boundary_set_type = boundary::BoundarySet<ModelType, Dim>;

    //! Construct directly from an existing mesh (programmatic / unit tests).
    Solver( const mesh_type& mesh, const params_type& params,
            const boundary_set_type& boundaries = {},
            const amr::AmrConfig& amr_cfg = {},
            const ibm::IbmConfig& ibm_cfg = {},
            std::shared_ptr<ibm::GeometryScene<Dim, MemorySpace>> ibm_scene =
                nullptr );

    //! Construct mesh, boundaries, and case initial state from parsed YAML.
    Solver( MPI_Comm comm, const io::SimulationInput& input );

    //! Load a YAML input file, initialize the selected case, and prepare to
    //! run.
    Solver( MPI_Comm comm, const std::string& yaml_path );

    field_type& state() { return _state; }
    const field_type& state() const { return _state; }
    const mesh_type& mesh() const { return _mesh; }
    const params_type& params() const { return _params; }
    const amr::AmrConfig& amrConfig() const { return _amr_cfg; }
    const ibm::IbmConfig& ibmConfig() const { return _ibm_cfg; }
    const io::SiloConfig& outputConfig() const { return _output_cfg; }
    bool hasIbm() const noexcept { return _cut_mesh && _cut_mesh->isActive(); }
    const ibm::CutCellMesh<Scalar, Dim, MemorySpace>*
    cutCellMesh() const noexcept
    {
        return _cut_mesh.get();
    }

    Scalar time() const { return _time; }
    int stepCount() const { return _step; }

    struct PositivityCounts
    {
        unsigned long long reconstructions;
        unsigned long long fluxes;
        unsigned long long inconclusive_splits;
    };
    //! Collective sum of face evaluations, including repeated block faces.
    PositivityCounts positivityCounts() const;

    //! Synchronize sibling/cross-rank ghosts and physical boundaries on u.
    void prepareGhosts( field_type& u,
                        const std::function<void()>& interior = {} ) const;

    //! Prepare ghosts and extrapolate solid-wall ghost layers for RHS.
    void prepareStateForRhs( field_type& u ) const;

    //! Compute stable time step from the current state.
    Scalar computeDt( Scalar cfl ) const;

    //! Evaluate Lohner indicator and conservatively regrid if topology changed.
    bool regrid();

    //! Adapt using caller-supplied per-local-block refinement flags.
    bool
    regridWithFlags( const std::vector<Cabana::Grid::RefineFlag>& local_flags );

    //! Write a plotfile snapshot of the current owned state via WritePolicy.
    std::string writePlotFile( const io::SiloConfig& io_cfg = {} ) const;

    //! Evolve until t_end while writing plotfiles every io_cfg.plot_interval
    //! steps (plus step 0 and the final step when plot_interval > 0).
    //! plot_time_interval additionally clips steps to physical output times.
    //! An invalid stage throws on all ranks. The state advances in place
    //! and must not be reused after such a failure.
    void evolve( Scalar t_end, Scalar cfl, const io::SiloConfig& io_cfg = {},
                 int max_steps = 1000000 );

    //! Execute the full simulation configured by YAML / SimulationInput.
    void run();

    //! Collectively check the physical state or a forward Euler trial.
    void validateState( const field_type& state, const char* operation,
                        int stage = 0, const field_type* rhs = nullptr,
                        Scalar dt = 0 ) const;

  private:
    bool useIbm() const noexcept
    {
        return _ibm_cfg.enable && _ibm_scene && !_ibm_scene->empty();
    }
    void allocateFieldsForMesh( bool allocate_state );
    void rebuildCutCells();
    void sanitizeSolidCells( field_type& u ) const;
    bool
    applyAdaptation( const std::vector<Cabana::Grid::RefineFlag>& local_flags );

    params_type _params{};
    boundary_set_type _boundaries{};
    amr::AmrConfig _amr_cfg{};
    ibm::IbmConfig _ibm_cfg{};
    std::shared_ptr<ibm::GeometryScene<Dim, MemorySpace>> _ibm_scene;
    mesh_type _mesh;
    std::unique_ptr<ibm::CutCellMesh<Scalar, Dim, MemorySpace>> _cut_mesh;
    field_type _state;
    field_type _stage;
    field_type _rhs;
    field_type _tentative_state;
    face_flux_type _face_flux;
    Scalar _cfl = 0.4;
    Scalar _max_time = 0.0;
    int _max_steps = 1000000;
    io::SiloConfig _output_cfg{};
    std::unique_ptr<laser::EnergyDeposition> _laser;
    Scalar _time = 0.0;
    int _step = 0;
};

} // namespace run
} // namespace heliosk

#endif // end HELIOSK_RUN_SOLVER_HPP

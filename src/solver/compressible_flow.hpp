//---------------------------------------------------------------------------//
/*!
  \file compressible_flow.hpp
  \brief Unified block-parallel time-marching solver driver.

  Physics, reconstruction, Riemann solver, time integrator, and output policy
  are selected at compile time in solver/compressible_scheme.hpp; problem case
  selection, mesh sizing, boundary conditions, adaptive refinement parameters,
  CFL/stop limits, and output schedule are loaded at runtime from YAML via
  io::SimulationInput.
*/
#ifndef HELIOSK_SOLVER_COMPRESSIBLE_FLOW_HPP
#define HELIOSK_SOLVER_COMPRESSIBLE_FLOW_HPP

#include <functional>
#include <memory>
#include <string>
#include <vector>

#include <Cabana_Grid.hpp>
#include <mpi.h>

#include "amr/amr_config.hpp"
#include "boundary/physical_boundary.hpp"
#include "finite_volume/face_flux.hpp"
#include "ibm/cut_cell_mesh.hpp"
#include "ibm/ibm_config.hpp"
#include "ibm/solid_geometry.hpp"
#include "io/plot_frame.hpp"
#include "io/plot_schedule.hpp"
#include "io/simulation_input.hpp"
#include "laser/energy_deposition.hpp"
#include "mesh/field.hpp"
#include "mesh/mesh.hpp"
#include "solver/compressible_scheme.hpp"
#ifdef HELIOSK_MODEL_SHARP_CUT_CELL
#include "multiphase/level_set.hpp"
#endif

namespace heliosk
{
namespace solver
{
class CompressibleFlow
{
  public:
#ifdef HELIOSK_MODEL_TWO_PHASE
    // Contact velocity, capillary pressure and surface-tension curvature.
    using FaceFluxes = finite_volume::FaceFlux<ConservedField, 3>;
#else
    using FaceFluxes = finite_volume::FaceFlux<ConservedField>;
#endif
    using BoundaryConditions = boundary::DomainBoundary<ModelType, Dim>;

    //! Construct directly from an existing mesh (programmatic / unit tests).
    CompressibleFlow( const FlowMesh& mesh, const EOSParams& params,
                      const BoundaryConditions& boundaries = {},
                      const amr::AmrConfig& amr_cfg = {},
                      const ibm::IbmConfig& ibm_cfg = {},
                      std::shared_ptr<ibm::SolidGeometry<Dim, MemorySpace>>
                          ibm_scene = nullptr );

    //! Construct mesh, boundaries, and case initial state from parsed YAML.
    CompressibleFlow( MPI_Comm comm, const io::SimulationInput& input );

    //! Load a YAML input file, initialize the selected case, and prepare to
    //! run.
    CompressibleFlow( MPI_Comm comm, const std::string& yaml_path );

    ConservedField& state() { return _state; }
    const ConservedField& state() const { return _state; }
    const FlowMesh& mesh() const { return _mesh; }
    const EOSParams& params() const { return _params; }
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
    Scalar depositedEnergy() const
    {
        return _laser ? _laser->depositedEnergy() : 0;
    }
#ifdef HELIOSK_MODEL_FEOS
    //! Global integrals with the same volume measure as the flow equations.
    struct Ablation
    {
        Scalar mass, energy, vapor_mass;
        //! Hot, dilute tin beyond the original sphere and its mass mean Z.
        Scalar plume_mass, plume_charge;
        Scalar exterior_mass, peak_temperature;
        Scalar outflow, radiation, escaped, advected;
    };
    Ablation ablation() const;
#endif

    struct PositivityCounts
    {
        unsigned long long reconstructions;
        unsigned long long fluxes;
        unsigned long long inconclusive_splits;
    };
    //! Collective sum of face evaluations, including repeated block faces.
    PositivityCounts positivityCounts() const;

    //! Synchronize sibling/cross-rank ghosts and physical boundaries on u.
    void prepareGhosts( ConservedField& u,
                        const std::function<void()>& interior = {},
                        const ConservedField::ExecutionSpace& exec = {} ) const;

    //! Prepare ghosts and extrapolate solid-wall ghost layers for RHS.
    void
    prepareStateForRhs( ConservedField& u,
                        const ConservedField::ExecutionSpace& exec = {} ) const;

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
    void validateState( const ConservedField& state, const char* operation,
                        int stage = 0, const ConservedField* rhs = nullptr,
                        Scalar dt = 0 ) const;

    // NVCC requires public enclosing methods for extended device lambdas.
    //! Sample all owned plot variables, including any radiation groups.
    void samplePlot( io::PlotFrame& frame ) const;
#ifdef HELIOSK_MODEL_FEOS
    //! Local outward energy flux integrated over the physical boundary.
    Scalar boundaryPower() const;
#endif

  private:
    friend class SSPRK3Graph;
    void exchangeGhosts( ConservedField& u,
                         const std::function<void()>& interior,
                         const ConservedField::ExecutionSpace& exec,
                         int width = -1 ) const;
    bool useIbm() const noexcept
    {
        return _ibm_cfg.enable && _ibm_scene && !_ibm_scene->empty();
    }
    void allocateFieldsForMesh( bool allocate_state );
    void rebuildCutCells();
    std::vector<Cabana::Grid::RefineFlag> refinementFlags();
    bool
    applyAdaptation( const std::vector<Cabana::Grid::RefineFlag>& local_flags );

    EOSParams _params{};
    BoundaryConditions _boundaries{};
    amr::AmrConfig _amr_cfg{};
    ibm::IbmConfig _ibm_cfg{};
    std::shared_ptr<ibm::SolidGeometry<Dim, MemorySpace>> _ibm_scene;
    FlowMesh _mesh;
    std::unique_ptr<ibm::CutCellMesh<Scalar, Dim, MemorySpace>> _cut_mesh;
    ConservedField _state;
    ConservedField _stage;
    ConservedField _rhs;
    ConservedField _tentative_state;
    FaceFluxes _face_flux;
#ifdef HELIOSK_MODEL_SHARP_CUT_CELL
    multiphase::sharp::DistanceBand _distance_band;
#elif defined( HELIOSK_MODEL_SHARP_INTERFACE )
    Kokkos::View<int, MemorySpace> _phase_error{ "sharp_phase_error" };
#endif
    Scalar _cfl = 0.4;
    Scalar _max_time = 0.0;
    int _max_steps = 1000000;
    io::SiloConfig _output_cfg{};
    io::CheckpointSchedule _checkpoints{};
    std::uint64_t _checkpoint_identity = 0;
    std::unique_ptr<laser::EnergyDeposition> _laser;
#ifdef HELIOSK_MODEL_FEOS
    std::unique_ptr<radiation::Transport> _transport;
    Scalar _outflow_energy = 0;
#endif
    Scalar _time = 0.0;
    int _step = 0;
};

} // namespace solver
} // namespace heliosk

#endif // end HELIOSK_SOLVER_COMPRESSIBLE_FLOW_HPP

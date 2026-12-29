//---------------------------------------------------------------------------//
/*!
  \file simulation_input.hpp
  \brief YAML simulation input configuration and parser interface.

  Parses runtime orchestration parameters (case selector, mesh extents/cells/
  periodicity, EOS parameters, boundary conditions, CFL/time/step limits, and
  plotfile output schedule/path) from YAML via yaml-cpp. Standard cases keep
  state constants inside src/initial_conditions/; laser droplets take explicit
  SI parameters.
*/
#ifndef HELIOSK_IO_SIMULATION_INPUT_HPP
#define HELIOSK_IO_SIMULATION_INPUT_HPP

#include <array>
#include <string>

#include "amr/amr_config.hpp"
#include "boundary/physical_boundary.hpp"
#include "ibm/ibm_config.hpp"
#include "initial_conditions/two_phase_droplet.hpp"
#include "io/checkpoint.hpp"
#include "io/plot_schedule.hpp"
#include "laser/laser_config.hpp"
#include "model/compressible_state.hpp"
#ifdef HELIOSK_MODEL_FEOS
#include "radiation/transport.hpp"
#endif

namespace heliosk
{
namespace io
{
struct SimulationInput : CheckpointSchedule
{
    std::string case_name;
    bool axisymmetric = false; //!< In 2D use (z,r) without swirl.

    std::array<Scalar, Dim> low_corner{};
    std::array<Scalar, Dim> high_corner{};
    std::array<int, Dim> num_cells{};
    std::array<bool, Dim> periodic{};
    // Permission to decompose each dimension over multiple MPI ranks.
    // Treated as a permission rather than a mandate: a dimension is only
    // split when the per-rank width still covers the halo width, otherwise
    // it is pinned to a single rank (see mesh/partitioner.hpp). Defaults to
    // all-true, the fully automatic shape-aware decomposition.
    std::array<bool, Dim> decompose{};

    EOSParams eos_params{};
#ifdef HELIOSK_MODEL_FEOS
    std::string eos_table;
    radiation::Config radiation{};
#endif
    boundary::DomainBoundary<ModelType, Dim> boundaries{};

    Scalar cfl = 0.4;
    Scalar max_time = 0.0;
    int max_steps = 1000000;

    SiloConfig output{};
    amr::AmrConfig amr{};
    ibm::IbmConfig ibm{};
    laser::LaserConfig laser{};
    initial_conditions::TwoPhaseDropletConfig two_phase{};

    SimulationInput()
    {
        low_corner.fill( Scalar( 0.0 ) );
        high_corner.fill( Scalar( 1.0 ) );
        num_cells.fill( 16 );
        periodic.fill( false );
        decompose.fill( true );
    }
};

//! Load and validate SimulationInput from a YAML file on disk.
SimulationInput loadInputFile( const std::string& yaml_path );

//! Parse and validate SimulationInput from an in-memory YAML string.
SimulationInput parseInputString( const std::string& yaml_text );

} // namespace io
} // namespace heliosk

#endif // end HELIOSK_IO_SIMULATION_INPUT_HPP

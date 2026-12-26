//---------------------------------------------------------------------------//
/*!
  \file compressible_checkpoint.hpp
  \brief Restart a complete compressible step on a repartitioned forest.
*/
#ifndef HELIOSK_IO_COMPRESSIBLE_CHECKPOINT_HPP
#define HELIOSK_IO_COMPRESSIBLE_CHECKPOINT_HPP

#include "io/simulation_input.hpp"
#include "laser/energy_deposition.hpp"

namespace heliosk
{
namespace io
{
namespace checkpoint
{
//---------------------------------------------------------------------------//
//! Native binary prefix. No ghost cells, execution policies or MPI rank IDs.
struct FlowHeader
{
    std::uint64_t signature = 0x484b434600000001ULL;
    std::uint64_t identity = 0;
    Scalar time = 0, dt = 0, source_dt = 0, deposited_energy = 0;
    std::array<unsigned long long, 3> limits{};
    int step = 0, count = 0;
};

std::uint64_t flowIdentity( const FlowMesh& mesh,
                            const SimulationInput& input );

FlowHeader restoreMesh( const std::string& path, FlowMesh& mesh,
                        std::uint64_t identity, const SimulationInput& input );

//! Load the conserved variables and the last laser heat source on the new grid.
void readFlow( const std::string& path, const FlowMesh& mesh,
               const ConservedField& state, const FlowHeader& h,
               laser::EnergyDeposition* laser );

std::string writeFlow( const std::string& directory, const FlowMesh& mesh,
                       const ConservedField& state, const EOSParams& params,
                       FlowHeader h, const laser::EnergyDeposition* laser );

} // namespace checkpoint
} // namespace io
} // namespace heliosk
#endif // end HELIOSK_IO_COMPRESSIBLE_CHECKPOINT_HPP

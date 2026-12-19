//---------------------------------------------------------------------------//
/*!
  \file incompressible_vof.hpp
  \brief Incompressible two-phase solver on a three-dimensional block mesh.
*/
#ifndef HELIOSK_SOLVER_INCOMPRESSIBLE_VOF_HPP
#define HELIOSK_SOLVER_INCOMPRESSIBLE_VOF_HPP

#include <string>

#include <mpi.h>

#include "vof/droplet_input.hpp"

namespace heliosk
{
namespace solver
{
//---------------------------------------------------------------------------//
class IncompressibleVof
{
  public:
    //! Read the post-impulse case configuration on the supplied communicator.
    IncompressibleVof( MPI_Comm comm, const std::string& yaml_path );

    //! Run the configured initial value problem up to the requested time.
    void run();

  private:
    MPI_Comm _comm;
    vof::DropletInput _input;
};

} // namespace solver
} // namespace heliosk

#endif // end HELIOSK_SOLVER_INCOMPRESSIBLE_VOF_HPP

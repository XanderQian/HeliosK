#ifndef HELIOSK_RUN_INS_VOF_HPP
#define HELIOSK_RUN_INS_VOF_HPP

//---------------------------------------------------------------------------//
/*!
  \file ins_vof.hpp
  \brief Incompressible two-phase solver on a three-dimensional block mesh.
*/
#include <string>

#include <mpi.h>

#include "vof/input.hpp"

namespace heliosk
{
namespace run
{
//---------------------------------------------------------------------------//
class InsVofSolver
{
  public:
    //! Read the post-impulse case configuration on the supplied communicator.
    InsVofSolver( MPI_Comm comm, const std::string& yaml_path );

    //! Run the configured initial value problem up to the requested time.
    void run();

  private:
    MPI_Comm _comm;
    vof::Input _input;
};

} // namespace run
} // namespace heliosk

#endif // end HELIOSK_RUN_INS_VOF_HPP

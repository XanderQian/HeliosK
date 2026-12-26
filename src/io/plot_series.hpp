//---------------------------------------------------------------------------//
/*!
  \file plot_series.hpp
  \brief Ordered publication of snapshots from a single time integration.
*/
#ifndef HELIOSK_IO_PLOT_SERIES_HPP
#define HELIOSK_IO_PLOT_SERIES_HPP

#include <future>

#include "io/plot_frame.hpp"
#include "io/plot_schedule.hpp"

namespace heliosk
{
namespace io
{
//! The solver fills one snapshot while a single outstanding write owns the
//! other.
class PlotSeries
{
  public:
    PlotSeries( const SiloConfig& cfg, MPI_Comm comm );
    PlotFrame& nextFrame() { return _next; }
    void publish();
    //! Wait for the final write and report any I/O failure to the solver.
    void finish();

  private:
    SiloConfig _cfg;
    PlotFrame _next;
    std::future<PlotFrame> _pending;
    MPI_Comm _comm;
};

//! Synchronous by contract, including direct calls outside the time loop.
std::string writePlotFrame( PlotFrame& frame, const SiloConfig& cfg,
                            MPI_Comm comm );
} // namespace io
} // namespace heliosk

#endif // end HELIOSK_IO_PLOT_SERIES_HPP

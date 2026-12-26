//---------------------------------------------------------------------------//
/*!
  \file plot_schedule.hpp
  \brief Plotfile intervals, naming and format.
*/
#ifndef HELIOSK_IO_PLOT_SCHEDULE_HPP
#define HELIOSK_IO_PLOT_SCHEDULE_HPP

#include <string>

namespace heliosk
{
namespace io
{
enum class PlotFormat
{
    Silo,
    Hdf5
};

struct SiloConfig
{
    std::string output_dir = "output";
    std::string prefix = "plt";
    int step_digits = 5;
    //! Use physical time instead of step count in plotfile names.
    bool filename_by_time = false;
    //! Decimal places when naming plotfiles by physical time.
    int time_digits = 6;
    int num_groups = 1;
    int plot_interval = 0;
    //! Physical-time output spacing; zero disables this schedule.
    double plot_time_interval = 0.0;
    PlotFormat format = PlotFormat::Silo;
    //! Coalesce only adjacent blocks at the same refinement level.
    bool merge_blocks = false;
    //! Overlap a single-rank write with the next interval of time steps.
    bool asynchronous = false;
};

} // namespace io
} // namespace heliosk

#endif // end HELIOSK_IO_PLOT_SCHEDULE_HPP

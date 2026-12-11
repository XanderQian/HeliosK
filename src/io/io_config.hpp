#ifndef HELIOSK_IO_IO_CONFIG_HPP
#define HELIOSK_IO_IO_CONFIG_HPP

#include <string>

namespace heliosk
{
namespace io
{

//---------------------------------------------------------------------------//
/*!
  \file io_config.hpp
  \brief Lightweight runtime options for plotfile output.
*/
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
};

} // namespace io
} // namespace heliosk

#endif // end HELIOSK_IO_IO_CONFIG_HPP

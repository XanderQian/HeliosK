//---------------------------------------------------------------------------//
/*!
  \file plot_frame.hpp
  \brief Owned, ghost-free cell data at one physical time.
*/
#ifndef HELIOSK_IO_PLOT_FRAME_HPP
#define HELIOSK_IO_PLOT_FRAME_HPP

#include <array>
#include <cstddef>
#include <filesystem>
#include <string>
#include <vector>

#include <mpi.h>

#include "math/precision.hpp"

namespace heliosk
{
namespace io
{
//! Rectangular region of a single AMR level. Indices count the original blocks.
struct PlotPatch
{
    int level;
    std::array<int, Dim> index;
    std::array<int, Dim> cells;
    std::array<Scalar, Dim> low;
    std::array<Scalar, Dim> spacing;
    std::size_t offset;
};

//! All fields share the same patch offsets, with x varying fastest.
struct PlotFrame
{
    int cycle = 0;
    Scalar time = 0;
    std::vector<PlotPatch> patches;
    std::vector<std::string> names;
    std::vector<std::vector<Scalar>> values;
    std::vector<int> cell_types;

    //! Verify complete, non-overlapping cell spans before any rearrangement.
    bool validShape() const;

    //! Join face-adjacent blocks without interpolating cell data.
    void mergeBlocks();
};

namespace silo
{
std::string groupRelativeFilename( const std::string& base_tag, int group_id );
} // namespace silo

//! MPI_COMM_NULL selects the single-file path without MPI calls.
void writeSiloFrame( const PlotFrame& frame, const std::filesystem::path& path,
                     MPI_Comm comm = MPI_COMM_NULL, int num_groups = 1 );

#ifdef HELIOSK_ENABLE_HDF5
void writeHdf5Frame( const PlotFrame& frame,
                     const std::filesystem::path& path );
#endif

} // namespace io
} // namespace heliosk

#endif // end HELIOSK_IO_PLOT_FRAME_HPP

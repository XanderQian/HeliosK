#ifndef HELIOSK_MESH_PARTITIONER_HPP
#define HELIOSK_MESH_PARTITIONER_HPP

#include <array>
#include <cstddef>
#include <stdexcept>
#include <string>

#include <Cabana_Grid.hpp>
#include <mpi.h>

namespace heliosk
{
namespace mesh
{

//---------------------------------------------------------------------------//
/*!
  \file partitioner.hpp
  \brief Resolution of the MPI block decomposition from mesh shape and user
  configuration.

  Cabana's stock DimBlockPartitioner distributes ranks with MPI_Dims_create
  without looking at the mesh shape at all, so a thin dimension can end up
  split across more ranks than it has cells. The pairwise halo exchange
  fundamentally requires every dimension decomposed over multiple ranks to
  provide at least halo_width owned cells per rank (enforced by Cabana at
  halo construction). Dimensions confined to a single rank are always valid:
  periodic ones are filled exactly by modulo index wrapping, non-periodic
  ones are the boundary module's business.

  resolveRanksPerDimension therefore treats decompose[d] as a permission,
  not a mandate: a dimension is only ever split if the resulting per-rank
  width still covers the halo width. Dimensions that fail the check are
  pinned to one rank and the remaining ranks are redistributed, iterating
  because redistribution can starve a previously healthy dimension. The
  loop terminates within NumDim rounds since every round pins at least one
  additional dimension.
*/

//---------------------------------------------------------------------------//
/*!
  \brief Resolve how many MPI ranks each dimension is decomposed over.

  \param comm        MPI communicator the mesh is decomposed on.
  \param num_cells   Global number of cells in each dimension.
  \param halo_width  Ghost layer width required by the numerics.
  \param decompose   Permission flag per dimension: false pins the dimension
                     to a single rank unconditionally, true allows
                     decomposition subject to the halo-width feasibility
                     check. Passing all-true yields the fully automatic
                     decomposition.
  \return Ranks per dimension whose product equals the communicator size.
  \throws std::runtime_error if the communicator cannot be accommodated at
          all, e.g. every dimension is pinned or too narrow while more than
          one rank must be placed.
*/
template <std::size_t NumDim>
std::array<int, NumDim> resolveRanksPerDimension(
    MPI_Comm comm, const std::array<int, NumDim>& num_cells,
    const int halo_width, const std::array<bool, NumDim>& decompose )
{
    int comm_size = 1;
    MPI_Comm_size( comm, &comm_size );

    std::array<bool, NumDim> pinned;
    for ( std::size_t d = 0; d < NumDim; ++d )
        pinned[d] = !decompose[d];

    std::array<int, NumDim> ranks;
    for ( std::size_t iter = 0; iter <= NumDim; ++iter )
    {
        // Pinned dimensions are fixed at one rank; MPI_Dims_create only
        // redistributes the remaining (zero) entries in a balanced way.
        bool any_free = false;
        for ( std::size_t d = 0; d < NumDim; ++d )
        {
            ranks[d] = pinned[d] ? 1 : 0;
            if ( !pinned[d] )
                any_free = true;
        }
        if ( !any_free )
            break;
        MPI_Dims_create( comm_size, static_cast<int>( NumDim ), ranks.data() );

        // Pin free dimensions whose decomposition is infeasible. A width of
        // exactly halo_width cells per rank is sufficient.
        bool pinned_any = false;
        for ( std::size_t d = 0; d < NumDim; ++d )
        {
            if ( !pinned[d] && ranks[d] > 1 &&
                 num_cells[d] / ranks[d] < halo_width )
            {
                pinned[d] = true;
                pinned_any = true;
            }
        }
        if ( !pinned_any )
            break;
    }

    int product = 1;
    for ( std::size_t d = 0; d < NumDim; ++d )
        product *= ranks[d];
    if ( product != comm_size )
        throw std::runtime_error(
            "heliosk::mesh::resolveRanksPerDimension: cannot place " +
            std::to_string( comm_size ) +
            " MPI ranks on this mesh: every dimension is either pinned by "
            "the user or narrower than the halo width once decomposed" );

    return ranks;
}

//---------------------------------------------------------------------------//
/*!
  \brief Build a Cabana ManualBlockPartitioner from the resolved decomposition.
  Arguments and semantics as in resolveRanksPerDimension.
*/
template <std::size_t NumDim>
Cabana::Grid::ManualBlockPartitioner<NumDim>
makeBlockPartitioner( MPI_Comm comm, const std::array<int, NumDim>& num_cells,
                      const int halo_width,
                      const std::array<bool, NumDim>& decompose )
{
    return Cabana::Grid::ManualBlockPartitioner<NumDim>(
        resolveRanksPerDimension<NumDim>( comm, num_cells, halo_width,
                                          decompose ) );
}

} // namespace mesh
} // namespace heliosk

#endif // end HELIOSK_MESH_PARTITIONER_HPP

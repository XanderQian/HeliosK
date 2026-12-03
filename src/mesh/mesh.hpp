#ifndef HELIOSK_MESH_MESH_HPP
#define HELIOSK_MESH_MESH_HPP

#include <array>
#include <cstddef>
#include <memory>

#include <Cabana_Grid.hpp>
#include <mpi.h>

namespace heliosk
{
namespace mesh
{

//---------------------------------------------------------------------------//
/*!
  \file mesh.hpp
  \brief Structured mesh block: geometry, decomposition, and local grid.

  Wraps the three Cabana::Grid infrastructure layers as one object:

    1. GlobalMesh - the physical geometry: domain extents and cell counts;
    2. GlobalGrid - the MPI decomposition of that mesh over ranks;
    3. LocalGrid  - this rank's block, sized with the ghost (halo) layer.

  The object is deliberately thin: it builds the chain once at simulation
  setup and then hands out access. Its essential product is localGrid(),
  which every Field of the simulation is constructed from, so that all
  fields share one decomposition and one ghost geometry.

  Physics is absent here as it is in Field: boundary conditions, mesh
  metrics, and coordinate transformations belong to higher layers.
*/
template <class Scalar, std::size_t NumDim,
          class MeshType = Cabana::Grid::UniformMesh<Scalar, NumDim>>
class Mesh
{
    static_assert( NumDim == 2 || NumDim == 3,
                   "Mesh: only 2D and 3D are supported" );

  public:
    using scalar_type = Scalar;
    using mesh_type = MeshType;

    static constexpr std::size_t num_space_dim = NumDim;

    using global_mesh_type = Cabana::Grid::GlobalMesh<MeshType>;
    using global_grid_type = Cabana::Grid::GlobalGrid<MeshType>;
    using local_grid_type = Cabana::Grid::LocalGrid<MeshType>;

    //-----------------------------------------------------------------------//
    /*!
      \brief Build the full mesh chain in one step.

      \param comm        MPI communicator over which the mesh is decomposed.
      \param low_corner  Physical coordinates of the domain low corner.
      \param high_corner Physical coordinates of the domain high corner.
      \param num_cells   Number of cells in each dimension (global).
      \param periodic    Periodicity of each logical dimension. Non-periodic
                         dimensions get no cross-rank wraparound; their
                         physical boundary conditions are the solver layer's
                         business, not this module's.
      \param halo_width  Number of ghost cell layers. Sized by the widest
                         stencil of the numerical scheme (e.g. 1 for
                         second-order central, 2 for MUSCL, 3 for WENO5).
      \param partitioner Block partitioner. Defaults to Cabana's dimension-
                         balanced partitioning. For shape-aware resolution
                         (thin dimensions pinned to a single rank) build a
                         partitioner with mesh::makeBlockPartitioner from
                         partitioner.hpp instead.
    */
    Mesh( MPI_Comm comm, const std::array<Scalar, NumDim>& low_corner,
          const std::array<Scalar, NumDim>& high_corner,
          const std::array<int, NumDim>& num_cells,
          const std::array<bool, NumDim>& periodic, const int halo_width,
          const Cabana::Grid::BlockPartitioner<NumDim>& partitioner =
              Cabana::Grid::DimBlockPartitioner<NumDim>() )
        : _global_mesh( Cabana::Grid::createUniformGlobalMesh(
              low_corner, high_corner, num_cells ) )
        , _global_grid( Cabana::Grid::createGlobalGrid(
              comm, _global_mesh, periodic, partitioner ) )
        , _local_grid(
              Cabana::Grid::createLocalGrid( _global_grid, halo_width ) )
    {
    }

    //-----------------------------------------------------------------------//
    //! The decomposed local mesh block. This is the object every Field is
    //! constructed from.
    std::shared_ptr<local_grid_type> localGrid() const { return _local_grid; }

    //! The global decomposition, for rank-neighbor and global-index queries.
    std::shared_ptr<global_grid_type> globalGrid() const
    {
        return _global_grid;
    }

    //! The physical mesh geometry, for cell sizes and coordinates.
    std::shared_ptr<global_mesh_type> globalMesh() const
    {
        return _global_mesh;
    }

    //! Number of ghost cell layers.
    int haloWidth() const { return _local_grid->haloCellWidth(); }

    //! Uniform cell size in spatial dimension dim.
    Scalar cellSize( const std::size_t dim ) const
    {
        return _global_mesh->cellSize( dim );
    }

    //! Inverse cell sizes 1/dx in every spatial dimension.
    Kokkos::Array<Scalar, NumDim> invCellSizes() const
    {
        Kokkos::Array<Scalar, NumDim> inv_dx;
        for ( std::size_t d = 0; d < NumDim; ++d )
            inv_dx[d] = Scalar( 1.0 ) / _global_mesh->cellSize( d );
        return inv_dx;
    }

    //! Whether this rank touches the physical domain boundary on (dim, side)
    //! with side 0 = low, 1 = high. Periodic dimensions return false because
    //! wraparound neighbors handle them via fillGhosts().
    bool isPhysicalBoundary( const int dim, const int side ) const
    {
        std::array<int, NumDim> off{};
        off[dim] = ( side == 0 ) ? -1 : 1;
        return _local_grid->neighborRank( off ) == -1;
    }

  private:
    std::shared_ptr<global_mesh_type> _global_mesh;
    std::shared_ptr<global_grid_type> _global_grid;
    std::shared_ptr<local_grid_type> _local_grid;
};

} // namespace mesh
} // namespace heliosk

#endif // end HELIOSK_MESH_MESH_HPP

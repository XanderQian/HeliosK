#ifndef HELIOSK_MESH_MESH_HPP
#define HELIOSK_MESH_MESH_HPP

#include <array>
#include <cstddef>
#include <memory>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

#include <Cabana_Grid.hpp>
#include <Kokkos_Core.hpp>
#include <mpi.h>

namespace heliosk
{
namespace mesh
{

//---------------------------------------------------------------------------//
/*!
  \file mesh.hpp
  \brief Block-based octree/quadtree structured mesh wrapper.

  Wraps Cabana::Grid's AdaptiveMesh hierarchy:

    1. GlobalMesh<AdaptiveMesh> - domain bounds, block tiling, refinement ratio;
    2. GlobalGrid<AdaptiveMesh> - 2:1-balanced block forest & MPI ownership;
    3. LocalGrid<AdaptiveMesh>  - local leaf block index spaces and geometry.

  Whether max_level == 0 (single-level tiled blocks) or max_level > 0 (adaptive
  multi-level hierarchy), the solver consumes one unified multi-block layout
  and caches per-block device geometry views on construction and after adapt().
*/
template <class Scalar, std::size_t NumDim,
          class MeshType = Cabana::Grid::AdaptiveMesh<Scalar, NumDim>>
class Mesh
{
    static_assert( NumDim == 2 || NumDim == 3,
                   "Mesh: only 2D and 3D are supported" );
    static_assert( Cabana::Grid::isAdaptiveMesh<MeshType>::value,
                   "Mesh: requires Cabana::Grid::AdaptiveMesh" );

  public:
    using scalar_type = Scalar;
    using mesh_type = MeshType;

    static constexpr std::size_t num_space_dim = NumDim;

    using global_mesh_type = Cabana::Grid::GlobalMesh<MeshType>;
    using global_grid_type = Cabana::Grid::GlobalGrid<MeshType>;
    using local_grid_type = Cabana::Grid::LocalGrid<MeshType>;
    using block_shape_type = Cabana::Grid::AdaptiveBlockShape<NumDim>;
    using block_id_type = Cabana::Grid::AdaptiveBlockId<NumDim>;
    using default_memory_space = Kokkos::DefaultExecutionSpace::memory_space;

    static constexpr std::array<bool, NumDim> defaultRefineDim() noexcept
    {
        std::array<bool, NumDim> a{};
        a.fill( true );
        return a;
    }

    //-----------------------------------------------------------------------//
    /*!
      \brief Construct an adaptive multi-block mesh chain.

      \param comm             MPI communicator over which blocks are
      partitioned.
      \param low_corner       Physical coordinates of the domain low corner.
      \param high_corner      Physical coordinates of the domain high corner.
      \param num_cells        Root-level global cell count in each dimension.
      \param periodic         Periodicity of each spatial dimension.
      \param halo_width       Number of ghost cell layers per block face.
      \param max_level        Maximum refinement depth (0 = uniform blocks).
      \param block_cells_hint Optional per-axis block size (0 = auto tile).
      \param refine_dim       Per-axis permission to refine by 2x per level.
      \param order            Leaf order for contiguous MPI rank partitions.
    */
    Mesh( MPI_Comm comm, const std::array<Scalar, NumDim>& low_corner,
          const std::array<Scalar, NumDim>& high_corner,
          const std::array<int, NumDim>& num_cells,
          const std::array<bool, NumDim>& periodic, const int halo_width,
          const int max_level = 0,
          const std::array<int, NumDim>& block_cells_hint = {},
          const std::array<bool, NumDim>& refine_dim = defaultRefineDim(),
          Cabana::Grid::AdaptiveBlockOrder order =
              Cabana::Grid::AdaptiveBlockOrder::Morton )
    {
        auto shape = Cabana::Grid::resolveAdaptiveBlockShape<NumDim>(
            num_cells, halo_width, max_level, block_cells_hint, refine_dim );
        shape.order = order;
        _global_mesh = Cabana::Grid::createAdaptiveGlobalMesh(
            low_corner, high_corner, shape, max_level );
        _global_grid = Cabana::Grid::createAdaptiveGlobalGrid(
            comm, _global_mesh, periodic );
        _local_grid = Cabana::Grid::createLocalGrid( _global_grid, halo_width );
        cacheDeviceGeometry();
    }

    //! Wrap an existing Cabana::Grid::LocalGrid<AdaptiveMesh>.
    explicit Mesh( std::shared_ptr<local_grid_type> local_grid )
        : _local_grid( std::move( local_grid ) )
    {
        if ( !_local_grid )
        {
            throw std::invalid_argument( "Mesh: local_grid must not be null" );
        }
        _global_grid = _local_grid->globalGridPtr();
        _global_mesh = _global_grid->globalMeshPtr();
        cacheDeviceGeometry();
    }

    //-----------------------------------------------------------------------//
    std::shared_ptr<local_grid_type> localGrid() const { return _local_grid; }

    std::shared_ptr<global_grid_type> globalGrid() const
    {
        return _global_grid;
    }

    std::shared_ptr<global_mesh_type> globalMesh() const
    {
        return _global_mesh;
    }

    int haloWidth() const { return _local_grid->haloCellWidth(); }
    int numLocalBlocks() const { return _local_grid->numLocalBlocks(); }
    int numGlobalBlocks() const { return _global_grid->numGlobalLeaves(); }
    int maxLevel() const { return _global_grid->maxLevel(); }

    const block_shape_type& blockShape() const { return _global_grid->shape(); }

    const std::array<int, NumDim>& blockCells() const
    {
        return _local_grid->blockCells();
    }

    //! Root-level cell size along spatial dimension dim.
    Scalar cellSize( const std::size_t dim ) const
    {
        return _global_mesh->cellSize( dim );
    }

    //! Cell size along spatial dimension dim at refinement level.
    Scalar cellSize( const int level, const std::size_t dim ) const
    {
        return _global_mesh->cellSize( level, dim );
    }

    //! Cached device view (numLocalBlocks, NumDim) of 1/dx per local block.
    template <class MemorySpace = default_memory_space>
    Kokkos::View<Scalar**, Kokkos::LayoutRight, MemorySpace>
    blockInvCellSizes() const
    {
        if constexpr ( std::is_same_v<MemorySpace, default_memory_space> )
        {
            return _block_inv_dx;
        }
        else
        {
            Kokkos::View<Scalar**, Kokkos::LayoutRight, MemorySpace> out(
                "mesh_block_inv_dx", _block_inv_dx.extent( 0 ), NumDim );
            Kokkos::deep_copy( out, _block_inv_dx );
            return out;
        }
    }

    //! Cached device view (numLocalBlocks, NumDim) of dx per local block.
    template <class MemorySpace = default_memory_space>
    Kokkos::View<Scalar**, Kokkos::LayoutRight, MemorySpace>
    blockCellSizes() const
    {
        if constexpr ( std::is_same_v<MemorySpace, default_memory_space> )
        {
            return _block_dx;
        }
        else
        {
            Kokkos::View<Scalar**, Kokkos::LayoutRight, MemorySpace> out(
                "mesh_block_dx", _block_dx.extent( 0 ), NumDim );
            Kokkos::deep_copy( out, _block_dx );
            return out;
        }
    }

    //! Cached device view (numLocalBlocks, NumDim) of block low corners.
    template <class MemorySpace = default_memory_space>
    Kokkos::View<Scalar**, Kokkos::LayoutRight, MemorySpace>
    blockLowCorners() const
    {
        if constexpr ( std::is_same_v<MemorySpace, default_memory_space> )
        {
            return _block_low_corner;
        }
        else
        {
            Kokkos::View<Scalar**, Kokkos::LayoutRight, MemorySpace> out(
                "mesh_block_x0", _block_low_corner.extent( 0 ), NumDim );
            Kokkos::deep_copy( out, _block_low_corner );
            return out;
        }
    }

    //! Cached device view (numLocalBlocks) of leaf refinement levels.
    template <class MemorySpace = default_memory_space>
    Kokkos::View<int*, MemorySpace> blockLevels() const
    {
        if constexpr ( std::is_same_v<MemorySpace, default_memory_space> )
        {
            return _block_levels;
        }
        else
        {
            Kokkos::View<int*, MemorySpace> out( "mesh_block_levels",
                                                 _block_levels.extent( 0 ) );
            Kokkos::deep_copy( out, _block_levels );
            return out;
        }
    }

    //! Cached device mask (numLocalBlocks, 2*NumDim) for physical boundaries.
    template <class MemorySpace = default_memory_space>
    Kokkos::View<int**, Kokkos::LayoutRight, MemorySpace>
    physicalBoundaryMasks() const
    {
        if constexpr ( std::is_same_v<MemorySpace, default_memory_space> )
        {
            return _phys_bc_masks;
        }
        else
        {
            Kokkos::View<int**, Kokkos::LayoutRight, MemorySpace> out(
                "mesh_phys_bc_masks", _phys_bc_masks.extent( 0 ), 2 * NumDim );
            Kokkos::deep_copy( out, _phys_bc_masks );
            return out;
        }
    }

    //! Whether any local block on this rank touches physical boundary (dim,
    //! side).
    bool hasPhysicalBoundary( const int dim, const int side ) const
    {
        return _has_phys_bc[2 * dim + side];
    }

    //-----------------------------------------------------------------------//
    /*!
      \brief Adapt the octree topology using per-local-block refinement flags.

      Replaces globalGrid() and localGrid() atomically if topology changed,
      leaving any previously fetched localGrid() shared_ptr intact for state
      transfer.
    */
    bool adapt( const std::vector<Cabana::Grid::RefineFlag>& local_flags,
                const int safety_zone = 1 )
    {
        auto next_ggrid = std::make_shared<global_grid_type>( *_global_grid );
        if ( !next_ggrid->adapt( local_flags, safety_zone ) )
            return false;

        replaceGrid( std::move( next_ggrid ) );
        return true;
    }

    /*!
      \brief Repartition a checkpoint forest before allocating its fields.

      \param leaves Identical global curve order on all ranks. Restore
      data for local blocks using the new grid's localBeginGid().
    */
    void restoreLeaves( std::vector<block_id_type> leaves )
    {
        replaceGrid( std::make_shared<global_grid_type>(
            _global_grid->comm(), _global_mesh, _global_grid->periodic(),
            std::move( leaves ) ) );
    }

  private:
    void replaceGrid( std::shared_ptr<global_grid_type> next_ggrid )
    {
        _global_grid = std::move( next_ggrid );
        _local_grid = Cabana::Grid::createLocalGrid(
            _global_grid, _local_grid->haloCellWidth() );
        cacheDeviceGeometry();
    }

    void cacheDeviceGeometry()
    {
        _block_inv_dx =
            _local_grid->template blockInvCellSizes<default_memory_space>();
        _block_dx =
            _local_grid->template blockCellSizes<default_memory_space>();
        _block_low_corner =
            _local_grid->template blockLowCorners<default_memory_space>();

        const int nlocal = _global_grid->numLocalLeaves();
        _block_levels = Kokkos::View<int*, default_memory_space>(
            "mesh_block_levels", nlocal );
        _phys_bc_masks =
            Kokkos::View<int**, Kokkos::LayoutRight, default_memory_space>(
                "mesh_phys_bc_masks", nlocal, 2 * NumDim );

        auto h_levels = Kokkos::create_mirror_view( _block_levels );
        auto h_masks = Kokkos::create_mirror_view( _phys_bc_masks );
        _has_phys_bc.fill( false );

        for ( int b = 0; b < nlocal; ++b )
        {
            const auto& blk = _global_grid->localLeaf( b );
            h_levels( b ) = blk.level;
            for ( int d = 0; d < static_cast<int>( NumDim ); ++d )
            {
                for ( int side = 0; side < 2; ++side )
                {
                    const int f = 2 * d + side;
                    const bool touches =
                        _global_grid->isPhysicalBoundary( blk, d, side );
                    h_masks( b, f ) = touches ? 1 : 0;
                    if ( touches )
                        _has_phys_bc[f] = true;
                }
            }
        }

        Kokkos::deep_copy( _block_levels, h_levels );
        Kokkos::deep_copy( _phys_bc_masks, h_masks );
    }

    std::shared_ptr<global_mesh_type> _global_mesh;
    std::shared_ptr<global_grid_type> _global_grid;
    std::shared_ptr<local_grid_type> _local_grid;

    Kokkos::View<Scalar**, Kokkos::LayoutRight, default_memory_space>
        _block_inv_dx;
    Kokkos::View<Scalar**, Kokkos::LayoutRight, default_memory_space> _block_dx;
    Kokkos::View<Scalar**, Kokkos::LayoutRight, default_memory_space>
        _block_low_corner;
    Kokkos::View<int*, default_memory_space> _block_levels;
    Kokkos::View<int**, Kokkos::LayoutRight, default_memory_space>
        _phys_bc_masks;
    std::array<bool, 2 * NumDim> _has_phys_bc{};
};

} // namespace mesh
} // namespace heliosk

#endif // end HELIOSK_MESH_MESH_HPP

//---------------------------------------------------------------------------//
/*!
  \file cut_cell_mesh.hpp
  \brief Block-classified narrow-band cut-cell geometry and solid ghost layers.

  Classifies every local leaf block into PureFluid, PureSolid, or CutBlock,
  allocates SoA cut-cell views (volume fractions, face apertures, wall areas,
  outward unit normals, and solid ghost-layer indices) only on CutBlocks, and
  enforces AMR refinement locking to max_level on blocks intersecting geometry.
*/
#ifndef HELIOSK_IBM_CUT_CELL_MESH_HPP
#define HELIOSK_IBM_CUT_CELL_MESH_HPP

#include <algorithm>
#include <array>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

#include <Cabana_Grid.hpp>
#include <Kokkos_Core.hpp>

#include "ibm/marching_tetrahedra.hpp"
#include "ibm/solid_geometry.hpp"
#include "math/precision.hpp"

namespace heliosk
{
namespace ibm
{
enum class BlockClass : int
{
    PureFluid = 0,
    PureSolid = 1,
    CutBlock = 2
};

enum class CellClass : int
{
    Solid = 0,
    Cut = 1,
    Fluid = 2
};

//---------------------------------------------------------------------------//
template <class ScalarType, std::size_t NumDim,
          class MemorySpace = Kokkos::DefaultExecutionSpace::memory_space>
class CutCellMesh
{
  public:
    using ScalarValue = ScalarType;
    using FieldMemory = MemorySpace;
    using ExecutionSpace = typename MemorySpace::execution_space;

    static constexpr std::size_t num_space_dim = NumDim;
    static constexpr int dim_int = static_cast<int>( NumDim );

    static_assert( NumDim == 2 || NumDim == 3 );
    using CellScalars = Kokkos::View<
        std::conditional_t<NumDim == 3, ScalarType****, ScalarType***>,
        Kokkos::LayoutRight, MemorySpace>;
    using CellLabels =
        Kokkos::View<std::conditional_t<NumDim == 3, int****, int***>,
                     Kokkos::LayoutRight, MemorySpace>;
    using CellVectors = Kokkos::View<
        std::conditional_t<NumDim == 3, ScalarType*****, ScalarType****>,
        Kokkos::LayoutRight, MemorySpace>;
    using FaceApertures = CellVectors;
    using CornerScalars = CellScalars;
    using MixingFractions = Kokkos::View<ScalarType* * [NumDim + 1],
                                         Kokkos::LayoutRight, MemorySpace>;
    //! A regular cell receives a pool of small-cell contributions. Donors
    //! subsequently read a weighted sum of the resulting pool averages.
    struct MixingCell
    {
        int b, i, j, k;
    };
    struct MixingNeighbor
    {
        MixingCell cell;
        ScalarType weight;
    };
    struct MixingRow
    {
        MixingCell cell;
        int first, last;
        ScalarType volume;
    };
    struct MixingNeighborhoods
    {
        Kokkos::View<MixingRow*, MemorySpace> rows;
        Kokkos::View<MixingNeighbor*, MemorySpace> neighbors;
        int num_donors = 0;
        bool needs_exchange = false;
    };

    using SolidGhostDonors =
        Kokkos::View<int* [2][NumDim + 1], Kokkos::LayoutRight, MemorySpace>;

    CutCellMesh() = default;

    bool isActive() const noexcept { return _active; }
    int numLocalBlocks() const noexcept { return _num_local_blocks; }
    int numCutBlocks() const noexcept { return _num_cut_blocks; }
    int numPureFluidBlocks() const noexcept { return _num_pure_fluid_blocks; }
    int numPureSolidBlocks() const noexcept { return _num_pure_solid_blocks; }
    int haloWidth() const noexcept { return _halo_width; }
    int numSolidGhost() const noexcept { return _num_solid_ghost; }
    const std::array<int, NumDim>& blockCells() const noexcept
    {
        return _block_cells;
    }

    Kokkos::View<int*, MemorySpace> blockClasses() const
    {
        return _block_class;
    }
    Kokkos::View<int*, MemorySpace> blockToCutIndex() const
    {
        return _block_to_cut;
    }
    Kokkos::View<int*, MemorySpace> cutBlockIds() const
    {
        return _cut_block_ids;
    }
    Kokkos::View<int*, MemorySpace> pureFluidBlockIds() const
    {
        return _pure_fluid_block_ids;
    }
    Kokkos::View<int*, MemorySpace> pureSolidBlockIds() const
    {
        return _pure_solid_block_ids;
    }

    CellScalars volumeFraction() const { return _alpha; }
    CellLabels cellClass() const { return _cell_class; }
    CellScalars signedDistance() const { return _phi_center; }
    CellScalars wallArea() const { return _wall_area; }
    CellVectors wallNormal() const { return _wall_normal; }
    FaceApertures faceAperture() const { return _face_aperture; }
    CellLabels ghostLayer() const { return _ghost_layer; }

    //! Signed donor fractions on cut blocks and their one-cell Moore halos.
    //! Key validity by threshold, not by local allocation: ranks without
    //! any cut cells take part in exactly the same exchanges as other ranks.
    const MixingFractions* mixingFractions( ScalarType threshold ) const
    {
        return _mix_threshold == threshold ? &_mixing_fractions : nullptr;
    }

    const MixingNeighborhoods& mixingNeighborhoods() const noexcept
    {
        return _mixing_neighborhoods;
    }

    void
    setMixingNeighborhoods( ScalarType threshold,
                            const MixingFractions& fractions,
                            const MixingNeighborhoods& neighborhoods ) const
    {
        _mixing_neighborhoods = neighborhoods;
        _mixing_fractions = fractions;
        _mix_threshold = threshold;
    }

    //! Compact array of owned solid ghost cell coords: (cb, i, j[, k]).
    Kokkos::View<int**, Kokkos::LayoutRight, MemorySpace>
    solidGhostCellCoords() const
    {
        return _ghost_cell_coords;
    }

    //! Range [offset[l-1], offset[l]) in solidGhostCellCoords() for layer l.
    const std::vector<int>& solidGhostLayerOffsets() const noexcept
    {
        return _ghost_layer_offsets;
    }

    int totalSolidGhostCells() const noexcept
    {
        return _ghost_layer_offsets.empty() ? 0 : _ghost_layer_offsets.back();
    }

    //! Halo destination and owned donor coordinates for extrapolation.
    //! Entry numSolidGhost()+1 is the final reflected halo. A null result
    //! requests the general AMR exchange and physical boundary fill.
    const SolidGhostDonors* solidGhostDonors( int layer ) const
    {
        return static_cast<std::size_t>( layer ) < _ghost_donors.size()
                   ? &_ghost_donors[layer]
                   : nullptr;
    }

    //-----------------------------------------------------------------------//
    //! Evaluate geometry intersection flags forcing cut bands to max_level.
    template <class MeshType>
    static void evaluateGeometryRefinementFlags(
        const MeshType& mesh, const SolidGeometry<NumDim, MemorySpace>& scene,
        const int num_solid_ghost,
        std::vector<Cabana::Grid::RefineFlag>& flags )
    {
        using RefineFlag = Cabana::Grid::RefineFlag;
        const auto& ggrid = *mesh.globalGrid();
        const int nlocal = ggrid.numLocalLeaves();
        const int max_lvl = ggrid.maxLevel();
        if ( static_cast<int>( flags.size() ) != nlocal )
            flags.assign( nlocal, RefineFlag::Keep );

        if ( nlocal == 0 || scene.empty() )
            return;

        const auto bx0 = mesh.template blockLowCorners<MemorySpace>();
        const auto bdx = mesh.template blockCellSizes<MemorySpace>();
        const auto& bc = mesh.blockCells();
        const Scalar pad_cells = static_cast<Scalar>( num_solid_ghost + 2 );

        Kokkos::View<Scalar**, Kokkos::LayoutRight, MemorySpace> boxes(
            Kokkos::view_alloc( Kokkos::WithoutInitializing,
                                "ibm_amr_block_boxes" ),
            nlocal, 2 * dim_int );
        Kokkos::Array<int, dim_int> bc_arr{};
        for ( int d = 0; d < dim_int; ++d )
            bc_arr[d] = bc[d];

        Kokkos::parallel_for(
            "ibm_build_amr_boxes",
            Kokkos::RangePolicy<ExecutionSpace>( 0, nlocal ),
            KOKKOS_LAMBDA( const int b ) {
                for ( int d = 0; d < dim_int; ++d )
                {
                    const Scalar pad = pad_cells * bdx( b, d );
                    boxes( b, d ) = bx0( b, d ) - pad;
                    boxes( b, dim_int + d ) =
                        bx0( b, d ) +
                        static_cast<Scalar>( bc_arr[d] ) * bdx( b, d ) + pad;
                }
            } );

        Kokkos::View<int*, MemorySpace> hits( "ibm_amr_box_hits", nlocal );
        scene.intersectsBoxes( boxes, hits );

        auto h_hits =
            Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(), hits );
        for ( int b = 0; b < nlocal; ++b )
        {
            if ( h_hits( b ) != 0 )
            {
                const int lvl = ggrid.localLeaf( b ).level;
                if ( lvl < max_lvl )
                    flags[b] = RefineFlag::Refine;
                else if ( flags[b] == RefineFlag::Derefine )
                    flags[b] = RefineFlag::Keep;
            }
        }
    }

    //-----------------------------------------------------------------------//
    //! Rebuild narrow-band cut-cell geometry and ghost layers on current mesh.
    template <class MeshType>
    void rebuild( const MeshType& mesh,
                  const SolidGeometry<NumDim, MemorySpace>& scene,
                  const int num_solid_ghost )
    {
        if ( num_solid_ghost < 0 || num_solid_ghost > mesh.haloWidth() )
        {
            throw std::invalid_argument(
                "CutCellMesh::rebuild: num_solid_ghost must be in [0, "
                "mesh.haloWidth()]" );
        }

        _mixing_fractions = {};
        _mixing_neighborhoods = {};
        _mix_threshold = -1;
        _ghost_donors.clear();
        _num_local_blocks = mesh.numLocalBlocks();
        _halo_width = mesh.haloWidth();
        _num_solid_ghost = num_solid_ghost;
        _block_cells = mesh.blockCells();
        _active = !scene.empty();

        if ( !_active )
        {
            resetEmpty();
            return;
        }

        classifyBlocks( mesh, scene );
        if ( _num_cut_blocks > 0 )
        {
            computeCutBlockGeometry( mesh, scene );
            buildSolidGhostLayers();
            buildSolidGhostDonors( mesh );
        }
        else
        {
            clearCutBlockViews();
        }
    }

  private:
    // Between extrapolation layers only the next layer's stencil needs
    // refreshed halo values. Keep the general exchange if even one donor
    // needs a physical condition, a change of resolution or a remote rank.
    template <class MeshType>
    void buildSolidGhostDonors( const MeshType& mesh )
    {
        const auto& grid = *mesh.globalGrid();
        if ( grid.commSize() != 1 || _num_solid_ghost < 1 ||
             *std::min_element( _block_cells.begin(), _block_cells.end() ) < 2 )
            return;

        const auto cells = Kokkos::create_mirror_view_and_copy(
            Kokkos::HostSpace(), _ghost_cell_coords );
        const auto blocks = Kokkos::create_mirror_view_and_copy(
            Kokkos::HostSpace(), _cut_block_ids );
        // Moore neighbors for the concave-corner fallback and two axial
        // donors in either direction for linear extrapolation.
        std::vector<std::array<int, NumDim>> stencil;
        const int nz = NumDim == 3 ? 1 : 0;
        for ( int z = -nz; z <= nz; ++z )
            for ( int y = -1; y <= 1; ++y )
                for ( int x = -1; x <= 1; ++x )
                {
                    if constexpr ( NumDim == 3 )
                        stencil.push_back( { x, y, z } );
                    else
                        stencil.push_back( { x, y } );
                }
        const auto moore_size = stencil.size();
        for ( int d = 0; d < dim_int; ++d )
            for ( int step : { -2, 2 } )
                stencil.emplace_back()[d] = step;

        std::vector<SolidGhostDonors> donors( _num_solid_ghost + 1 );
        using Cell = std::array<int, NumDim + 1>;
        std::vector<std::array<Cell, 2>> pairs;
        const auto upload = [&]( SolidGhostDonors& target )
        {
            if ( pairs.empty() )
                return;
            target = SolidGhostDonors(
                Kokkos::view_alloc( Kokkos::WithoutInitializing,
                                    "ibm_solid_ghost_donors" ),
                pairs.size() );
            auto host = Kokkos::create_mirror_view( target );
            for ( std::size_t n = 0; n < pairs.size(); ++n )
                for ( int side = 0; side < 2; ++side )
                    for ( int d = 0; d <= dim_int; ++d )
                        host( n, side, d ) = pairs[n][side][d];
            Kokkos::deep_copy( target, host );
        };
        for ( int l = 2; l <= _num_solid_ghost; ++l )
        {
            pairs.clear();
            for ( int n = _ghost_layer_offsets[l - 1];
                  n < _ghost_layer_offsets[l]; ++n )
            {
                const int b = blocks( cells( n, 0 ) );
                for ( const auto& offset : stencil )
                {
                    Cell ghost{}, owned{};
                    std::array<int, NumDim> delta{};
                    for ( int d = 0; d < dim_int; ++d )
                    {
                        const int x = cells( n, d + 1 ) + offset[d];
                        delta[d] = ( x >= _halo_width + _block_cells[d] ) -
                                   ( x < _halo_width );
                        ghost[d + 1] = x;
                        owned[d + 1] = x - delta[d] * _block_cells[d];
                    }
                    if ( delta == std::array<int, NumDim>{} )
                        continue;
                    const auto nb =
                        grid.queryNeighbor( grid.localLeaf( b ), delta );
                    if ( nb.kind !=
                         Cabana::Grid::AdaptiveNeighborKind::SameLevel )
                        return;
                    ghost[0] = b;
                    owned[0] = grid.globalToLocal( nb.gid );
                    pairs.push_back( { ghost, owned } );
                }
            }
            if ( pairs.empty() )
                continue;
            // Multiple stencils can share a halo cell. Give it one writer.
            std::sort( pairs.begin(), pairs.end() );
            pairs.erase( std::unique( pairs.begin(), pairs.end() ),
                         pairs.end() );
            upload( donors[l] );
        }
        _ghost_donors = std::move( donors );

        // The initial full exchange is still valid except where an owned
        // solid cell changed. At the finest occupied level only restriction
        // can propagate such changes into a different level. Its source
        // stencil is twice as deep as a same-level halo.
        for ( const int extent : _block_cells )
            if ( extent < _halo_width )
                return;
        int finest = 0;
        for ( int b = 0; b < _num_local_blocks; ++b )
            finest = std::max( finest, grid.localLeaf( b ).level );
        pairs.clear();
        for ( int n = 0; n < totalSolidGhostCells(); ++n )
        {
            const int b = blocks( cells( n, 0 ) );
            const auto& leaf = grid.localLeaf( b );
            if ( leaf.level != finest )
                return;
            for ( std::size_t m = 0; m < moore_size; ++m )
            {
                const auto& delta = stencil[m];
                if ( delta == std::array<int, NumDim>{} )
                    continue;
                Cell ghost{}, owned{};
                int depth = 0;
                for ( int d = 0; d < dim_int; ++d )
                {
                    const int x = cells( n, d + 1 );
                    owned[d + 1] = x;
                    ghost[d + 1] = x - delta[d] * _block_cells[d];
                    if ( delta[d] < 0 )
                        depth = std::max( depth, x - _halo_width );
                    if ( delta[d] > 0 )
                        depth = std::max( depth, _halo_width + _block_cells[d] -
                                                     1 - x );
                }
                if ( depth >= 2 * _halo_width )
                    continue;
                const auto nb = grid.queryNeighbor( leaf, delta );
                if ( nb.kind == Cabana::Grid::AdaptiveNeighborKind::Coarser )
                    return;
                if ( depth >= _halo_width )
                    continue;
                // Include edges and corners. Touching a physical face may
                // change its mirrored donors, even through another halo.
                if ( nb.kind != Cabana::Grid::AdaptiveNeighborKind::SameLevel )
                    return;
                ghost[0] = grid.globalToLocal( nb.gid );
                owned[0] = b;
                pairs.push_back( { ghost, owned } );
            }
        }
        upload( _ghost_donors.emplace_back() );
    }

    void clearCutBlockViews()
    {
        _ghost_donors.clear();
        _mixing_fractions = {};
        _mixing_neighborhoods = {};
        _mix_threshold = -1;
        _alpha = CellScalars{};
        _cell_class = CellLabels{};
        _phi_center = CellScalars{};
        _wall_area = CellScalars{};
        _wall_normal = CellVectors{};
        _face_aperture = FaceApertures{};
        _ghost_layer = CellLabels{};
        _ghost_cell_coords =
            Kokkos::View<int**, Kokkos::LayoutRight, MemorySpace>{};
        _ghost_layer_offsets.assign( _num_solid_ghost + 1, 0 );
    }

  public:
    // NVCC needs public enclosing functions for extended device lambdas.
    void resetEmpty()
    {
        _num_cut_blocks = 0;
        _num_pure_fluid_blocks = _num_local_blocks;
        _num_pure_solid_blocks = 0;

        _block_class = Kokkos::View<int*, MemorySpace>( "ibm_block_class",
                                                        _num_local_blocks );
        _block_to_cut = Kokkos::View<int*, MemorySpace>( "ibm_block_to_cut",
                                                         _num_local_blocks );
        _cut_block_ids = Kokkos::View<int*, MemorySpace>{};
        _pure_solid_block_ids = Kokkos::View<int*, MemorySpace>{};
        _pure_fluid_block_ids = Kokkos::View<int*, MemorySpace>(
            "ibm_pure_fluid_blocks", _num_local_blocks );

        Kokkos::deep_copy( _block_class,
                           static_cast<int>( BlockClass::PureFluid ) );
        Kokkos::deep_copy( _block_to_cut, -1 );
        const auto fluid_ids = _pure_fluid_block_ids;
        Kokkos::parallel_for(
            "ibm_iota_fluid_blocks",
            Kokkos::RangePolicy<ExecutionSpace>( 0, _num_local_blocks ),
            KOKKOS_LAMBDA( const int b ) { fluid_ids( b ) = b; } );
        clearCutBlockViews();
    }

    template <class MeshType>
    void classifyBlocks( const MeshType& mesh,
                         const SolidGeometry<NumDim, MemorySpace>& scene )
    {
        const int nlocal = _num_local_blocks;
        _block_class =
            Kokkos::View<int*, MemorySpace>( "ibm_block_class", nlocal );
        _block_to_cut =
            Kokkos::View<int*, MemorySpace>( "ibm_block_to_cut", nlocal );

        if ( nlocal == 0 )
        {
            _num_cut_blocks = 0;
            _num_pure_fluid_blocks = 0;
            _num_pure_solid_blocks = 0;
            _cut_block_ids = Kokkos::View<int*, MemorySpace>{};
            _pure_fluid_block_ids = Kokkos::View<int*, MemorySpace>{};
            _pure_solid_block_ids = Kokkos::View<int*, MemorySpace>{};
            return;
        }

        const auto bx0 = mesh.template blockLowCorners<MemorySpace>();
        const auto bdx = mesh.template blockCellSizes<MemorySpace>();
        const Scalar pad_cells = static_cast<Scalar>( _halo_width + 2 );
        Kokkos::Array<int, dim_int> bc_arr{};
        for ( int d = 0; d < dim_int; ++d )
            bc_arr[d] = _block_cells[d];

        Kokkos::View<Scalar**, Kokkos::LayoutRight, MemorySpace> boxes(
            Kokkos::view_alloc( Kokkos::WithoutInitializing,
                                "ibm_block_boxes" ),
            nlocal, 2 * dim_int );
        Kokkos::View<Scalar* [dim_int], MemorySpace> centers(
            Kokkos::view_alloc( Kokkos::WithoutInitializing,
                                "ibm_block_centers" ),
            nlocal );

        Kokkos::parallel_for(
            "ibm_build_classify_boxes",
            Kokkos::RangePolicy<ExecutionSpace>( 0, nlocal ),
            KOKKOS_LAMBDA( const int b ) {
                for ( int d = 0; d < dim_int; ++d )
                {
                    const Scalar len =
                        static_cast<Scalar>( bc_arr[d] ) * bdx( b, d );
                    const Scalar pad = pad_cells * bdx( b, d );
                    boxes( b, d ) = bx0( b, d ) - pad;
                    boxes( b, dim_int + d ) = bx0( b, d ) + len + pad;
                    centers( b, d ) = bx0( b, d ) + Scalar( 0.5 ) * len;
                }
            } );

        Kokkos::View<int*, MemorySpace> hits( "ibm_block_hits", nlocal );
        scene.intersectsBoxes( boxes, hits );

        Kokkos::View<Scalar*, MemorySpace> center_phi( "ibm_block_center_phi",
                                                       nlocal );
        Kokkos::View<Scalar* [dim_int], MemorySpace> center_norms(
            "ibm_block_center_norms", nlocal );
        scene.evaluateSignedDistance( centers, center_phi, center_norms );

        auto blk_cls = _block_class;
        Kokkos::parallel_for(
            "ibm_assign_block_class",
            Kokkos::RangePolicy<ExecutionSpace>( 0, nlocal ),
            KOKKOS_LAMBDA( const int b ) {
                if ( hits( b ) != 0 )
                    blk_cls( b ) = static_cast<int>( BlockClass::CutBlock );
                else if ( center_phi( b ) > Scalar( 0.0 ) )
                    blk_cls( b ) = static_cast<int>( BlockClass::PureFluid );
                else
                    blk_cls( b ) = static_cast<int>( BlockClass::PureSolid );
            } );

        auto h_cls =
            Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(), blk_cls );
        std::vector<int> cut_ids, fluid_ids, solid_ids;
        std::vector<int> to_cut( nlocal, -1 );
        for ( int b = 0; b < nlocal; ++b )
        {
            if ( h_cls( b ) == static_cast<int>( BlockClass::CutBlock ) )
            {
                to_cut[b] = static_cast<int>( cut_ids.size() );
                cut_ids.push_back( b );
            }
            else if ( h_cls( b ) == static_cast<int>( BlockClass::PureFluid ) )
            {
                fluid_ids.push_back( b );
            }
            else
            {
                solid_ids.push_back( b );
            }
        }

        _num_cut_blocks = static_cast<int>( cut_ids.size() );
        _num_pure_fluid_blocks = static_cast<int>( fluid_ids.size() );
        _num_pure_solid_blocks = static_cast<int>( solid_ids.size() );

        auto h_to_cut = Kokkos::create_mirror_view( _block_to_cut );
        for ( int b = 0; b < nlocal; ++b )
            h_to_cut( b ) = to_cut[b];
        Kokkos::deep_copy( _block_to_cut, h_to_cut );

        auto copyVec = []( const char* label, const std::vector<int>& src )
        {
            Kokkos::View<int*, MemorySpace> dst( label, src.size() );
            auto h = Kokkos::create_mirror_view( dst );
            for ( std::size_t i = 0; i < src.size(); ++i )
                h( i ) = src[i];
            Kokkos::deep_copy( dst, h );
            return dst;
        };

        _cut_block_ids = copyVec( "ibm_cut_block_ids", cut_ids );
        _pure_fluid_block_ids =
            copyVec( "ibm_pure_fluid_block_ids", fluid_ids );
        _pure_solid_block_ids =
            copyVec( "ibm_pure_solid_block_ids", solid_ids );
    }

    template <class MeshType>
    void
    computeCutBlockGeometry( const MeshType& mesh,
                             const SolidGeometry<NumDim, MemorySpace>& scene )
    {
        const int ng = _halo_width;
        const int ncb = _num_cut_blocks;

        std::array<int, NumDim> nx_tot{}, nc_tot{};
        std::size_t corners_per_block = 1;
        for ( std::size_t d = 0; d < NumDim; ++d )
        {
            nx_tot[d] = _block_cells[d] + 2 * ng;
            nc_tot[d] = nx_tot[d] + 1;
            corners_per_block *= static_cast<std::size_t>( nc_tot[d] );
        }

        const std::size_t total_corners =
            static_cast<std::size_t>( ncb ) * corners_per_block;

        Kokkos::View<Scalar* [dim_int], MemorySpace> corner_pts(
            Kokkos::view_alloc( Kokkos::WithoutInitializing,
                                "ibm_corner_points" ),
            total_corners );
        Kokkos::View<Scalar*, MemorySpace> corner_phi_flat(
            Kokkos::view_alloc( Kokkos::WithoutInitializing,
                                "ibm_corner_phi_flat" ),
            total_corners );
        Kokkos::View<Scalar* [dim_int], MemorySpace> corner_norms_flat(
            Kokkos::view_alloc( Kokkos::WithoutInitializing,
                                "ibm_corner_norms_flat" ),
            total_corners );

        const auto bx0 = mesh.template blockLowCorners<MemorySpace>();
        const auto bdx = mesh.template blockCellSizes<MemorySpace>();
        auto cut_ids = _cut_block_ids;

        if constexpr ( NumDim == 3 )
        {
            const int ncx = nc_tot[0], ncy = nc_tot[1], ncz = nc_tot[2];
            Kokkos::parallel_for(
                "ibm_pack_corner_points_3d",
                Kokkos::MDRangePolicy<ExecutionSpace, Kokkos::Rank<4>>(
                    { 0, 0, 0, 0 }, { ncb, ncx, ncy, ncz } ),
                KOKKOS_LAMBDA( const int cb, const int ic, const int jc,
                               const int kc ) {
                    const int b = cut_ids( cb );
                    const std::size_t idx =
                        ( ( static_cast<std::size_t>( cb ) * ncx + ic ) * ncy +
                          jc ) *
                            ncz +
                        kc;
                    corner_pts( idx, 0 ) =
                        bx0( b, 0 ) +
                        static_cast<Scalar>( ic - ng ) * bdx( b, 0 );
                    corner_pts( idx, 1 ) =
                        bx0( b, 1 ) +
                        static_cast<Scalar>( jc - ng ) * bdx( b, 1 );
                    corner_pts( idx, 2 ) =
                        bx0( b, 2 ) +
                        static_cast<Scalar>( kc - ng ) * bdx( b, 2 );
                } );

            scene.evaluateSignedDistance( corner_pts, corner_phi_flat,
                                          corner_norms_flat );

            const int nx = nx_tot[0], ny = nx_tot[1], nz = nx_tot[2];
            _alpha = CellScalars(
                Kokkos::view_alloc( Kokkos::WithoutInitializing, "ibm_alpha" ),
                ncb, nx, ny, nz );
            _cell_class =
                CellLabels( Kokkos::view_alloc( Kokkos::WithoutInitializing,
                                                "ibm_cell_class" ),
                            ncb, nx, ny, nz );
            _phi_center =
                CellScalars( Kokkos::view_alloc( Kokkos::WithoutInitializing,
                                                 "ibm_phi_center" ),
                             ncb, nx, ny, nz );
            _wall_area =
                CellScalars( Kokkos::view_alloc( Kokkos::WithoutInitializing,
                                                 "ibm_wall_area" ),
                             ncb, nx, ny, nz );
            _wall_normal =
                CellVectors( Kokkos::view_alloc( Kokkos::WithoutInitializing,
                                                 "ibm_wall_normal" ),
                             ncb, nx, ny, nz, 3 );
            _face_aperture =
                FaceApertures( Kokkos::view_alloc( Kokkos::WithoutInitializing,
                                                   "ibm_face_aperture" ),
                               ncb, nx + 1, ny + 1, nz + 1, 3 );

            auto alpha_v = _alpha;
            auto cls_v = _cell_class;
            auto phi_v = _phi_center;
            auto warea_v = _wall_area;
            auto wnorm_v = _wall_normal;
            auto ap_v = _face_aperture;

            Kokkos::parallel_for(
                "ibm_marching_tetrahedra_3d",
                Kokkos::MDRangePolicy<ExecutionSpace, Kokkos::Rank<4>>(
                    { 0, 0, 0, 0 }, { ncb, nx, ny, nz } ),
                KOKKOS_LAMBDA( const int cb, const int i, const int j,
                               const int k ) {
                    const int b = cut_ids( cb );
                    const Scalar dx = bdx( b, 0 );
                    const Scalar dy = bdx( b, 1 );
                    const Scalar dz = bdx( b, 2 );

                    auto cidx = [&]( const int ox, const int oy, const int oz )
                    {
                        return ( ( static_cast<std::size_t>( cb ) * ncx +
                                   ( i + ox ) ) *
                                     ncy +
                                 ( j + oy ) ) *
                                   ncz +
                               ( k + oz );
                    };

                    Scalar cphi[8];
                    Scalar phi_avg = Scalar( 0.0 );
                    for ( int oz = 0; oz < 2; ++oz )
                        for ( int oy = 0; oy < 2; ++oy )
                            for ( int ox = 0; ox < 2; ++ox )
                            {
                                const Scalar v =
                                    corner_phi_flat( cidx( ox, oy, oz ) );
                                cphi[( oz << 2 ) | ( oy << 1 ) | ox] = v;
                                phi_avg += v;
                            }
                    phi_v( cb, i, j, k ) = Scalar( 0.125 ) * phi_avg;

                    Scalar a = Scalar( 0.0 );
                    Scalar beta[3]{};
                    Scalar warea = Scalar( 0.0 );
                    Scalar wn[3]{};
                    clipCell3D( cphi, dx, dy, dz, a, beta, warea, wn );

                    // For solid or nearly-flat SDF regions inside solid, still
                    // populate smooth corner SDF gradient so ghost
                    // extrapolation has valid outward normals everywhere in the
                    // ghost band.
                    const Scalar gx =
                        Scalar( 0.25 ) *
                        ( ( cphi[1] - cphi[0] ) + ( cphi[3] - cphi[2] ) +
                          ( cphi[5] - cphi[4] ) + ( cphi[7] - cphi[6] ) ) /
                        dx;
                    const Scalar gy =
                        Scalar( 0.25 ) *
                        ( ( cphi[2] - cphi[0] ) + ( cphi[3] - cphi[1] ) +
                          ( cphi[6] - cphi[4] ) + ( cphi[7] - cphi[5] ) ) /
                        dy;
                    const Scalar gz =
                        Scalar( 0.25 ) *
                        ( ( cphi[4] - cphi[0] ) + ( cphi[5] - cphi[1] ) +
                          ( cphi[6] - cphi[2] ) + ( cphi[7] - cphi[3] ) ) /
                        dz;
                    const Scalar gmag =
                        Kokkos::sqrt( gx * gx + gy * gy + gz * gz );
                    if ( a <= Scalar( 0.0 ) || a >= Scalar( 1.0 ) )
                    {
                        if ( gmag > Scalar( 1.0e-12 ) )
                        {
                            wn[0] = gx / gmag;
                            wn[1] = gy / gmag;
                            wn[2] = gz / gmag;
                        }
                        else
                        {
                            const std::size_t base = cidx( 0, 0, 0 );
                            wn[0] = corner_norms_flat( base, 0 );
                            wn[1] = corner_norms_flat( base, 1 );
                            wn[2] = corner_norms_flat( base, 2 );
                        }
                    }

                    alpha_v( cb, i, j, k ) = a;
                    warea_v( cb, i, j, k ) = warea;
                    wnorm_v( cb, i, j, k, 0 ) = wn[0];
                    wnorm_v( cb, i, j, k, 1 ) = wn[1];
                    wnorm_v( cb, i, j, k, 2 ) = wn[2];
                    ap_v( cb, i, j, k, 0 ) = beta[0];
                    ap_v( cb, i, j, k, 1 ) = beta[1];
                    ap_v( cb, i, j, k, 2 ) = beta[2];

                    if ( a <= Scalar( 0.0 ) )
                        cls_v( cb, i, j, k ) =
                            static_cast<int>( CellClass::Solid );
                    else if ( a >= Scalar( 1.0 ) )
                        cls_v( cb, i, j, k ) =
                            static_cast<int>( CellClass::Fluid );
                    else
                        cls_v( cb, i, j, k ) =
                            static_cast<int>( CellClass::Cut );
                } );

            // Populate outer high-boundary face apertures at index nx, ny, nz.
            Kokkos::parallel_for(
                "ibm_outer_face_apertures_3d",
                Kokkos::MDRangePolicy<ExecutionSpace, Kokkos::Rank<3>>(
                    { 0, 0, 0 }, { ncb, ny, nz } ),
                KOKKOS_LAMBDA( const int cb, const int j, const int k ) {
                    const int b = cut_ids( cb );
                    const Scalar min_dx = Kokkos::fmin(
                        bdx( b, 0 ), Kokkos::fmin( bdx( b, 1 ), bdx( b, 2 ) ) );
                    const Scalar eps = Scalar( 1.0e-14 ) * min_dx;
                    auto phiAt = [&]( const int ic, const int jc, const int kc )
                    {
                        const std::size_t idx =
                            ( ( static_cast<std::size_t>( cb ) * ncx + ic ) *
                                  ncy +
                              jc ) *
                                ncz +
                            kc;
                        return perturbZeroPhi( corner_phi_flat( idx ), eps );
                    };
                    const Scalar p0 = phiAt( nx, j, k );
                    const Scalar p2 = phiAt( nx, j + 1, k );
                    const Scalar p4 = phiAt( nx, j, k + 1 );
                    const Scalar p6 = phiAt( nx, j + 1, k + 1 );
                    ap_v( cb, nx, j, k, 0 ) =
                        Scalar( 0.5 ) * ( triangleFluidFraction( p0, p2, p6 ) +
                                          triangleFluidFraction( p0, p6, p4 ) );
                } );

            Kokkos::parallel_for(
                "ibm_outer_y_face_apertures_3d",
                Kokkos::MDRangePolicy<ExecutionSpace, Kokkos::Rank<3>>(
                    { 0, 0, 0 }, { ncb, nx, nz } ),
                KOKKOS_LAMBDA( const int cb, const int i, const int k ) {
                    const int b = cut_ids( cb );
                    const Scalar min_dx = Kokkos::fmin(
                        bdx( b, 0 ), Kokkos::fmin( bdx( b, 1 ), bdx( b, 2 ) ) );
                    const Scalar eps = Scalar( 1.0e-14 ) * min_dx;
                    auto phiAt = [&]( const int ic, const int jc, const int kc )
                    {
                        const std::size_t idx =
                            ( ( static_cast<std::size_t>( cb ) * ncx + ic ) *
                                  ncy +
                              jc ) *
                                ncz +
                            kc;
                        return perturbZeroPhi( corner_phi_flat( idx ), eps );
                    };
                    const Scalar p0 = phiAt( i, ny, k );
                    const Scalar p1 = phiAt( i + 1, ny, k );
                    const Scalar p4 = phiAt( i, ny, k + 1 );
                    const Scalar p5 = phiAt( i + 1, ny, k + 1 );
                    ap_v( cb, i, ny, k, 1 ) =
                        Scalar( 0.5 ) * ( triangleFluidFraction( p0, p4, p5 ) +
                                          triangleFluidFraction( p0, p5, p1 ) );
                } );

            Kokkos::parallel_for(
                "ibm_outer_z_face_apertures_3d",
                Kokkos::MDRangePolicy<ExecutionSpace, Kokkos::Rank<3>>(
                    { 0, 0, 0 }, { ncb, nx, ny } ),
                KOKKOS_LAMBDA( const int cb, const int i, const int j ) {
                    const int b = cut_ids( cb );
                    const Scalar min_dx = Kokkos::fmin(
                        bdx( b, 0 ), Kokkos::fmin( bdx( b, 1 ), bdx( b, 2 ) ) );
                    const Scalar eps = Scalar( 1.0e-14 ) * min_dx;
                    auto phiAt = [&]( const int ic, const int jc, const int kc )
                    {
                        const std::size_t idx =
                            ( ( static_cast<std::size_t>( cb ) * ncx + ic ) *
                                  ncy +
                              jc ) *
                                ncz +
                            kc;
                        return perturbZeroPhi( corner_phi_flat( idx ), eps );
                    };
                    const Scalar p0 = phiAt( i, j, nz );
                    const Scalar p1 = phiAt( i + 1, j, nz );
                    const Scalar p2 = phiAt( i, j + 1, nz );
                    const Scalar p3 = phiAt( i + 1, j + 1, nz );
                    ap_v( cb, i, j, nz, 2 ) =
                        Scalar( 0.5 ) * ( triangleFluidFraction( p0, p1, p3 ) +
                                          triangleFluidFraction( p0, p3, p2 ) );
                } );
        }
        else // NumDim == 2
        {
            const int ncx = nc_tot[0], ncy = nc_tot[1];
            Kokkos::parallel_for(
                "ibm_pack_corner_points_2d",
                Kokkos::MDRangePolicy<ExecutionSpace, Kokkos::Rank<3>>(
                    { 0, 0, 0 }, { ncb, ncx, ncy } ),
                KOKKOS_LAMBDA( const int cb, const int ic, const int jc ) {
                    const int b = cut_ids( cb );
                    const std::size_t idx =
                        ( static_cast<std::size_t>( cb ) * ncx + ic ) * ncy +
                        jc;
                    corner_pts( idx, 0 ) =
                        bx0( b, 0 ) +
                        static_cast<Scalar>( ic - ng ) * bdx( b, 0 );
                    corner_pts( idx, 1 ) =
                        bx0( b, 1 ) +
                        static_cast<Scalar>( jc - ng ) * bdx( b, 1 );
                } );

            scene.evaluateSignedDistance( corner_pts, corner_phi_flat,
                                          corner_norms_flat );

            const int nx = nx_tot[0], ny = nx_tot[1];
            _alpha = CellScalars(
                Kokkos::view_alloc( Kokkos::WithoutInitializing, "ibm_alpha" ),
                ncb, nx, ny );
            _cell_class =
                CellLabels( Kokkos::view_alloc( Kokkos::WithoutInitializing,
                                                "ibm_cell_class" ),
                            ncb, nx, ny );
            _phi_center =
                CellScalars( Kokkos::view_alloc( Kokkos::WithoutInitializing,
                                                 "ibm_phi_center" ),
                             ncb, nx, ny );
            _wall_area =
                CellScalars( Kokkos::view_alloc( Kokkos::WithoutInitializing,
                                                 "ibm_wall_area" ),
                             ncb, nx, ny );
            _wall_normal =
                CellVectors( Kokkos::view_alloc( Kokkos::WithoutInitializing,
                                                 "ibm_wall_normal" ),
                             ncb, nx, ny, 2 );
            _face_aperture =
                FaceApertures( Kokkos::view_alloc( Kokkos::WithoutInitializing,
                                                   "ibm_face_aperture" ),
                               ncb, nx + 1, ny + 1, 2 );

            auto alpha_v = _alpha;
            auto cls_v = _cell_class;
            auto phi_v = _phi_center;
            auto warea_v = _wall_area;
            auto wnorm_v = _wall_normal;
            auto ap_v = _face_aperture;

            Kokkos::parallel_for(
                "ibm_marching_triangles_2d",
                Kokkos::MDRangePolicy<ExecutionSpace, Kokkos::Rank<3>>(
                    { 0, 0, 0 }, { ncb, nx, ny } ),
                KOKKOS_LAMBDA( const int cb, const int i, const int j ) {
                    const int b = cut_ids( cb );
                    const Scalar dx = bdx( b, 0 );
                    const Scalar dy = bdx( b, 1 );

                    auto cidx = [&]( const int ox, const int oy )
                    {
                        return ( static_cast<std::size_t>( cb ) * ncx +
                                 ( i + ox ) ) *
                                   ncy +
                               ( j + oy );
                    };

                    Scalar cphi[4];
                    cphi[0] = corner_phi_flat( cidx( 0, 0 ) );
                    cphi[1] = corner_phi_flat( cidx( 1, 0 ) );
                    cphi[2] = corner_phi_flat( cidx( 0, 1 ) );
                    cphi[3] = corner_phi_flat( cidx( 1, 1 ) );
                    phi_v( cb, i, j ) = Scalar( 0.25 ) * ( cphi[0] + cphi[1] +
                                                           cphi[2] + cphi[3] );

                    Scalar a = Scalar( 0.0 );
                    Scalar beta[2]{};
                    Scalar warea = Scalar( 0.0 );
                    Scalar wn[2]{};
                    clipCell2D( cphi, dx, dy, a, beta, warea, wn );

                    const Scalar gx =
                        Scalar( 0.5 ) *
                        ( ( cphi[1] - cphi[0] ) + ( cphi[3] - cphi[2] ) ) / dx;
                    const Scalar gy =
                        Scalar( 0.5 ) *
                        ( ( cphi[2] - cphi[0] ) + ( cphi[3] - cphi[1] ) ) / dy;
                    const Scalar gmag = Kokkos::sqrt( gx * gx + gy * gy );
                    if ( a <= Scalar( 0.0 ) || a >= Scalar( 1.0 ) )
                    {
                        if ( gmag > Scalar( 1.0e-12 ) )
                        {
                            wn[0] = gx / gmag;
                            wn[1] = gy / gmag;
                        }
                        else
                        {
                            const std::size_t base = cidx( 0, 0 );
                            wn[0] = corner_norms_flat( base, 0 );
                            wn[1] = corner_norms_flat( base, 1 );
                        }
                    }

                    alpha_v( cb, i, j ) = a;
                    warea_v( cb, i, j ) = warea;
                    wnorm_v( cb, i, j, 0 ) = wn[0];
                    wnorm_v( cb, i, j, 1 ) = wn[1];
                    ap_v( cb, i, j, 0 ) = beta[0];
                    ap_v( cb, i, j, 1 ) = beta[1];

                    if ( a <= Scalar( 0.0 ) )
                        cls_v( cb, i, j ) =
                            static_cast<int>( CellClass::Solid );
                    else if ( a >= Scalar( 1.0 ) )
                        cls_v( cb, i, j ) =
                            static_cast<int>( CellClass::Fluid );
                    else
                        cls_v( cb, i, j ) = static_cast<int>( CellClass::Cut );
                } );

            Kokkos::parallel_for(
                "ibm_outer_x_face_apertures_2d",
                Kokkos::MDRangePolicy<ExecutionSpace, Kokkos::Rank<2>>(
                    { 0, 0 }, { ncb, ny } ),
                KOKKOS_LAMBDA( const int cb, const int j ) {
                    const int b = cut_ids( cb );
                    const Scalar eps = Scalar( 1.0e-14 ) *
                                       Kokkos::fmin( bdx( b, 0 ), bdx( b, 1 ) );
                    const std::size_t i0 =
                        ( static_cast<std::size_t>( cb ) * ncx + nx ) * ncy + j;
                    const std::size_t i1 =
                        ( static_cast<std::size_t>( cb ) * ncx + nx ) * ncy +
                        ( j + 1 );
                    const Scalar p0 =
                        perturbZeroPhi( corner_phi_flat( i0 ), eps );
                    const Scalar p2 =
                        perturbZeroPhi( corner_phi_flat( i1 ), eps );
                    ap_v( cb, nx, j, 0 ) = segmentFluidFraction( p0, p2 );
                } );

            Kokkos::parallel_for(
                "ibm_outer_y_face_apertures_2d",
                Kokkos::MDRangePolicy<ExecutionSpace, Kokkos::Rank<2>>(
                    { 0, 0 }, { ncb, nx } ),
                KOKKOS_LAMBDA( const int cb, const int i ) {
                    const int b = cut_ids( cb );
                    const Scalar eps = Scalar( 1.0e-14 ) *
                                       Kokkos::fmin( bdx( b, 0 ), bdx( b, 1 ) );
                    const std::size_t i0 =
                        ( static_cast<std::size_t>( cb ) * ncx + i ) * ncy + ny;
                    const std::size_t i1 =
                        ( static_cast<std::size_t>( cb ) * ncx + ( i + 1 ) ) *
                            ncy +
                        ny;
                    const Scalar p0 =
                        perturbZeroPhi( corner_phi_flat( i0 ), eps );
                    const Scalar p1 =
                        perturbZeroPhi( corner_phi_flat( i1 ), eps );
                    ap_v( cb, i, ny, 1 ) = segmentFluidFraction( p0, p1 );
                } );
        }
    }

    //-----------------------------------------------------------------------//
    void buildSolidGhostLayers()
    {
        const int ng = _halo_width;
        const int ncb = _num_cut_blocks;
        const int nlayers = _num_solid_ghost;
        _ghost_layer_offsets.assign( nlayers + 1, 0 );

        if constexpr ( NumDim == 3 )
        {
            const int nx = _block_cells[0] + 2 * ng;
            const int ny = _block_cells[1] + 2 * ng;
            const int nz = _block_cells[2] + 2 * ng;
            _ghost_layer =
                CellLabels( Kokkos::view_alloc( Kokkos::WithoutInitializing,
                                                "ibm_ghost_layer" ),
                            ncb, nx, ny, nz );
            auto alpha_v = _alpha;
            auto layer_v = _ghost_layer;

            Kokkos::parallel_for(
                "ibm_init_ghost_layers_3d",
                Kokkos::MDRangePolicy<ExecutionSpace, Kokkos::Rank<4>>(
                    { 0, 0, 0, 0 }, { ncb, nx, ny, nz } ),
                KOKKOS_LAMBDA( const int cb, const int i, const int j,
                               const int k ) {
                    layer_v( cb, i, j, k ) =
                        ( alpha_v( cb, i, j, k ) > Scalar( 0.0 ) ) ? 0 : -1;
                } );

            for ( int l = 1; l <= nlayers; ++l )
            {
                Kokkos::parallel_for(
                    "ibm_tag_ghost_layer_3d",
                    Kokkos::MDRangePolicy<ExecutionSpace, Kokkos::Rank<4>>(
                        { 0, 1, 1, 1 }, { ncb, nx - 1, ny - 1, nz - 1 } ),
                    KOKKOS_LAMBDA( const int cb, const int i, const int j,
                                   const int k ) {
                        if ( layer_v( cb, i, j, k ) != -1 )
                            return;
                        bool adj = false;
                        for ( int dz = -1; dz <= 1 && !adj; ++dz )
                            for ( int dy = -1; dy <= 1 && !adj; ++dy )
                                for ( int dx = -1; dx <= 1; ++dx )
                                {
                                    if ( layer_v( cb, i + dx, j + dy,
                                                  k + dz ) == l - 1 )
                                    {
                                        adj = true;
                                        break;
                                    }
                                }
                        if ( adj )
                            layer_v( cb, i, j, k ) = l;
                    } );
            }

            // Count owned cells per layer and pack into contiguous device view.
            const int bx = _block_cells[0];
            const int by = _block_cells[1];
            const int bz = _block_cells[2];
            const std::size_t nown =
                static_cast<std::size_t>( ncb ) * bx * by * bz;

            int total = 0;
            std::vector<int> per_layer_counts( nlayers, 0 );
            for ( int l = 1; l <= nlayers; ++l )
            {
                int lcount = 0;
                Kokkos::parallel_reduce(
                    "ibm_count_layer_3d",
                    Kokkos::RangePolicy<ExecutionSpace>( 0, nown ),
                    KOKKOS_LAMBDA( const std::size_t idx, int& count ) {
                        const int cb =
                            static_cast<int>( idx / ( bx * by * bz ) );
                        const std::size_t rem = idx % ( bx * by * bz );
                        const int ii =
                            static_cast<int>( rem / ( by * bz ) ) + ng;
                        const std::size_t rem2 = rem % ( by * bz );
                        const int jj = static_cast<int>( rem2 / bz ) + ng;
                        const int kk = static_cast<int>( rem2 % bz ) + ng;
                        if ( layer_v( cb, ii, jj, kk ) == l )
                            count += 1;
                    },
                    lcount );
                per_layer_counts[l - 1] = lcount;
                total += lcount;
                _ghost_layer_offsets[l] = total;
            }

            _ghost_cell_coords =
                Kokkos::View<int**, Kokkos::LayoutRight, MemorySpace>(
                    Kokkos::view_alloc( Kokkos::WithoutInitializing,
                                        "ibm_ghost_cell_coords" ),
                    total, 4 );
            auto coords_v = _ghost_cell_coords;

            for ( int l = 1; l <= nlayers; ++l )
            {
                if ( per_layer_counts[l - 1] == 0 )
                    continue;
                int base = _ghost_layer_offsets[l - 1];
                Kokkos::parallel_scan(
                    "ibm_pack_layer_3d",
                    Kokkos::RangePolicy<ExecutionSpace>( 0, nown ),
                    KOKKOS_LAMBDA( const std::size_t idx, int& running,
                                   const bool final_pass ) {
                        const int cb =
                            static_cast<int>( idx / ( bx * by * bz ) );
                        const std::size_t rem = idx % ( bx * by * bz );
                        const int ii =
                            static_cast<int>( rem / ( by * bz ) ) + ng;
                        const std::size_t rem2 = rem % ( by * bz );
                        const int jj = static_cast<int>( rem2 / bz ) + ng;
                        const int kk = static_cast<int>( rem2 % bz ) + ng;
                        const int match =
                            ( layer_v( cb, ii, jj, kk ) == l ) ? 1 : 0;
                        if ( final_pass && match )
                        {
                            const int out = base + running;
                            coords_v( out, 0 ) = cb;
                            coords_v( out, 1 ) = ii;
                            coords_v( out, 2 ) = jj;
                            coords_v( out, 3 ) = kk;
                        }
                        running += match;
                    } );
            }
        }
        else // NumDim == 2
        {
            const int nx = _block_cells[0] + 2 * ng;
            const int ny = _block_cells[1] + 2 * ng;
            _ghost_layer =
                CellLabels( Kokkos::view_alloc( Kokkos::WithoutInitializing,
                                                "ibm_ghost_layer" ),
                            ncb, nx, ny );
            auto alpha_v = _alpha;
            auto layer_v = _ghost_layer;

            Kokkos::parallel_for(
                "ibm_init_ghost_layers_2d",
                Kokkos::MDRangePolicy<ExecutionSpace, Kokkos::Rank<3>>(
                    { 0, 0, 0 }, { ncb, nx, ny } ),
                KOKKOS_LAMBDA( const int cb, const int i, const int j ) {
                    layer_v( cb, i, j ) =
                        ( alpha_v( cb, i, j ) > Scalar( 0.0 ) ) ? 0 : -1;
                } );

            for ( int l = 1; l <= nlayers; ++l )
            {
                Kokkos::parallel_for(
                    "ibm_tag_ghost_layer_2d",
                    Kokkos::MDRangePolicy<ExecutionSpace, Kokkos::Rank<3>>(
                        { 0, 1, 1 }, { ncb, nx - 1, ny - 1 } ),
                    KOKKOS_LAMBDA( const int cb, const int i, const int j ) {
                        if ( layer_v( cb, i, j ) != -1 )
                            return;
                        bool adj = false;
                        for ( int dy = -1; dy <= 1 && !adj; ++dy )
                            for ( int dx = -1; dx <= 1; ++dx )
                            {
                                if ( layer_v( cb, i + dx, j + dy ) == l - 1 )
                                {
                                    adj = true;
                                    break;
                                }
                            }
                        if ( adj )
                            layer_v( cb, i, j ) = l;
                    } );
            }

            const int bx = _block_cells[0];
            const int by = _block_cells[1];
            const std::size_t nown = static_cast<std::size_t>( ncb ) * bx * by;

            int total = 0;
            std::vector<int> per_layer_counts( nlayers, 0 );
            for ( int l = 1; l <= nlayers; ++l )
            {
                int lcount = 0;
                Kokkos::parallel_reduce(
                    "ibm_count_layer_2d",
                    Kokkos::RangePolicy<ExecutionSpace>( 0, nown ),
                    KOKKOS_LAMBDA( const std::size_t idx, int& count ) {
                        const int cb = static_cast<int>( idx / ( bx * by ) );
                        const std::size_t rem = idx % ( bx * by );
                        const int ii = static_cast<int>( rem / by ) + ng;
                        const int jj = static_cast<int>( rem % by ) + ng;
                        if ( layer_v( cb, ii, jj ) == l )
                            count += 1;
                    },
                    lcount );
                per_layer_counts[l - 1] = lcount;
                total += lcount;
                _ghost_layer_offsets[l] = total;
            }

            _ghost_cell_coords =
                Kokkos::View<int**, Kokkos::LayoutRight, MemorySpace>(
                    Kokkos::view_alloc( Kokkos::WithoutInitializing,
                                        "ibm_ghost_cell_coords" ),
                    total, 3 );
            auto coords_v = _ghost_cell_coords;

            for ( int l = 1; l <= nlayers; ++l )
            {
                if ( per_layer_counts[l - 1] == 0 )
                    continue;
                int base = _ghost_layer_offsets[l - 1];
                Kokkos::parallel_scan(
                    "ibm_pack_layer_2d",
                    Kokkos::RangePolicy<ExecutionSpace>( 0, nown ),
                    KOKKOS_LAMBDA( const std::size_t idx, int& running,
                                   const bool final_pass ) {
                        const int cb = static_cast<int>( idx / ( bx * by ) );
                        const std::size_t rem = idx % ( bx * by );
                        const int ii = static_cast<int>( rem / by ) + ng;
                        const int jj = static_cast<int>( rem % by ) + ng;
                        const int match =
                            ( layer_v( cb, ii, jj ) == l ) ? 1 : 0;
                        if ( final_pass && match )
                        {
                            const int out = base + running;
                            coords_v( out, 0 ) = cb;
                            coords_v( out, 1 ) = ii;
                            coords_v( out, 2 ) = jj;
                        }
                        running += match;
                    } );
            }
        }
    }

  private:
    bool _active = false;
    int _num_local_blocks = 0;
    int _num_cut_blocks = 0;
    int _num_pure_fluid_blocks = 0;
    int _num_pure_solid_blocks = 0;
    int _halo_width = 0;
    int _num_solid_ghost = 0;
    std::array<int, NumDim> _block_cells{};

    Kokkos::View<int*, MemorySpace> _block_class;
    Kokkos::View<int*, MemorySpace> _block_to_cut;
    Kokkos::View<int*, MemorySpace> _cut_block_ids;
    Kokkos::View<int*, MemorySpace> _pure_fluid_block_ids;
    Kokkos::View<int*, MemorySpace> _pure_solid_block_ids;

    CellScalars _alpha;
    CellLabels _cell_class;
    CellScalars _phi_center;
    CellScalars _wall_area;
    CellVectors _wall_normal;
    FaceApertures _face_aperture;
    CellLabels _ghost_layer;
    mutable MixingFractions _mixing_fractions;
    mutable MixingNeighborhoods _mixing_neighborhoods;
    mutable ScalarType _mix_threshold = -1;

    Kokkos::View<int**, Kokkos::LayoutRight, MemorySpace> _ghost_cell_coords;
    std::vector<int> _ghost_layer_offsets;
    std::vector<SolidGhostDonors> _ghost_donors;
};

//! Fluid volume fraction in a two- or three-dimensional cut block.
template <class View>
KOKKOS_INLINE_FUNCTION Scalar fluidVolume( const View& v, int cb, int i, int j,
                                           int k )
{
    if constexpr ( View::rank == 4 )
        return v( cb, i, j, k );
    else
        return v( cb, i, j );
}

} // namespace ibm
} // namespace heliosk

#endif // end HELIOSK_IBM_CUT_CELL_MESH_HPP

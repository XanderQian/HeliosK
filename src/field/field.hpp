#ifndef HELIOSK_FIELD_FIELD_HPP
#define HELIOSK_FIELD_FIELD_HPP

#include <functional>
#include <memory>
#include <string>
#include <type_traits>
#include <utility>

#include <Cabana_Grid.hpp>
#include <Kokkos_Core.hpp>

namespace heliosk
{
namespace field
{

//---------------------------------------------------------------------------//
/*!
  \file field.hpp
  \brief Statically typed block-packed structured-grid field with halo exchange.

  A field is a multi-component array of data defined over the entities
  (cells, faces, nodes) of local adaptive mesh blocks, including a layer of
  ghost entities for stencil access across sibling blocks and MPI ranks.

  The module is deliberately physics-free: it provides storage, index space
  queries, and Cabana::Grid halo communication without encoding equations of
  state or physical boundary laws.

  \tparam Scalar      Component value type, e.g. double.
  \tparam NumDim      Spatial dimension: 2 or 3.
  \tparam NumComp     Number of components per entity, fixed at compile time.
  \tparam EntityType  Grid entity the field lives on:
                      Cabana::Grid::Cell, Face<Dim>, Node, Edge<Dim>.
  \tparam LayoutType  Kokkos memory layout of the underlying view
                      (e.g. Kokkos::LayoutRight / Kokkos::LayoutLeft).
  \tparam MemorySpace Kokkos memory space.
  \tparam MeshType    Cabana mesh type (defaults to AdaptiveMesh).
*/
template <class Scalar, std::size_t NumDim, int NumComp,
          class EntityType = Cabana::Grid::Cell,
          class LayoutType =
              typename Kokkos::DefaultExecutionSpace::array_layout,
          class MemorySpace = Kokkos::DefaultExecutionSpace::memory_space,
          class MeshType = Cabana::Grid::AdaptiveMesh<Scalar, NumDim>>
class Field
{
    static_assert( NumDim == 2 || NumDim == 3,
                   "Field: only 2D and 3D are supported" );
    static_assert( NumComp > 0, "Field: need at least one component" );

  public:
    using scalar_type = Scalar;
    using entity_type = EntityType;
    using layout_type = LayoutType;
    using memory_space = MemorySpace;
    using execution_space = typename memory_space::execution_space;
    using mesh_type = MeshType;

    static constexpr std::size_t num_space_dim = NumDim;
    static constexpr int num_components = NumComp;

    using cabana_layout_type = Cabana::Grid::ArrayLayout<EntityType, MeshType>;
    using cabana_array_type = Cabana::Grid::Array<Scalar, EntityType, MeshType,
                                                  LayoutType, MemorySpace>;
    using view_type = typename cabana_array_type::view_type;

    Field() = default;

    //-----------------------------------------------------------------------//
    /*!
      \brief Construct a field over an existing decomposed local grid.

      \param label      Label for debugging/profiling output.
      \param local_grid The decomposed local block grid, including ghost sizing.
    */
    Field( const std::string& label,
           std::shared_ptr<Cabana::Grid::LocalGrid<MeshType>> local_grid )
        : _layout( Cabana::Grid::createArrayLayout( local_grid, NumComp,
                                                    EntityType() ) )
        , _array( Cabana::Grid::createArray<Scalar, LayoutType, MemorySpace>(
              label, _layout ) )
    {
    }

    //-----------------------------------------------------------------------//

    //! Raw data view for Kokkos kernels: (block, i, j[, k], component).
    view_type view() const { return _array->view(); }

    //! Field label.
    std::string label() const { return _array->label(); }

    //! Cabana array layout.
    std::shared_ptr<cabana_layout_type> layout() const { return _layout; }

    //! Underlying Cabana::Grid::Array for Cabana communication utilities.
    cabana_array_type& array() { return *_array; }
    const cabana_array_type& array() const { return *_array; }

    //! Halo width of the underlying LocalGrid.
    int haloWidth() const { return _layout->localGrid()->haloCellWidth(); }

    //-----------------------------------------------------------------------//

    //! Index space of this field for a given decomposition and index type,
    //! with block as axis 0 and component appended as the last dimension.
    template <class DecompositionTag, class IndexType>
    auto indexSpace( DecompositionTag decomposition_tag,
                     IndexType index_type ) const
    {
        return _layout->indexSpace( decomposition_tag, index_type );
    }

    //-----------------------------------------------------------------------//

    //! Standard Cabana halo gather/scatter ghost fill.
    void fillGhosts()
    {
        ensureHalo();
        _halo->gather( execution_space(), *_array );
        _halo->scatter( execution_space(),
                        Cabana::Grid::ScatterReduce::Replace(), *_array );
    }

    //! Multi-resolution ghost synchronization interleaved with per-level
    //! physical boundary fills and prolongation slope admissibility check.
    template <class AdmissiblePred, class LevelBcFn>
    void fillGhosts( AdmissiblePred&& is_admissible, LevelBcFn&& fill_level_bc,
                     const std::function<void()>& interior = {} )
    {
        ensureHalo();
        _halo->exchangeWithBoundaries(
            *_array, std::forward<AdmissiblePred>( is_admissible ),
            std::forward<LevelBcFn>( fill_level_bc ), interior );
    }

  private:
    void ensureHalo()
    {
        if ( !_halo )
        {
            _halo = Cabana::Grid::createHalo(
                Cabana::Grid::NodeHaloPattern<NumDim>(),
                _layout->localGrid()->haloCellWidth(), *_array );
        }
    }

    std::shared_ptr<cabana_layout_type> _layout;
    std::shared_ptr<cabana_array_type> _array;
    decltype( Cabana::Grid::createHalo(
        Cabana::Grid::NodeHaloPattern<NumDim>(), 0,
        std::declval<cabana_array_type&>() ) ) _halo;
};

//! Access one component of a block-packed field in two or three dimensions.
template <class View>
KOKKOS_INLINE_FUNCTION typename View::reference_type
component( const View& v, int b, int i, int j, int k, int c )
{
    if constexpr ( View::rank == 5 )
        return v( b, i, j, k, c );
    else
        return v( b, i, j, c );
}

} // namespace field
} // namespace heliosk

#endif // end HELIOSK_FIELD_FIELD_HPP

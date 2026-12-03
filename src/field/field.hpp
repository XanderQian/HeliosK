#ifndef HELIOSK_FIELD_FIELD_HPP
#define HELIOSK_FIELD_FIELD_HPP

#include <memory>
#include <string>

#include <Cabana_Grid.hpp>
#include <Kokkos_Core.hpp>

namespace heliosk
{
namespace field
{

//---------------------------------------------------------------------------//
/*!
  \brief Statically typed structured-grid field with halo exchange.

  A field is a multi-component array of data defined over the entities
  (cells, faces, nodes) of a structured mesh block, including a layer of
  ghost entities for stencil access across MPI ranks.

  The module is deliberately physics-free: it does not know what the
  components mean, how they relate to any equation of state, or how they
  are updated. It provides exactly three things:

    1. storage, allocated over the ghosted local index space;
    2. index space queries, forwarded from the underlying layout;
    3. halo exchange, fillGhosts(), which updates ghost entities from
       neighboring ranks.

  \tparam Scalar      Component value type, e.g. double.
  \tparam NumDim      Spatial dimension: 2 or 3.
  \tparam NumComp     Number of components per entity, fixed at compile time.
  \tparam EntityType  Grid entity the field lives on:
                      Cabana::Grid::Cell, Face<Dim>, Node, Edge<Dim>.
  \tparam LayoutType  Kokkos memory layout of the underlying view
                      (e.g. Kokkos::LayoutRight / Kokkos::LayoutLeft).
                      LayoutRight makes the components of one entity
                      contiguous, which suits per-entity flux/reconstruction
                      kernels; LayoutLeft makes one component contiguous
                      across entities, which suits component-wise sweeping.
                      This choice does not affect the interface, only
                      performance.
  \tparam MemorySpace Kokkos memory space.
  \tparam MeshType    Cabana mesh type. Defaults to uniform; non-uniform
                      meshes only require a different mesh type here.
*/
template <class Scalar, std::size_t NumDim, int NumComp,
          class EntityType = Cabana::Grid::Cell,
          class LayoutType = Kokkos::LayoutRight,
          class MemorySpace = Kokkos::DefaultExecutionSpace::memory_space,
          class MeshType = Cabana::Grid::UniformMesh<Scalar, NumDim>>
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

    //! so kernels can interact with Cabana utilities when needed)
    using cabana_layout_type = Cabana::Grid::ArrayLayout<EntityType, MeshType>;
    using cabana_array_type = Cabana::Grid::Array<Scalar, EntityType, MeshType,
                                                  LayoutType, MemorySpace>;
    using view_type = typename cabana_array_type::view_type;

    //-----------------------------------------------------------------------//
    /*!
      \brief Construct a field over an existing decomposed local grid.

      The decomposition is a dependency, not a creation: all fields of a
      simulation share one local grid, which is built once outside this
      module together with its halo width.

      \param label      Label for debugging/profiling output.
      \param local_grid The decomposed local mesh block, including its
                        ghost layer sizing.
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

    //! Raw data view for use in Kokkos kernels. Indexing is in the local
    //! ghosted coordinate system: (i, j, k, component) in 3D. Owned entities
    //! start at the halo width in each direction; ghost entities occupy the
    //! margins. No encapsulation is added here on purpose - element access
    //! is the caller's business.
    view_type view() const { return _array->view(); }

    //! Field label.
    std::string label() const { return _array->label(); }

    //! Cabana array layout, mainly for interacting with Cabana utilities.
    std::shared_ptr<cabana_layout_type> layout() const { return _layout; }

    //-----------------------------------------------------------------------//

    //! Index space of this field for a given decomposition and index type,
    //! with the component dimension appended as the last dimension.
    /*!
      Typical use:
      \code
      auto space = U.indexSpace( Cabana::Grid::Own(), Cabana::Grid::Local() );
      Kokkos::parallel_for( "kernel",
          Cabana::Grid::createExecutionPolicy( space, execution_space() ),
          KOKKOS_LAMBDA( const int i, const int j, const int k, const int c )
          { ... } );
      \endcode
    */
    template <class DecompositionTag, class IndexType>
    auto indexSpace( DecompositionTag decomposition_tag,
                     IndexType index_type ) const
    {
        return _layout->indexSpace( decomposition_tag, index_type );
    }

    //-----------------------------------------------------------------------//

    /*!
      \brief Update all ghost entities from the owning neighboring ranks.

      Gathers owned boundary data, performs the MPI exchange, and scatters
      the received data into the ghost layer. Owned data is never modified.

      The communication pattern and buffers are built once on first use and
      reused for the lifetime of the field, so per-timestep cost is the
      exchange itself, not the setup.
    */
    void fillGhosts()
    {
        if ( !_halo )
        {
            // NOTE: exact pattern/reduce semantics to be verified against
            // Cabana::Grid::createHalo when first compiled.
            _halo = Cabana::Grid::createHalo(
                Cabana::Grid::NodeHaloPattern<NumDim>(),
                _layout->localGrid()->haloCellWidth(), *_array );
        }
        _halo->gather( execution_space(), *_array );
        _halo->scatter( execution_space(),
            Cabana::Grid::ScatterReduce::Replace(), *_array );
    }

  private:
    std::shared_ptr<cabana_layout_type> _layout;
    std::shared_ptr<cabana_array_type> _array;
    // Lazily constructed halo. Type intentionally unnamed here; deduced
    // at first fillGhosts() call.
    decltype( Cabana::Grid::createHalo(
        Cabana::Grid::NodeHaloPattern<NumDim>(), 0,
        std::declval<cabana_array_type&>() ) ) _halo;
};

} // namespace field
} // namespace heliosk

#endif

/****************************************************************************
 * Copyright (c) 2018-2025 by the Cabana authors                            *
 * All rights reserved.                                                     *
 *                                                                          *
 * This file is part of the Cabana library. Cabana is distributed under a   *
 * BSD 3-clause license. For the licensing terms see the LICENSE file in    *
 * the top-level directory.                                                 *
 *                                                                          *
 * SPDX-License-Identifier: BSD-3-Clause                                    *
 ****************************************************************************/

/*!
  \file Cabana_Grid_AdaptiveArray.hpp
  \brief ArrayLayout and Array specializations for AdaptiveMesh.
*/
#ifndef CABANA_GRID_ADAPTIVEARRAY_HPP
#define CABANA_GRID_ADAPTIVEARRAY_HPP

#include <Cabana_Grid_AdaptiveMesh.hpp>
#include <Cabana_Grid_Array.hpp>
#include <Cabana_Grid_IndexSpace.hpp>
#include <Cabana_Grid_Types.hpp>

#include <Kokkos_Core.hpp>

#include <cstddef>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace Cabana
{
namespace Grid
{

//---------------------------------------------------------------------------//
/*!
  \brief ArrayLayout specialization for AdaptiveMesh.

  Appends the degrees-of-freedom dimension to the block-packed LocalGrid
  index space, producing rank NumSpaceDim + 2: (block, i, j[, k], dof).
*/
template <class EntityType, class MeshScalar, std::size_t NumSpaceDim>
class ArrayLayout<EntityType, AdaptiveMesh<MeshScalar, NumSpaceDim>>
{
  public:
    using entity_type = EntityType;
    using mesh_type = AdaptiveMesh<MeshScalar, NumSpaceDim>;
    static constexpr std::size_t num_space_dim = NumSpaceDim;
    static constexpr long index_rank = static_cast<long>( NumSpaceDim + 2 );

    ArrayLayout( const std::shared_ptr<LocalGrid<mesh_type>>& local_grid,
                 const int dofs_per_entity )
        : _local_grid( local_grid )
        , _dofs_per_entity( dofs_per_entity )
    {
    }

    const std::shared_ptr<LocalGrid<mesh_type>>& localGrid() const
    {
        return _local_grid;
    }

    int dofsPerEntity() const { return _dofs_per_entity; }

    template <class DecompositionTag, class IndexType>
    IndexSpace<index_rank> indexSpace( DecompositionTag decomposition_tag,
                                       IndexType index_type ) const
    {
        return appendDimension( _local_grid->indexSpace( decomposition_tag,
                                                         EntityType(),
                                                         index_type ),
                                _dofs_per_entity );
    }

  private:
    std::shared_ptr<LocalGrid<mesh_type>> _local_grid;
    int _dofs_per_entity = 0;
};

//---------------------------------------------------------------------------//
/*!
  \brief Array specialization for AdaptiveMesh.
*/
template <class Scalar, class EntityType, class MeshScalar,
          std::size_t NumSpaceDim, class... Params>
class Array<Scalar, EntityType, AdaptiveMesh<MeshScalar, NumSpaceDim>,
            Params...>
{
  public:
    using value_type = Scalar;
    using entity_type = EntityType;
    using mesh_type = AdaptiveMesh<MeshScalar, NumSpaceDim>;
    static constexpr std::size_t num_space_dim = NumSpaceDim;
    static constexpr std::size_t view_rank = NumSpaceDim + 2;

    using array_layout = ArrayLayout<entity_type, mesh_type>;

    using view_type = std::conditional_t<
        3 == num_space_dim, Kokkos::View<value_type*****, Params...>,
        std::conditional_t<2 == num_space_dim,
                           Kokkos::View<value_type****, Params...>, void>>;

    using memory_space = typename view_type::memory_space;
    static_assert( Kokkos::is_memory_space<memory_space>() );

    using execution_space = typename memory_space::execution_space;

    Array( const std::string& label,
           const std::shared_ptr<array_layout>& layout )
        : _layout( layout )
        , _data( createView<value_type, Params...>(
              label, layout->indexSpace( Ghost(), Local() ) ) )
    {
    }

    Array( const std::shared_ptr<array_layout>& layout, const view_type& view )
        : _layout( layout )
        , _data( view )
    {
        auto ghost_space = layout->indexSpace( Ghost(), Local() );
        for ( std::size_t d = 0; d < view_rank; ++d )
        {
            if ( static_cast<long>( view.extent( d ) ) !=
                 ghost_space.extent( d ) )
            {
                throw std::runtime_error(
                    "Cabana::Grid::Array<AdaptiveMesh>: layout and view "
                    "dimensions do not match (View label: " +
                    view.label() + ")" );
            }
        }
    }

    std::shared_ptr<array_layout> layout() const { return _layout; }
    view_type view() const { return _data; }
    std::string label() const { return _data.label(); }

  private:
    std::shared_ptr<array_layout> _layout;
    view_type _data;

  public:
    using subview_type = decltype( createSubview(
        _data, _layout->indexSpace( Ghost(), Local() ) ) );
    using subview_layout = typename subview_type::array_layout;
    using subview_memory_traits = typename subview_type::memory_traits;
    using subarray_type = Array<Scalar, EntityType, mesh_type, subview_layout,
                                memory_space, subview_memory_traits>;
};

} // namespace Grid
} // namespace Cabana

#endif // end CABANA_GRID_ADAPTIVEARRAY_HPP

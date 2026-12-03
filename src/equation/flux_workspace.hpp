#ifndef HELIOSK_EQUATION_FLUX_WORKSPACE_HPP
#define HELIOSK_EQUATION_FLUX_WORKSPACE_HPP

#include <memory>
#include <string>
#include <tuple>
#include <utility>

#include <Cabana_Grid.hpp>

#include "field/field.hpp"

namespace heliosk
{
namespace equation
{

//---------------------------------------------------------------------------//
/*!
  \file flux_workspace.hpp
  \brief Reusable face-centered flux storage across spatial directions.
*/
template <class CellFieldType>
class FaceFluxWorkspace
{
  public:
    using scalar_type = typename CellFieldType::scalar_type;
    using layout_type = typename CellFieldType::layout_type;
    using memory_space = typename CellFieldType::memory_space;
    using mesh_type = typename CellFieldType::mesh_type;

    static constexpr std::size_t num_space_dim = CellFieldType::num_space_dim;
    static constexpr int num_components = CellFieldType::num_components;

    template <int Dir>
    using face_field_type =
        field::Field<scalar_type, num_space_dim, num_components,
                     Cabana::Grid::Face<Dir>, layout_type, memory_space,
                     mesh_type>;

    explicit FaceFluxWorkspace(
        const std::shared_ptr<Cabana::Grid::LocalGrid<mesh_type>>& local_grid )
        : FaceFluxWorkspace( local_grid,
                             std::make_index_sequence<num_space_dim>{} )
    {
    }

    template <int Dir>
    face_field_type<Dir>& flux()
    {
        return std::get<Dir>( _fluxes );
    }

    template <int Dir>
    const face_field_type<Dir>& flux() const
    {
        return std::get<Dir>( _fluxes );
    }

  private:
    template <std::size_t... Dirs>
    static auto makeTupleType( std::index_sequence<Dirs...> )
        -> std::tuple<face_field_type<(int)Dirs>...>;

    using tuple_type =
        decltype( makeTupleType( std::make_index_sequence<num_space_dim>{} ) );

    template <std::size_t... Dirs>
    FaceFluxWorkspace(
        const std::shared_ptr<Cabana::Grid::LocalGrid<mesh_type>>& local_grid,
        std::index_sequence<Dirs...> )
        : _fluxes( face_field_type<(int)Dirs>(
              "face_flux_" + std::to_string( Dirs ), local_grid )... )
    {
    }

    tuple_type _fluxes;
};

} // namespace equation
} // namespace heliosk

#endif // end HELIOSK_EQUATION_FLUX_WORKSPACE_HPP

#ifndef HELIOSK_EQUATION_FACE_FLUX_HPP
#define HELIOSK_EQUATION_FACE_FLUX_HPP

#include <array>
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
  \file face_flux.hpp
  \brief Reusable face-centered flux storage with coarse-fine flux sync.
*/
template <class CellFieldType, int NumExtra = 0>
class FaceFlux
{
  public:
    using scalar_type = typename CellFieldType::scalar_type;
    using layout_type = typename CellFieldType::layout_type;
    using memory_space = typename CellFieldType::memory_space;
    using mesh_type = typename CellFieldType::mesh_type;

    static constexpr std::size_t num_space_dim = CellFieldType::num_space_dim;
    static constexpr int num_components =
        CellFieldType::num_components + NumExtra;

    template <int Dir>
    using face_field_type =
        field::Field<scalar_type, num_space_dim, num_components,
                     Cabana::Grid::Face<Dir>, layout_type, memory_space,
                     mesh_type>;

    FaceFlux() = default;

    explicit FaceFlux(
        const std::shared_ptr<Cabana::Grid::LocalGrid<mesh_type>>& local_grid )
        : FaceFlux( local_grid, std::make_index_sequence<num_space_dim>{} )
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

    //! Device counts of limited Euler reconstructions, limited face fluxes
    //! and inconclusive LF splits. Includes repeated block faces and retries.
    auto limitCounts() const { return _limit_counts; }

    //! Synchronize fine face fluxes onto coarse-fine interfaces (no-op when
    //! max_level == 0).
    void synchronize() const
    {
        using face_view_t = typename face_field_type<0>::view_type;
        if constexpr ( num_space_dim == 3 )
        {
            std::array<face_view_t, 3> views = {
                flux<0>().view(), flux<1>().view(), flux<2>().view() };
            _flux_sync.synchronize( views );
        }
        else
        {
            std::array<face_view_t, 2> views = { flux<0>().view(),
                                                 flux<1>().view() };
            _flux_sync.synchronize( views );
        }
    }

  private:
    template <std::size_t... Dirs>
    static auto makeTupleType( std::index_sequence<Dirs...> )
        -> std::tuple<face_field_type<(int)Dirs>...>;

    using tuple_type =
        decltype( makeTupleType( std::make_index_sequence<num_space_dim>{} ) );

    template <std::size_t... Dirs>
    FaceFlux(
        const std::shared_ptr<Cabana::Grid::LocalGrid<mesh_type>>& local_grid,
        std::index_sequence<Dirs...> )
        : _fluxes( face_field_type<(int)Dirs>(
              "face_flux_" + std::to_string( Dirs ), local_grid )... )
        , _flux_sync( *local_grid, num_components )
        , _limit_counts( "positivity_counts", 3 )
    {
    }

    tuple_type _fluxes;
    Cabana::Grid::AdaptiveFluxSync<scalar_type, mesh_type, memory_space>
        _flux_sync;
    Kokkos::View<unsigned long long*, memory_space> _limit_counts;
};

} // namespace equation
} // namespace heliosk

#endif // end HELIOSK_EQUATION_FACE_FLUX_HPP

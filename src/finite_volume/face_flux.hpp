//---------------------------------------------------------------------------//
/*!
  \file face_flux.hpp
  \brief Reusable face-centered flux storage with coarse-fine flux sync.
*/
#ifndef HELIOSK_FINITE_VOLUME_FACE_FLUX_HPP
#define HELIOSK_FINITE_VOLUME_FACE_FLUX_HPP

#include <array>
#include <memory>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>

#include <Cabana_Grid.hpp>

#include "mesh/field.hpp"

namespace heliosk
{
namespace finite_volume
{
template <class CellFieldType, int NumExtra = 0>
class FaceFlux
{
  public:
    using ScalarValue = typename CellFieldType::ScalarValue;
    using FieldLayout = typename CellFieldType::FieldLayout;
    using FieldMemory = typename CellFieldType::FieldMemory;
    using ExecutionSpace = typename CellFieldType::ExecutionSpace;
    using GridMesh = typename CellFieldType::GridMesh;

    static constexpr std::size_t num_space_dim = CellFieldType::num_space_dim;
    static constexpr int num_components =
        CellFieldType::num_components + NumExtra;

    template <int Dir>
    using FaceField = mesh::Field<ScalarValue, num_space_dim, num_components,
                                  Cabana::Grid::Face<Dir>, FieldLayout,
                                  FieldMemory, GridMesh>;

    FaceFlux() = default;

    explicit FaceFlux(
        const std::shared_ptr<Cabana::Grid::LocalGrid<GridMesh>>& local_grid )
        : FaceFlux( local_grid, std::make_index_sequence<num_space_dim>{} )
    {
    }

    template <int Dir>
    FaceField<Dir>& flux()
    {
        return std::get<Dir>( _fluxes );
    }

    template <int Dir>
    const FaceField<Dir>& flux() const
    {
        return std::get<Dir>( _fluxes );
    }

    //! Device counts of limited Euler reconstructions, limited face fluxes
    //! and inconclusive LF splits. Includes repeated block faces.
    auto limitCounts() const { return _limit_counts; }

    //! Synchronize fine fluxes onto coarse faces. A split sweep can
    //! restrict the exchange to its own axis. Defaults to all axes.
    void synchronize( const ExecutionSpace& exec = {}, int axis = -1 ) const
    {
        std::apply(
            [this, &exec, axis]( const auto&... faces )
            {
                _flux_sync.synchronize( std::array{ faces.view()... }, exec,
                                        axis );
            },
            _fluxes );
    }

  private:
    using DirectionalFluxes = std::conditional_t<
        num_space_dim == 2, std::tuple<FaceField<0>, FaceField<1>>,
        std::tuple<FaceField<0>, FaceField<1>, FaceField<2>>>;

    template <std::size_t... Dirs>
    FaceFlux(
        const std::shared_ptr<Cabana::Grid::LocalGrid<GridMesh>>& local_grid,
        std::index_sequence<Dirs...> )
        : _fluxes( FaceField<Dirs>( "face_flux_" + std::to_string( Dirs ),
                                    local_grid )... )
        , _flux_sync( *local_grid, num_components )
        , _limit_counts( "positivity_counts", 3 )
    {
    }

    DirectionalFluxes _fluxes;
    Cabana::Grid::AdaptiveFluxSync<ScalarValue, GridMesh, FieldMemory>
        _flux_sync;
    Kokkos::View<unsigned long long*, FieldMemory> _limit_counts;
};

} // namespace finite_volume
} // namespace heliosk

#endif // end HELIOSK_FINITE_VOLUME_FACE_FLUX_HPP

//---------------------------------------------------------------------------//
/*!
  \file level_set.hpp
  \brief ENO transport and subcell-anchored reinitialization of signed distance.

  Both sharp-interface models use positive distance in liquid. The geometric
  cut cells additionally keep all samples supporting a crossed simplex fixed
  during reinitialization, so its volume and apertures cannot move.
*/
#ifndef HELIOSK_MULTIPHASE_LEVEL_SET_HPP
#define HELIOSK_MULTIPHASE_LEVEL_SET_HPP

#include "math/slope_limiter.hpp"
#include "mesh/field.hpp"
#include "model/sharp_interface_model.hpp"
#include <concepts>

namespace heliosk
{
namespace multiphase
{
namespace sharp
{
//---------------------------------------------------------------------------//
template <class View>
KOKKOS_INLINE_FUNCTION Scalar upwindDerivative( const View& u, int b, int i,
                                                int j, int dir, Scalar speed,
                                                Scalar h, int k = 0 )
{
    constexpr int c = model::SharpInterfaceModel::ConservedIndex::phi;
    const auto phi = [&]( int d )
    {
        return mesh::component( u, b, i + ( dir == 0 ) * d,
                                j + ( dir == 1 ) * d, k + ( dir == 2 ) * d, c );
    };
    const Scalar center = phi( 0 ), minus = phi( -1 ), plus = phi( 1 );
    const Scalar second = plus - 2 * center + minus;
    if ( speed >= 0 )
        return ( center - minus +
                 0.5 *
                     math::minmod( second, center - 2 * minus + phi( -2 ) ) ) /
               h;
    return ( plus - center -
             0.5 * math::minmod( second, phi( 2 ) - 2 * plus + center ) ) /
           h;
}

//---------------------------------------------------------------------------//
//! Compact the signed-distance band once per SSPRK step. The list and its
//! length stay in the execution space, even during CUDA graph replay. A
//! one-cell growth layer admits newly approached cells as the front moves.
struct DistanceBand
{
    using Space = Kokkos::DefaultExecutionSpace;
    Kokkos::View<int*, typename Space::memory_space> cells;
    int blocks = 0, nx = 0, ny = 0, nz = 0, ng = 0;
    static constexpr int radius = 8;

    DistanceBand() = default;

    template <class Mesh>
    explicit DistanceBand( const Mesh& mesh )
        : blocks( mesh.numLocalBlocks() )
        , nx( mesh.blockCells()[0] )
        , ny( mesh.blockCells()[1] )
        , nz( Dim == 3 ? mesh.blockCells()[Dim - 1] : 1 )
        , ng( mesh.haloWidth() )
    {
        cells =
            decltype( cells )( "level_set_band", 1 + blocks * nx * ny * nz );
    }

    //! Keep adjacent threads on adjacent field indices in either layout.
    KOKKOS_INLINE_FUNCTION Kokkos::Array<int, 4> point( int slot ) const
    {
        if constexpr ( std::same_as<typename Space::array_layout,
                                    Kokkos::LayoutLeft> )
        {
            const int b = slot % blocks;
            slot /= blocks;
            return { b, ng + slot % nx, ng + slot / nx % ny,
                     Dim == 3 ? ng + slot / ( nx * ny ) : 0 };
        }
        return { slot / ( nx * ny * nz ), ng + slot / ( ny * nz ) % nx,
                 ng + slot / nz % ny, Dim == 3 ? ng + slot % nz : 0 };
    }

    template <class Field, class Mesh>
    void locate( const Field& state, const Mesh& mesh,
                 const Space& exec = {} ) const
    {
        using C = model::SharpInterfaceModel::ConservedIndex;
        const auto band = *this;
        const int total = blocks * nx * ny * nz;
        const auto u = state.view();
        const auto spacing = mesh.blockCellSizes();
        Kokkos::parallel_scan(
            "locate_level_set_band",
            Kokkos::RangePolicy<Space>( exec, 0, total ),
            KOKKOS_LAMBDA( int index, int& count, bool final ) {
                const auto p = band.point( index );
                const int b = p[0], i = p[1], j = p[2], k = p[3];
                Scalar h = spacing( b, 0 );
                for ( std::size_t d = 1; d < Dim; ++d )
                    h = Kokkos::max( h, spacing( b, d ) );
                const Scalar phi = mesh::component( u, b, i, j, k, C::phi );
                const Scalar alpha = mesh::component( u, b, i, j, k, C::alpha );
                bool near = Kokkos::abs( phi ) <= radius * h ||
                            ( alpha > 0 && alpha < 1 );
                for ( std::size_t d = 0; d < Dim && !near; ++d )
                    for ( int s = -1; s <= 1; s += 2 )
                    {
                        const Scalar other = mesh::component(
                            u, b, i + ( d == 0 ) * s, j + ( d == 1 ) * s,
                            k + ( d == 2 ) * s, C::phi );
                        near |= ( other >= 0 ) != ( phi >= 0 ) ||
                                Kokkos::abs( other ) <= radius * h;
                    }
                if ( near )
                {
                    ++count;
                    if ( final )
                        band.cells( count ) = index;
                }
                if ( final && index + 1 == total )
                    band.cells( 0 ) = count;
            } );
    }

    template <class Operation>
    void forEach( const char* label, const Space& exec,
                  const Operation& operation ) const
    {
        const auto band = *this;
        int total = blocks * nx * ny * nz;
        // A host-readable CUDA allocation can still have a pending scan on
        // the capture stream. Its length is consumed by device threads only.
        if constexpr ( std::same_as<typename Space::memory_space,
                                    Kokkos::HostSpace> )
            total = cells( 0 );
        Kokkos::parallel_for(
            label, Kokkos::RangePolicy<Space>( exec, 0, total ),
            KOKKOS_LAMBDA( int slot ) {
                if ( slot >= band.cells( 0 ) )
                    return;
                const auto p = band.point( band.cells( slot + 1 ) );
                operation( p[0], p[1], p[2], p[3] );
            } );
    }
};

//---------------------------------------------------------------------------//
//! First-order Godunov discretization of the signed-distance equation.
template <class Field, class Mesh, class Params>
void advanceDistance( Field& state, Field& stage, const Mesh& mesh,
                      const Params& params, int iteration,
                      const typename Field::ExecutionSpace& exec = {},
                      const DistanceBand* band = nullptr )
{
    using C = model::SharpInterfaceModel::ConservedIndex;
    constexpr int dim = Field::num_space_dim;
    const auto u = state.view(), next = stage.view();
    const auto spacing =
        mesh.template blockCellSizes<typename Field::FieldMemory>();
    const auto cells = [&]( auto decomp )
    {
        return Cabana::Grid::createExecutionPolicy(
            mesh.localGrid()->indexSpace( decomp, Cabana::Grid::Cell(),
                                          Cabana::Grid::Local() ),
            exec );
    };
    const auto sweep = [&]( const char* label, const auto& operation )
    {
        if ( band )
            band->forEach( label, exec, operation );
        else
            Kokkos::parallel_for( label, cells( Cabana::Grid::Own() ),
                                  operation );
    };
    // The reference sign remains fixed through every pseudo-time sweep.
    // At a cut, also freeze every sample entering its vertex interpolation.
    constexpr bool geometric = requires { Params::preserve_cut_geometry; };
    if ( iteration == 0 )
    {
        if constexpr ( geometric )
            sweep(
                "cut_distance_anchors",
                KOKKOS_LAMBDA( int b, int i, int j, int k = 0 ) {
                    const Scalar phi = mesh::component( u, b, i, j, k, C::phi );
                    auto& reference =
                        mesh::component( next, b, i, j, k, C::alpha );
                    reference = 0;
                    for ( int x = -1; x <= 1; ++x )
                        for ( int y = -1; y <= 1; ++y )
                            for ( int z = dim == 3 ? -1 : 0;
                                  z <= ( dim == 3 ? 1 : 0 ); ++z )
                            {
                                const Scalar a = mesh::component(
                                    u, b, i + x, j + y, k + z, C::alpha );
                                const Scalar other = mesh::component(
                                    u, b, i + x, j + y, k + z, C::phi );
                                if ( ( a > 0 && a < 1 ) || phi * other <= 0 )
                                    return;
                            }
                    reference = phi;
                } );
        else
            Kokkos::parallel_for(
                "sharp_distance_reference", cells( Cabana::Grid::Ghost() ),
                KOKKOS_LAMBDA( int b, int i, int j, int k = 0 ) {
                    mesh::component( next, b, i, j, k, C::alpha ) =
                        mesh::component( u, b, i, j, k, C::phi );
                } );
    }
    const Scalar cfl = params.reinitialization_cfl;
    sweep(
        "sharp_distance_reinitialize",
        KOKKOS_LAMBDA( int b, int i, int j, int k = 0 ) {
            const Scalar phi = mesh::component( u, b, i, j, k, C::phi );
            const Scalar reference =
                mesh::component( next, b, i, j, k, C::alpha );
            Scalar h = spacing( b, 0 );
            for ( int d = 1; d < dim; ++d )
                h = Kokkos::min( h, spacing( b, d ) );
            auto& result = mesh::component( next, b, i, j, k, C::phi );
            result = phi;
            if ( geometric ? reference == 0 : Kokkos::abs( reference ) > 6 * h )
                return;
            Scalar norm2 = 0;
            for ( int d = 0; d < dim; ++d )
            {
                const int di = d == 0, dj = d == 1, dk = d == 2;
                const auto value = [&]( const auto& v, int s, int c )
                {
                    return mesh::component( v, b, i + s * di, j + s * dj,
                                            k + s * dk, c );
                };
                if ( !geometric && ( ( reference >= 0 ) !=
                                         ( value( next, -1, C::alpha ) >= 0 ) ||
                                     ( reference >= 0 ) !=
                                         ( value( next, 1, C::alpha ) >= 0 ) ) )
                    return;
                const Scalar back =
                    ( phi - value( u, -1, C::phi ) ) / spacing( b, d );
                const Scalar forward =
                    ( value( u, 1, C::phi ) - phi ) / spacing( b, d );
                const Scalar a = reference >= 0 ? Kokkos::max( back, 0.0 )
                                                : Kokkos::min( back, 0.0 );
                const Scalar z = reference >= 0 ? Kokkos::min( forward, 0.0 )
                                                : Kokkos::max( forward, 0.0 );
                norm2 += Kokkos::max( a * a, z * z );
            }
            const Scalar sign =
                reference / Kokkos::sqrt( reference * reference + h * h );
            result = phi - cfl * h * sign * ( Kokkos::sqrt( norm2 ) - 1 );
        } );
    sweep(
        "sharp_distance_commit",
        KOKKOS_LAMBDA( int b, int i, int j, int k = 0 ) {
            mesh::component( u, b, i, j, k, C::phi ) =
                mesh::component( next, b, i, j, k, C::phi );
        } );
}

template <class Field, class Mesh, class Params, class Sync>
void reinitialize( Field& state, Field& stage, const Mesh& mesh,
                   const Params& params, Sync sync,
                   const DistanceBand* band = nullptr,
                   const typename Field::ExecutionSpace& exec = {} )
{
    sync( state );
    for ( int iteration = 0; iteration < params.reinitialization_steps;
          ++iteration )
    {
        advanceDistance( state, stage, mesh, params, iteration, exec, band );
        sync( state );
    }
}
} // namespace sharp
} // namespace multiphase
} // namespace heliosk
#endif // end HELIOSK_MULTIPHASE_LEVEL_SET_HPP

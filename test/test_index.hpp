// Dimension-generic test helpers: let test code index cell views and index
// spaces with 3d-style expressions that collapse correctly in dim-2 builds.
#ifndef HELIOSK_TEST_INDEX_HPP
#define HELIOSK_TEST_INDEX_HPP

#include <array>
#include <type_traits>

#include <Cabana_Grid.hpp>
#include <Kokkos_Core.hpp>
#include <mpi.h>

#include "types.hpp"

namespace heliosk
{
namespace test
{

//! Read/write access to a rank-(Dim+1) cell view with 3d-style indices.
inline constexpr auto at3 = []( auto&& v, const long i, const long j,
                                const long k, const int m ) -> decltype( auto )
{
    if constexpr ( std::decay_t<decltype( v )>::rank == 4 )
        return v( i, j, k, m );
    else
        return v( i, j, m );
};

//! Read/write access to a rank-(Dim+2) block-packed view with 3d-style indices.
inline constexpr auto blockAt3 = []( auto&& v, const long b, const long i,
                                     const long j, const long k,
                                     const int m ) -> decltype( auto )
{
    if constexpr ( std::decay_t<decltype( v )>::rank == 5 )
        return v( b, i, j, k, m );
    else
        return v( b, i, j, m );
};

//! Loop bounds of the third spatial index of an index space: a single
//! degenerate pass in dim-2 builds.
template <class Space>
long kmin3( const Space& space )
{
    if constexpr ( Dim == 3 )
        return space.min( 2 );
    else
        return 0;
}

template <class Space>
long kmax3( const Space& space )
{
    if constexpr ( Dim == 3 )
        return space.max( 2 );
    else
        return 1;
}

//! Loop bounds of the third spatial index of a block-packed index space
//! (axis 0 = block, axes 1..Dim = spatial): a single pass in dim-2 builds.
template <class Space>
long kminBlock3( const Space& space )
{
    if constexpr ( Dim == 3 )
        return space.min( 3 );
    else
        return 0;
}

template <class Space>
long kmaxBlock3( const Space& space )
{
    if constexpr ( Dim == 3 )
        return space.max( 3 );
    else
        return 1;
}

//! Global volume-weighted conserved integral \int U dV across owned cells.
template <class ModelType, class MeshType, class FieldType>
std::array<Scalar, ModelType::CIdx::ncons>
conservedVolumeIntegral( const MeshType& mesh, const FieldType& state )
{
    constexpr int ncons = ModelType::CIdx::ncons;
    const auto& ggrid = *mesh.globalGrid();
    const int nlocal = ggrid.numLocalLeaves();
    auto own = state.indexSpace( Cabana::Grid::Own(), Cabana::Grid::Local() );

    auto h = Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(),
                                                  state.view() );
    std::array<Scalar, ncons> loc{}, glob{};
    for ( int lid = 0; lid < nlocal; ++lid )
    {
        const int lvl = ggrid.localLeaf( lid ).level;
        Scalar cell_vol = Scalar( 1.0 );
        for ( std::size_t d = 0; d < Dim; ++d )
            cell_vol *= ggrid.cellSize( lvl, d );

        std::array<Scalar, ncons> bsum{};
        for ( long k = kminBlock3( own ); k < kmaxBlock3( own ); ++k )
            for ( long j = own.min( 2 ); j < own.max( 2 ); ++j )
                for ( long i = own.min( 1 ); i < own.max( 1 ); ++i )
                    for ( int m = 0; m < ncons; ++m )
                        bsum[m] += blockAt3( h, lid, i, j, k, m );
        for ( int m = 0; m < ncons; ++m )
            loc[m] += bsum[m] * cell_vol;
    }

    const MPI_Datatype mpi_scalar =
        std::is_same_v<Scalar, double> ? MPI_DOUBLE : MPI_FLOAT;
    MPI_Allreduce( loc.data(), glob.data(), ncons, mpi_scalar, MPI_SUM,
                   ggrid.comm() );
    return glob;
}

} // namespace test
} // namespace heliosk

#endif // end HELIOSK_TEST_INDEX_HPP

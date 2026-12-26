//---------------------------------------------------------------------------//
/*! \file conserved_integral.hpp
    \brief Owned-cell bounds and volume integrals of conserved variables.
*/
#ifndef HELIOSK_TEST_MESH_CONSERVED_INTEGRAL_HPP
#define HELIOSK_TEST_MESH_CONSERVED_INTEGRAL_HPP

#include <array>
#include <numbers>
#include <type_traits>

#include <Cabana_Grid.hpp>
#include <Kokkos_Core.hpp>
#include <mpi.h>

#include "math/precision.hpp"
#include "mesh/field.hpp"

namespace heliosk
{
namespace test
{

//! Loop bounds of the third spatial index of a block-packed index space
//! (axis 0 = block, axes 1..Dim = spatial): a single pass in dim-2 builds.
template <class Space>
long firstK( const Space& space )
{
    if constexpr ( Dim == 3 )
        return space.min( 3 );
    else
        return 0;
}

template <class Space>
long pastLastK( const Space& space )
{
    if constexpr ( Dim == 3 )
        return space.max( 3 );
    else
        return 1;
}

//! Global volume-weighted conserved integral \int U dV across owned cells.
template <class ModelType, class MeshType, class FieldType>
std::array<Scalar, ModelType::ConservedIndex::ncons>
conservedVolumeIntegral( const MeshType& mesh, const FieldType& state )
{
    constexpr int ncons = ModelType::ConservedIndex::ncons;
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
        for ( long k = firstK( own ); k < pastLastK( own ); ++k )
            for ( long j = own.min( 2 ); j < own.max( 2 ); ++j )
            {
                Scalar weight = 1;
                if ( mesh.axisymmetric() )
                {
                    const auto row =
                        ggrid.localLeaf( lid ).coord[1] * mesh.blockCells()[1] +
                        j - own.min( 2 );
                    weight = 2 * std::numbers::pi * ( row + 0.5 ) *
                             ggrid.cellSize( lvl, 1 );
                }
                for ( long i = own.min( 1 ); i < own.max( 1 ); ++i )
                    for ( int m = 0; m < ncons; ++m )
                        bsum[m] +=
                            weight * mesh::component( h, lid, i, j, k, m );
            }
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

#endif // end HELIOSK_TEST_MESH_CONSERVED_INTEGRAL_HPP

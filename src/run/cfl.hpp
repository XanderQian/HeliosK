#ifndef HELIOSK_RUN_CFL_HPP
#define HELIOSK_RUN_CFL_HPP

#include <cmath>
#include <concepts>
#include <type_traits>

#include <Cabana_Grid.hpp>
#include <Kokkos_Core.hpp>
#include <mpi.h>

#include "types.hpp"
#include "model/model.hpp"

namespace heliosk
{
namespace run
{

//---------------------------------------------------------------------------//
/*!
  \file cfl.hpp
  \brief Unsplit hyperbolic CFL time-step evaluation.

  Point-wise signal rate:
      sigma_i = sum_d ( |u_d| + c ) / dx_d
  Global stable step:
      dt = cfl / max_i sigma_i   (reduced across Kokkos threads and MPI ranks).
*/
template <model::PhysicalModel M, class S>
struct HyperbolicCFL
{
    using ModelType = M;
    using SoundSpeedType = S;
    using Params = typename M::Params;

    template <std::size_t NSD>
    KOKKOS_INLINE_FUNCTION static Scalar
    inverseDt( const Scalar* P, const Kokkos::Array<Scalar, NSD>& inv_dx,
               const Params& params ) noexcept
    {
        const Scalar c = S::evaluate( P, params );
        Scalar rate = 0.0;
        for ( std::size_t d = 0; d < NSD; ++d )
            rate += ( Kokkos::fabs( P[M::PIdx::u + d] ) + c ) * inv_dx[d];
        return rate;
    }

    template <class FieldType, class MeshType>
    static Scalar computeDt( const FieldType& state, const MeshType& mesh,
                             const Params& params, const Scalar cfl )
    {
        constexpr std::size_t NSD = FieldType::num_space_dim;
        constexpr int ncons = M::ncons();
        constexpr int nprim = M::nprim();
        using exec_space = typename FieldType::execution_space;

        const auto inv_dx = mesh.invCellSizes();
        auto owned = mesh.localGrid()->indexSpace(
            Cabana::Grid::Own(), Cabana::Grid::Cell(), Cabana::Grid::Local() );
        auto u_view = state.view();

        Kokkos::Array<long, NSD> cmin, cmax;
        for ( std::size_t d = 0; d < NSD; ++d )
        {
            cmin[d] = owned.min( d );
            cmax[d] = owned.max( d );
        }
        using policy_t = Kokkos::MDRangePolicy<exec_space, Kokkos::Rank<NSD>,
                                               Kokkos::IndexType<long>>;

        Scalar local_max_rate = 0.0;
        if constexpr ( NSD == 3 )
        {
            Kokkos::parallel_reduce(
                "hyperbolic_cfl", policy_t( cmin, cmax ),
                KOKKOS_LAMBDA( const long i, const long j, const long k,
                               Scalar& max_rate ) {
                    Scalar C[ncons], P[nprim];
                    for ( int m = 0; m < ncons; ++m )
                        C[m] = u_view( i, j, k, m );
                    M::consToPrim( C, P, params );
                    const Scalar r = inverseDt<NSD>( P, inv_dx, params );
                    if ( r > max_rate )
                        max_rate = r;
                },
                Kokkos::Max<Scalar>( local_max_rate ) );
        }
        else
        {
            Kokkos::parallel_reduce(
                "hyperbolic_cfl", policy_t( cmin, cmax ),
                KOKKOS_LAMBDA( const long i, const long j, Scalar& max_rate ) {
                    Scalar C[ncons], P[nprim];
                    for ( int m = 0; m < ncons; ++m )
                        C[m] = u_view( i, j, m );
                    M::consToPrim( C, P, params );
                    const Scalar r = inverseDt<NSD>( P, inv_dx, params );
                    if ( r > max_rate )
                        max_rate = r;
                },
                Kokkos::Max<Scalar>( local_max_rate ) );
        }

        Scalar global_max_rate = local_max_rate;
        const MPI_Datatype mpi_scalar =
            std::is_same_v<Scalar, double> ? MPI_DOUBLE : MPI_FLOAT;
        MPI_Allreduce( &local_max_rate, &global_max_rate, 1, mpi_scalar,
                       MPI_MAX, mesh.globalGrid()->comm() );

        return cfl / global_max_rate;
    }
};

} // namespace run
} // namespace heliosk

#endif // end HELIOSK_RUN_CFL_HPP

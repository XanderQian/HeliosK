#ifndef HELIOSK_AMR_REFINEMENT_INDICATOR_HPP
#define HELIOSK_AMR_REFINEMENT_INDICATOR_HPP

#include <algorithm>
#include <cmath>
#include <vector>

#include <Cabana_Grid.hpp>
#include <Kokkos_Core.hpp>

#include "amr/amr_config.hpp"
#include "model/euler_model.hpp"
#include "types.hpp"

namespace heliosk
{
namespace amr
{

//---------------------------------------------------------------------------//
/*!
  \file refinement_indicator.hpp
  \brief Euler physics admissibility check and Lohner refinement indicator.

  Evaluates the normalized 1D second-difference indicator along every refinable
  spatial axis for both density (contacts / shear layers) and pressure
  (acoustic waves / shocks) on ghost-synchronized blocks:

      chi(q) = |q_+ - 2 q_0 + q_-| /
               ( |q_+ - q_0| + |q_0 - q_-| + eps * (|q_+| + 2|q_0| + |q_-|) )
*/
namespace impl
{

KOKKOS_INLINE_FUNCTION Scalar lohner1D( const Scalar qm, const Scalar q0,
                                        const Scalar qp,
                                        const Scalar eps ) noexcept
{
    const Scalar num = Kokkos::fabs( qp - Scalar( 2.0 ) * q0 + qm );
    const Scalar den =
        Kokkos::fabs( qp - q0 ) + Kokkos::fabs( q0 - qm ) +
        eps * ( Kokkos::fabs( qp ) + Scalar( 2.0 ) * Kokkos::fabs( q0 ) +
                Kokkos::fabs( qm ) + Scalar( 1.0e-30 ) );
    return num / den;
}

} // namespace impl

//---------------------------------------------------------------------------//
//! Physics positivity admissibility check for conservative state prolongation.
template <class ModelType>
    requires model::IsEulerModel<ModelType>::value
KOKKOS_INLINE_FUNCTION bool
isAdmissibleState( const Scalar* U,
                   const typename ModelType::Params& params ) noexcept
{
    Scalar P[ModelType::PIdx::nprim]{};
    ModelType::consToPrim( U, P, params );
    const Scalar rho = P[ModelType::PIdx::rho];
    const Scalar p = P[ModelType::PIdx::p];
    // Portable finite check without std::isfinite: NaN fails x == x,
    // infinities fail x - x == 0 (inf - inf is NaN).
    const bool rho_finite = ( rho == rho ) && ( rho - rho == Scalar( 0 ) );
    const bool p_finite = ( p == p ) && ( p - p == Scalar( 0 ) );
    return rho_finite && p_finite && ( rho > Scalar( 1.0e-13 ) ) &&
           ( p > Scalar( 1.0e-13 ) );
}

//---------------------------------------------------------------------------//
/*!
  \brief Device-copyable admissibility predicate for halo prolongation.
  Holds the model params by value so device kernels can invoke it; the
  halo pack functors capture the predicate by value.
*/
template <class ModelType>
    requires model::IsEulerModel<ModelType>::value
struct AdmissibleStatePred
{
    typename ModelType::Params params;

    KOKKOS_INLINE_FUNCTION bool operator()( const Scalar* U ) const noexcept
    {
        return isAdmissibleState<ModelType>( U, params );
    }
};

//---------------------------------------------------------------------------//
//! Evaluate per-local-block Lohner refinement flags across density & pressure.
template <class ModelType, class MeshType, class FieldType>
    requires model::IsEulerModel<ModelType>::value
std::vector<Cabana::Grid::RefineFlag>
evaluateLohnerFlags( const MeshType& mesh, const FieldType& state,
                     const typename ModelType::Params& params,
                     const AmrConfig& cfg )
{
    constexpr std::size_t NSD = FieldType::num_space_dim;
    constexpr int ncons = ModelType::ncons();
    constexpr int nprim = ModelType::nprim();
    using PIdx = typename ModelType::PIdx;
    using RefineFlag = Cabana::Grid::RefineFlag;

    const auto& ggrid = *mesh.globalGrid();
    const int nlocal = ggrid.numLocalLeaves();
    const int max_lvl = ggrid.maxLevel();
    std::vector<RefineFlag> flags( nlocal, RefineFlag::Keep );
    if ( nlocal == 0 || max_lvl == 0 )
        return flags;

    auto dev_view = state.view();
    auto u =
        Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(), dev_view );

    const int ng = mesh.haloWidth();
    const auto& shape = ggrid.shape();
    const Scalar eps = cfg.lohner_eps;

    for ( int lid = 0; lid < nlocal; ++lid )
    {
        const auto& blk = ggrid.localLeaf( lid );
        Scalar max_chi = Scalar( 0.0 );

        if constexpr ( NSD == 3 )
        {
            auto evalPrim = [&]( const int i, const int j, const int k,
                                 Scalar& rho, Scalar& p )
            {
                Scalar C[ncons], P[nprim];
                for ( int m = 0; m < ncons; ++m )
                    C[m] = u( lid, i, j, k, m );
                ModelType::consToPrim( C, P, params );
                rho = P[PIdx::rho];
                p = P[PIdx::p];
            };

            for ( int k = ng; k < ng + shape.block_cells[2]; ++k )
                for ( int j = ng; j < ng + shape.block_cells[1]; ++j )
                    for ( int i = ng; i < ng + shape.block_cells[0]; ++i )
                    {
                        Scalar rho0 = 0.0, p0 = 0.0;
                        evalPrim( i, j, k, rho0, p0 );

                        if ( shape.refine_ratio[0] == 2 )
                        {
                            Scalar rhm, pm, rhp, pp;
                            evalPrim( i - 1, j, k, rhm, pm );
                            evalPrim( i + 1, j, k, rhp, pp );
                            max_chi =
                                std::max( max_chi, impl::lohner1D( rhm, rho0,
                                                                   rhp, eps ) );
                            max_chi = std::max(
                                max_chi, impl::lohner1D( pm, p0, pp, eps ) );
                        }
                        if ( shape.refine_ratio[1] == 2 )
                        {
                            Scalar rhm, pm, rhp, pp;
                            evalPrim( i, j - 1, k, rhm, pm );
                            evalPrim( i, j + 1, k, rhp, pp );
                            max_chi =
                                std::max( max_chi, impl::lohner1D( rhm, rho0,
                                                                   rhp, eps ) );
                            max_chi = std::max(
                                max_chi, impl::lohner1D( pm, p0, pp, eps ) );
                        }
                        if ( shape.refine_ratio[2] == 2 )
                        {
                            Scalar rhm, pm, rhp, pp;
                            evalPrim( i, j, k - 1, rhm, pm );
                            evalPrim( i, j, k + 1, rhp, pp );
                            max_chi =
                                std::max( max_chi, impl::lohner1D( rhm, rho0,
                                                                   rhp, eps ) );
                            max_chi = std::max(
                                max_chi, impl::lohner1D( pm, p0, pp, eps ) );
                        }
                    }
        }
        else
        {
            auto evalPrim =
                [&]( const int i, const int j, Scalar& rho, Scalar& p )
            {
                Scalar C[ncons], P[nprim];
                for ( int m = 0; m < ncons; ++m )
                    C[m] = u( lid, i, j, m );
                ModelType::consToPrim( C, P, params );
                rho = P[PIdx::rho];
                p = P[PIdx::p];
            };

            for ( int j = ng; j < ng + shape.block_cells[1]; ++j )
                for ( int i = ng; i < ng + shape.block_cells[0]; ++i )
                {
                    Scalar rho0 = 0.0, p0 = 0.0;
                    evalPrim( i, j, rho0, p0 );

                    if ( shape.refine_ratio[0] == 2 )
                    {
                        Scalar rhm, pm, rhp, pp;
                        evalPrim( i - 1, j, rhm, pm );
                        evalPrim( i + 1, j, rhp, pp );
                        max_chi = std::max(
                            max_chi, impl::lohner1D( rhm, rho0, rhp, eps ) );
                        max_chi = std::max( max_chi,
                                            impl::lohner1D( pm, p0, pp, eps ) );
                    }
                    if ( shape.refine_ratio[1] == 2 )
                    {
                        Scalar rhm, pm, rhp, pp;
                        evalPrim( i, j - 1, rhm, pm );
                        evalPrim( i, j + 1, rhp, pp );
                        max_chi = std::max(
                            max_chi, impl::lohner1D( rhm, rho0, rhp, eps ) );
                        max_chi = std::max( max_chi,
                                            impl::lohner1D( pm, p0, pp, eps ) );
                    }
                }
        }

        if ( max_chi > cfg.refine_threshold && blk.level < max_lvl )
            flags[lid] = RefineFlag::Refine;
        else if ( max_chi < cfg.derefine_threshold && blk.level > 0 )
            flags[lid] = RefineFlag::Derefine;
        else
            flags[lid] = RefineFlag::Keep;
    }

    return flags;
}

} // namespace amr
} // namespace heliosk

#endif // end HELIOSK_AMR_REFINEMENT_INDICATOR_HPP

#ifndef HELIOSK_AMR_REFINEMENT_INDICATOR_HPP
#define HELIOSK_AMR_REFINEMENT_INDICATOR_HPP

#include <Cabana_Grid.hpp>
#include <Kokkos_Core.hpp>

#include <algorithm>
#include <cstddef>
#include <vector>

#include "amr/amr_config.hpp"
#include "ibm/cut_cell_mesh.hpp"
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

//! Team-per-block device functor reducing Lohner indicator over owned cells.
template <class ModelType, class ExecutionSpace, class ViewType,
          class LevelsView, class FlagsView, class BlockClassView,
          class BlockToCutView, class AlphaView, std::size_t NSD>
struct LohnerBlockEvaluator
{
    static constexpr int ncons = ModelType::ncons();
    static constexpr int nprim = ModelType::nprim();
    using PIdx = typename ModelType::PIdx;
    using member_type =
        typename Kokkos::TeamPolicy<ExecutionSpace>::member_type;

    ViewType u;
    LevelsView levels;
    FlagsView flags;
    BlockClassView block_classes;
    BlockToCutView block_to_cut;
    AlphaView alpha;
    bool has_ibm = false;
    typename ModelType::Params params;
    int ng = 0;
    int max_lvl = 0;
    int bc[3] = { 1, 1, 1 };
    int rr[3] = { 1, 1, 1 };
    Scalar eps = Scalar( 0.0 );
    Scalar refine_thr = Scalar( 0.0 );
    Scalar derefine_thr = Scalar( 0.0 );

    KOKKOS_INLINE_FUNCTION void evalPrim( const int lid, const int i,
                                          const int j, const int k, Scalar& rho,
                                          Scalar& p ) const noexcept
    {
        Scalar C[ncons];
        Scalar P[nprim];
        if constexpr ( NSD == 3 )
        {
            for ( int m = 0; m < ncons; ++m )
                C[m] = u( lid, i, j, k, m );
        }
        else
        {
            (void)k;
            for ( int m = 0; m < ncons; ++m )
                C[m] = u( lid, i, j, m );
        }
        ModelType::consToPrim( C, P, params );
        rho = P[PIdx::rho];
        p = P[PIdx::p];
    }

    KOKKOS_INLINE_FUNCTION Scalar evalCellChi( const int lid,
                                               const int c ) const noexcept
    {
        const int nx = bc[0];
        const int ny = bc[1];
        const int i = ng + ( c % nx );
        const int rem = c / nx;
        const int j = ng + ( rem % ny );
        const int k = ( NSD == 3 ) ? ( ng + ( rem / ny ) ) : 0;

        if ( has_ibm )
        {
            const int cb = block_to_cut( lid );
            if ( cb >= 0 )
            {
                if constexpr ( NSD == 3 )
                {
                    if ( alpha( cb, i, j, k ) <= Scalar( 0.0 ) )
                        return Scalar( 0.0 );
                }
                else
                {
                    if ( alpha( cb, i, j ) <= Scalar( 0.0 ) )
                        return Scalar( 0.0 );
                }
            }
        }

        Scalar rho0 = Scalar( 0.0 );
        Scalar p0 = Scalar( 0.0 );
        evalPrim( lid, i, j, k, rho0, p0 );

        Scalar chi = Scalar( 0.0 );
        for ( int axis = 0; axis < static_cast<int>( NSD ); ++axis )
        {
            if ( rr[axis] != 2 )
                continue;
            const int di = ( axis == 0 ) ? 1 : 0;
            const int dj = ( axis == 1 ) ? 1 : 0;
            const int dk = ( NSD == 3 && axis == 2 ) ? 1 : 0;
            Scalar rhm = Scalar( 0.0 );
            Scalar pm = Scalar( 0.0 );
            Scalar rhp = Scalar( 0.0 );
            Scalar pp = Scalar( 0.0 );
            evalPrim( lid, i - di, j - dj, k - dk, rhm, pm );
            evalPrim( lid, i + di, j + dj, k + dk, rhp, pp );
            const Scalar cr = lohner1D( rhm, rho0, rhp, eps );
            const Scalar cp = lohner1D( pm, p0, pp, eps );
            if ( cr > chi )
                chi = cr;
            if ( cp > chi )
                chi = cp;
            if constexpr ( requires { ModelType::has_level_set; } )
            {
                Scalar center, minus, plus;
                if constexpr ( NSD == 3 )
                {
                    center = u( lid, i, j, k, ModelType::CIdx::alpha );
                    minus = u( lid, i - di, j - dj, k - dk,
                               ModelType::CIdx::alpha );
                    plus = u( lid, i + di, j + dj, k + dk,
                              ModelType::CIdx::alpha );
                }
                else
                {
                    center = u( lid, i, j, ModelType::CIdx::alpha );
                    minus = u( lid, i - di, j - dj, ModelType::CIdx::alpha );
                    plus = u( lid, i + di, j + dj, ModelType::CIdx::alpha );
                }
                const Scalar ca = lohner1D( minus, center, plus, eps );
                if ( ca > chi )
                    chi = ca;
            }
        }
        return chi;
    }

    struct CellChiReducer
    {
        const LohnerBlockEvaluator* eval = nullptr;
        int lid = 0;

        KOKKOS_INLINE_FUNCTION void operator()( const int c,
                                                Scalar& lmax ) const noexcept
        {
            const Scalar val = eval->evalCellChi( lid, c );
            if ( val > lmax )
                lmax = val;
        }
    };

    struct FlagWriter
    {
        const LohnerBlockEvaluator* eval = nullptr;
        int lid = 0;
        Scalar max_chi = Scalar( 0.0 );

        KOKKOS_INLINE_FUNCTION void operator()() const noexcept
        {
            const Scalar clamped =
                ( max_chi > Scalar( 0.0 ) ) ? max_chi : Scalar( 0.0 );
            const int lvl = eval->levels( lid );
            if ( clamped > eval->refine_thr && lvl < eval->max_lvl )
                eval->flags( lid ) =
                    static_cast<int>( Cabana::Grid::RefineFlag::Refine );
            else if ( clamped < eval->derefine_thr && lvl > 0 )
                eval->flags( lid ) =
                    static_cast<int>( Cabana::Grid::RefineFlag::Derefine );
            else
                eval->flags( lid ) =
                    static_cast<int>( Cabana::Grid::RefineFlag::Keep );
        }
    };

    struct PureSolidFlagWriter
    {
        const LohnerBlockEvaluator* eval = nullptr;
        int lid = 0;

        KOKKOS_INLINE_FUNCTION void operator()() const noexcept
        {
            eval->flags( lid ) =
                ( eval->levels( lid ) > 0 )
                    ? static_cast<int>( Cabana::Grid::RefineFlag::Derefine )
                    : static_cast<int>( Cabana::Grid::RefineFlag::Keep );
        }
    };

    KOKKOS_INLINE_FUNCTION void
    operator()( const member_type& team ) const noexcept
    {
        const int lid = team.league_rank();
        if ( has_ibm && block_classes( lid ) ==
                            static_cast<int>( ibm::BlockClass::PureSolid ) )
        {
            Kokkos::single( Kokkos::PerTeam( team ),
                            PureSolidFlagWriter{ this, lid } );
            return;
        }
        const int ncells =
            ( NSD == 3 ) ? ( bc[0] * bc[1] * bc[2] ) : ( bc[0] * bc[1] );
        Scalar max_chi = Scalar( 0.0 );
        Kokkos::parallel_reduce( Kokkos::TeamThreadRange( team, ncells ),
                                 CellChiReducer{ this, lid },
                                 Kokkos::Max<Scalar>( max_chi ) );
        Kokkos::single( Kokkos::PerTeam( team ),
                        FlagWriter{ this, lid, max_chi } );
    }
};

} // namespace impl

//---------------------------------------------------------------------------//
//! Physics positivity admissibility check for conservative state prolongation.
template <class ModelType>
    requires model::UsesEulerFlux<ModelType>::value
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
    if constexpr ( requires { ModelType::validComposition( U ); } )
        if ( !ModelType::validComposition( U ) )
            return false;
    if constexpr ( requires { ModelType::validPhaseStates( P ); } )
        if ( !ModelType::validPhaseStates( P ) )
            return false;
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
    requires model::UsesEulerFlux<ModelType>::value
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
    requires model::UsesEulerFlux<ModelType>::value
std::vector<Cabana::Grid::RefineFlag> evaluateLohnerFlags(
    const MeshType& mesh, const FieldType& state,
    const typename ModelType::Params& params, const AmrConfig& cfg,
    const ibm::CutCellMesh<Scalar, FieldType::num_space_dim,
                           typename FieldType::memory_space>* cut_mesh =
        nullptr )
{
    constexpr std::size_t NSD = FieldType::num_space_dim;
    using mem_space = typename FieldType::memory_space;
    using exec_space = typename FieldType::execution_space;
    using RefineFlag = Cabana::Grid::RefineFlag;

    const auto& ggrid = *mesh.globalGrid();
    const int nlocal = ggrid.numLocalLeaves();
    const int max_lvl = ggrid.maxLevel();
    std::vector<RefineFlag> flags( nlocal, RefineFlag::Keep );
    if ( nlocal == 0 || max_lvl == 0 )
        return flags;

    auto d_u = state.view();
    auto d_levels = mesh.template blockLevels<mem_space>();
    Kokkos::View<int*, mem_space> d_flags( "amr_lohner_flags", nlocal );

    const bool has_ibm = ( cut_mesh != nullptr && cut_mesh->isActive() );
    using cut_mesh_t = ibm::CutCellMesh<Scalar, NSD, mem_space>;
    using block_class_view_t = Kokkos::View<int*, mem_space>;
    using block_to_cut_view_t = Kokkos::View<int*, mem_space>;
    using alpha_view_t = typename cut_mesh_t::scalar_cell_view;

    const auto& shape = ggrid.shape();
    using evaluator_t =
        impl::LohnerBlockEvaluator<ModelType, exec_space, decltype( d_u ),
                                   decltype( d_levels ), decltype( d_flags ),
                                   block_class_view_t, block_to_cut_view_t,
                                   alpha_view_t, NSD>;
    evaluator_t evaluator;
    evaluator.u = d_u;
    evaluator.levels = d_levels;
    evaluator.flags = d_flags;
    if ( has_ibm )
    {
        evaluator.has_ibm = true;
        evaluator.block_classes = cut_mesh->blockClasses();
        evaluator.block_to_cut = cut_mesh->blockToCutIndex();
        if ( cut_mesh->numCutBlocks() > 0 )
            evaluator.alpha = cut_mesh->volumeFraction();
    }
    evaluator.params = params;
    evaluator.ng = mesh.haloWidth();
    evaluator.max_lvl = max_lvl;
    for ( std::size_t d = 0; d < NSD; ++d )
    {
        evaluator.bc[d] = shape.block_cells[d];
        evaluator.rr[d] = shape.refine_ratio[d];
    }
    evaluator.eps = cfg.lohner_eps;
    evaluator.refine_thr = cfg.refine_threshold;
    evaluator.derefine_thr = cfg.derefine_threshold;

    Kokkos::parallel_for(
        "amr_lohner_flags",
        Kokkos::TeamPolicy<exec_space>( nlocal, Kokkos::AUTO ), evaluator );

    auto h_flags =
        Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(), d_flags );
    for ( int lid = 0; lid < nlocal; ++lid )
        flags[lid] = static_cast<RefineFlag>( h_flags( lid ) );

    return flags;
}

/*! \brief Keep the liquid/gas interface and its geometry stencil at max level.
    Inspect the regularized indicator and two ghost layers for diffuse states;
    for sharp states inspect signed distance, all ghost layers and an 8h band.
    This protects neighboring stencil donors between regrids.
    The mixed band supplements Lohner's indicator, which can vanish at a
    locally linear alpha=1/2 crossing. Pure-phase regions remain adaptive.
*/
template <class ModelType, class MeshType, class FieldType>
void markMaterialInterface( const MeshType& mesh, const FieldType& state,
                            std::vector<Cabana::Grid::RefineFlag>& flags )
{
    constexpr auto NSD = FieldType::num_space_dim;
    using exec_space = typename FieldType::execution_space;
    using mem_space = typename FieldType::memory_space;
    const int count = mesh.numLocalBlocks();
    if ( mesh.maxLevel() == 0 || count == 0 )
        return;
    const auto u = state.view();
    const auto shape = mesh.blockCells();
    const int ng = mesh.haloWidth();
    constexpr bool sharp = requires { ModelType::has_sharp_interface; };
    const int reach = sharp ? ng : ( ng < 2 ? ng : 2 );
    const auto spacing = mesh.template blockCellSizes<mem_space>();
    Kokkos::View<int*, mem_space> band( "material_interface_band", count );
    Kokkos::parallel_for(
        "mark_material_interface", Kokkos::RangePolicy<exec_space>( 0, count ),
        KOKKOS_LAMBDA( int b ) {
            Scalar low = sharp ? 1.0e100 : 1.0, high = sharp ? -1.0e100 : 0.0;
            for ( int i = ng - reach; i < ng + shape[0] + reach; ++i )
                for ( int j = ng - reach; j < ng + shape[1] + reach; ++j )
                    for ( int k = NSD == 3 ? ng - reach : 0;
                          k < ( NSD == 3 ? ng + shape[NSD - 1] + reach : 1 );
                          ++k )
                    {
                        Scalar alpha;
                        constexpr int component = []
                        {
                            if constexpr ( sharp )
                                return ModelType::CIdx::phi;
                            else
                                return ModelType::CIdx::alpha;
                        }();
                        if constexpr ( NSD == 3 )
                            alpha = u( b, i, j, k, component );
                        else
                            alpha = u( b, i, j, component );
                        low = Kokkos::fmin( low, alpha );
                        high = Kokkos::fmax( high, alpha );
                    }
            if constexpr ( sharp )
            {
                Scalar h = spacing( b, 0 );
                for ( int d = 1; d < static_cast<int>( NSD ); ++d )
                    h = Kokkos::fmax( h, spacing( b, d ) );
                // Keep reinitialization (6h), curvature and ghost-fluid
                // donors on the finest level, with a further 2h margin.
                const Scalar distance =
                    Kokkos::fmin( Kokkos::abs( low ), Kokkos::abs( high ) );
                const bool crossing = low <= 0.0 && high >= 0.0;
                // A wider keep band prevents siblings from coarsening only
                // to be flagged again by their parent's wider 8h stencil.
                band( b ) = crossing || distance <= 8.0 * h
                                ? 2
                                : ( distance <= ( 16.0 + reach ) * h ? 1 : 0 );
            }
            else
                band( b ) = low < 0.95 && high > 0.05;
        } );
    const auto host =
        Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(), band );
    for ( int b = 0; b < count; ++b )
        if ( host( b ) && ( !sharp || host( b ) == 2 ) )
            flags[b] = mesh.globalGrid()->localLeaf( b ).level < mesh.maxLevel()
                           ? Cabana::Grid::RefineFlag::Refine
                           : Cabana::Grid::RefineFlag::Keep;
        else if ( sharp && host( b ) == 1 &&
                  flags[b] == Cabana::Grid::RefineFlag::Derefine )
            flags[b] = Cabana::Grid::RefineFlag::Keep;
}

} // namespace amr
} // namespace heliosk

#endif // end HELIOSK_AMR_REFINEMENT_INDICATOR_HPP

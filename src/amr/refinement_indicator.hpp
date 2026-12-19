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
#ifndef HELIOSK_AMR_REFINEMENT_INDICATOR_HPP
#define HELIOSK_AMR_REFINEMENT_INDICATOR_HPP

#include <Cabana_Grid.hpp>
#include <Kokkos_Core.hpp>

#include <algorithm>
#include <cstddef>
#include <vector>

#include "amr/amr_config.hpp"
#include "hydro/positivity.hpp"
#include "ibm/cut_cell_mesh.hpp"
#include "math/precision.hpp"
#include "mesh/field.hpp"
#include "model/euler_model.hpp"

namespace heliosk
{
namespace amr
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
struct LohnerIndicator
{
    static constexpr int ncons = ModelType::ncons();
    static constexpr int nprim = ModelType::nprim();
    using PrimitiveIndex = typename ModelType::PrimitiveIndex;
    using BlockTeam = typename Kokkos::TeamPolicy<ExecutionSpace>::member_type;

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

    KOKKOS_INLINE_FUNCTION void densityAndPressure( const int lid, const int i,
                                                    const int j, const int k,
                                                    Scalar& rho,
                                                    Scalar& p ) const noexcept
    {
        Scalar C[ncons];
        Scalar P[nprim];
        for ( int m = 0; m < ncons; ++m )
            C[m] = mesh::component( u, lid, i, j, k, m );
        ModelType::consToPrim( C, P, params );
        rho = P[PrimitiveIndex::rho];
        p = P[PrimitiveIndex::p];
    }

    KOKKOS_INLINE_FUNCTION Scalar cellIndicator( const int lid,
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
        densityAndPressure( lid, i, j, k, rho0, p0 );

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
            densityAndPressure( lid, i - di, j - dj, k - dk, rhm, pm );
            densityAndPressure( lid, i + di, j + dj, k + dk, rhp, pp );
            const Scalar cr = lohner1D( rhm, rho0, rhp, eps );
            const Scalar cp = lohner1D( pm, p0, pp, eps );
            if ( cr > chi )
                chi = cr;
            if ( cp > chi )
                chi = cp;
            if constexpr ( model::ConservativeLevelSet<ModelType> )
            {
                constexpr int alpha_index = ModelType::ConservedIndex::alpha;
                const Scalar ca =
                    lohner1D( mesh::component( u, lid, i - di, j - dj, k - dk,
                                               alpha_index ),
                              mesh::component( u, lid, i, j, k, alpha_index ),
                              mesh::component( u, lid, i + di, j + dj, k + dk,
                                               alpha_index ),
                              eps );
                if ( ca > chi )
                    chi = ca;
            }
        }
        return chi;
    }

    KOKKOS_INLINE_FUNCTION void
    operator()( const BlockTeam& team ) const noexcept
    {
        using Flag = Cabana::Grid::RefineFlag;
        const int lid = team.league_rank();
        const bool solid =
            has_ibm && block_classes( lid ) ==
                           static_cast<int>( ibm::BlockClass::PureSolid );
        Scalar maximum = 0;
        if ( !solid )
        {
            const int cells = bc[0] * bc[1] * bc[2];
            Kokkos::parallel_reduce(
                Kokkos::TeamThreadRange( team, cells ),
                [&]( const int cell, Scalar& largest )
                {
                    const Scalar chi = cellIndicator( lid, cell );
                    if ( chi > largest )
                        largest = chi;
                },
                Kokkos::Max<Scalar>( maximum ) );
        }
        Kokkos::single( Kokkos::PerTeam( team ),
                        [&]
                        {
                            const int level = levels( lid );
                            const Scalar chi = maximum > 0 ? maximum : 0;
                            Flag flag = Flag::Keep;
                            if ( !solid && chi > refine_thr && level < max_lvl )
                                flag = Flag::Refine;
                            else if ( ( solid || chi < derefine_thr ) &&
                                      level > 0 )
                                flag = Flag::Derefine;
                            flags( lid ) = static_cast<int>( flag );
                        } );
    }
};

//---------------------------------------------------------------------------//
using hydro::isAdmissibleState;

//---------------------------------------------------------------------------//
/*!
  \brief Device-copyable admissibility predicate for halo prolongation.
  Holds the model params by value so device kernels can invoke it; the
  halo pack functors capture the predicate by value.
*/
template <class ModelType>
    requires model::EulerFluxModel<ModelType>
struct AdmissibleProlongation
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
    requires model::EulerFluxModel<ModelType>
std::vector<Cabana::Grid::RefineFlag> evaluateLohnerFlags(
    const MeshType& mesh, const FieldType& state,
    const typename ModelType::Params& params, const AmrConfig& cfg,
    const ibm::CutCellMesh<Scalar, FieldType::num_space_dim,
                           typename FieldType::FieldMemory>* cut_mesh =
        nullptr )
{
    constexpr std::size_t NSD = FieldType::num_space_dim;
    using FieldMemory = typename FieldType::FieldMemory;
    using ExecutionSpace = typename FieldType::ExecutionSpace;
    using RefineFlag = Cabana::Grid::RefineFlag;

    const auto& ggrid = *mesh.globalGrid();
    const int nlocal = ggrid.numLocalLeaves();
    const int max_lvl = ggrid.maxLevel();
    std::vector<RefineFlag> flags( nlocal, RefineFlag::Keep );
    if ( nlocal == 0 || max_lvl == 0 )
        return flags;

    auto d_u = state.view();
    auto d_levels = mesh.template blockLevels<FieldMemory>();
    Kokkos::View<int*, FieldMemory> d_flags( "amr_lohner_flags", nlocal );

    const bool has_ibm = ( cut_mesh != nullptr && cut_mesh->isActive() );
    using CutCells = ibm::CutCellMesh<Scalar, NSD, FieldMemory>;
    using BlockClasses = Kokkos::View<int*, FieldMemory>;
    using CutBlockIndices = Kokkos::View<int*, FieldMemory>;
    using FluidFractions = typename CutCells::CellScalars;

    const auto& shape = ggrid.shape();
    using BlockIndicator =
        LohnerIndicator<ModelType, ExecutionSpace, decltype( d_u ),
                        decltype( d_levels ), decltype( d_flags ), BlockClasses,
                        CutBlockIndices, FluidFractions, NSD>;
    BlockIndicator evaluator;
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
        Kokkos::TeamPolicy<ExecutionSpace>( nlocal, Kokkos::AUTO ), evaluator );

    auto h_flags =
        Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(), d_flags );
    for ( int lid = 0; lid < nlocal; ++lid )
        flags[lid] = static_cast<RefineFlag>( h_flags( lid ) );

    return flags;
}

/*! \brief Keep the liquid/gas interface and its geometry stencil at max level.
    Inspect the regularized indicator over the full reconstruction halo;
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
    using ExecutionSpace = typename FieldType::ExecutionSpace;
    using FieldMemory = typename FieldType::FieldMemory;
    const int count = mesh.numLocalBlocks();
    if ( mesh.maxLevel() == 0 || count == 0 )
        return;
    const auto u = state.view();
    const auto shape = mesh.blockCells();
    const int ng = mesh.haloWidth();
    constexpr bool sharp = model::SharpInterface<ModelType>;
    constexpr int component = []
    {
        if constexpr ( model::SharpInterface<ModelType> )
            return ModelType::ConservedIndex::phi;
        else
            return ModelType::ConservedIndex::alpha;
    }();
    const int nx = shape[0] + 2 * ng, ny = shape[1] + 2 * ng;
    const int nz = NSD == 3 ? shape[NSD - 1] + 2 * ng : 1;
    const auto spacing = mesh.template blockCellSizes<FieldMemory>();
    Kokkos::View<int*, FieldMemory> band( "material_interface_band", count );
    Kokkos::parallel_for(
        "mark_material_interface",
        Kokkos::RangePolicy<ExecutionSpace>( 0, count ),
        KOKKOS_LAMBDA( int b ) {
            Scalar low = sharp ? 1.0e100 : 1.0, high = sharp ? -1.0e100 : 0.0;
            for ( int i = 0; i < nx; ++i )
                for ( int j = 0; j < ny; ++j )
                    for ( int k = 0; k < nz; ++k )
                    {
                        const Scalar alpha =
                            mesh::component( u, b, i, j, k, component );
                        low = Kokkos::fmin( low, alpha );
                        high = Kokkos::fmax( high, alpha );
                    }
            if ( sharp )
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
                                : ( distance <= ( 16.0 + ng ) * h ? 1 : 0 );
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

//---------------------------------------------------------------------------//
/*! \file conservative_level_set.hpp
    \brief Conservative Level Set fluxes and planar capillary coupling.

    alpha=1 denotes liquid, alpha=0 gas and alpha=1/2 the material interface.
    The regularization flux is shared by alpha, both material masses, momentum
    and energy. It preserves an isobaric translating contact algebraically.
    A local Lax-Friedrichs term stabilizes the nonlinear compression flux.
    Optional constant surface tension adds matched face-pressure corrections,
    a CSF momentum source and its mechanical work in Cartesian 2D.
*/
#ifndef HELIOSK_MULTIPHASE_CONSERVATIVE_LEVEL_SET_HPP
#define HELIOSK_MULTIPHASE_CONSERVATIVE_LEVEL_SET_HPP

#include <Cabana_Grid.hpp>
#include <stdexcept>

#include "hydro/acoustics/adiabatic.hpp"
#include "hydro/positivity.hpp"
#include "hydro/reconstruction/weno1.hpp"
#include "hydro/riemann/hllc.hpp"
#include "hydro/riemann/wave_speed/roe_average.hpp"
#include "mesh/field.hpp"
#include "model/two_phase_model.hpp"

namespace heliosk
{
namespace multiphase
{

//! A logistic profile of signed distance is the conservative Level Set.
KOKKOS_INLINE_FUNCTION Scalar liquidIndicator( Scalar distance, Scalar width )
{
    return 0.5 * ( 1.0 - Kokkos::tanh( distance / ( 2.0 * width ) ) );
}

//! Recover a distance-like geometry field without modifying the indicator.
//! Clamping here only regularizes the logarithm in pure-phase cells.
KOKKOS_INLINE_FUNCTION Scalar levelSetDistance( Scalar alpha, Scalar width )
{
    const Scalar bounded =
        Kokkos::fmin( 1.0 - 1.0e-12, Kokkos::fmax( 1.0e-12, alpha ) );
    return width * ( Kokkos::log1p( -bounded ) - Kokkos::log( bounded ) );
}

/*! \brief Outward-positive interface curvature from the logit distance field.
    The parallel-level correction kappa/(1-phi*kappa) maps local planar
    curvature to phi=0, as in ALPACA's ComputeInterfaceCurvature. A circle
    has interface curvature 1/R. Curvature is limited to the grid scale.
    This compact Hessian stencil requires one ghost layer at a cell;
    adjacent face/cell force evaluations require two layers.
*/
template <class View>
KOKKOS_INLINE_FUNCTION Scalar curvature2D( const View& state, int b, int i,
                                           int j, Scalar dx, Scalar dy,
                                           Scalar width, Scalar radius = 0 )
{
    using M = model::TwoPhaseModel;
    // The logit distance is constant where the whole stencil is clamped to
    // the same pure phase. Avoid nine logarithms in these bulk cells; the
    // unshortened stencil also returns exactly zero there.
    const Scalar center =
        mesh::component( state, b, i, j, 0, M::ConservedIndex::alpha );
    if ( center <= 1.0e-12 || center >= 1.0 - 1.0e-12 )
    {
        bool pure = true;
        for ( int x = -1; x <= 1; ++x )
            for ( int y = -1; y <= 1; ++y )
            {
                const Scalar alpha = mesh::component(
                    state, b, i + x, j + y, 0, M::ConservedIndex::alpha );
                pure = pure && ( center <= 1.0e-12 ? alpha <= 1.0e-12
                                                   : alpha >= 1.0 - 1.0e-12 );
            }
        if ( pure )
            return 0.0;
    }
    Scalar phi[3][3];
    for ( int x = 0; x < 3; ++x )
        for ( int y = 0; y < 3; ++y )
            phi[x][y] = levelSetDistance(
                mesh::component( state, b, i + x - 1, j + y - 1, 0,
                                 M::ConservedIndex::alpha ),
                width );
    const Scalar gx = ( phi[2][1] - phi[0][1] ) / ( 2.0 * dx );
    const Scalar gy = ( phi[1][2] - phi[1][0] ) / ( 2.0 * dy );
    const Scalar norm2 = gx * gx + gy * gy;
    if ( norm2 <= 1.0e-24 )
        return 0.0;
    const Scalar hxx =
        ( phi[2][1] - 2.0 * phi[1][1] + phi[0][1] ) / ( dx * dx );
    const Scalar hyy =
        ( phi[1][2] - 2.0 * phi[1][1] + phi[1][0] ) / ( dy * dy );
    const Scalar hxy =
        ( phi[2][2] - phi[2][0] - phi[0][2] + phi[0][0] ) / ( 4.0 * dx * dy );
    const Scalar local_curvature =
        ( hxx * gy * gy - 2.0 * hxy * gx * gy + hyy * gx * gx ) /
        ( norm2 * Kokkos::sqrt( norm2 ) );
    const Scalar denominator = 1.0 - phi[1][1] * local_curvature;
    // The logit is only distance-like after transport. Retain the bounded
    // local value if the parallel-level correction becomes singular.
    Scalar curvature =
        denominator > 1.0e-12 ? local_curvature / denominator : local_curvature;
    if ( radius != 0 )
    {
        // The parallel-surface correction acts on each principal curvature.
        const Scalar hoop = gy / ( Kokkos::sqrt( norm2 ) * radius );
        const Scalar scale = 1 - phi[1][1] * hoop;
        curvature += scale > 1.0e-12 ? hoop / scale : hoop;
    }
    const Scalar limit = 1.0 / Kokkos::fmin( dx, dy );
    return Kokkos::fmin( limit, Kokkos::fmax( -limit, curvature ) );
}

//! Matched face-pressure reconstruction for the capillary pressure jump.
//! Constant-curvature p=p_gas+sigma*kappa*alpha gives equal face pressures.
//! If either shifted state is inadmissible for its material, retain the
//! original admissible HLLC states; the physical capillary force is still
//! applied.
KOKKOS_INLINE_FUNCTION bool
reconstructCapillaryPressure( Scalar* left, Scalar* right, Scalar pressure_jump,
                              const model::TwoPhaseModel::Params& params )
{
    using M = model::TwoPhaseModel;
    const Scalar pl = left[M::PrimitiveIndex::p] + 0.5 * pressure_jump;
    const Scalar pr = right[M::PrimitiveIndex::p] - 0.5 * pressure_jump;
    if ( M::EOSType::admissiblePressure( left[M::PrimitiveIndex::alpha], pl,
                                         params, hydro::pressure_min ) &&
         M::EOSType::admissiblePressure( right[M::PrimitiveIndex::alpha], pr,
                                         params, hydro::pressure_min ) )
    {
        left[M::PrimitiveIndex::p] = pl;
        right[M::PrimitiveIndex::p] = pr;
        return true;
    }
    return false;
}

//! CSF force sigma*kappa*grad(alpha), using the same face curvature and
//! indicator jumps as the capillary pressure reconstruction above.
template <class View>
KOKKOS_INLINE_FUNCTION Kokkos::Array<Scalar, 2>
capillaryForce2D( const View& state, int b, int i, int j, Scalar dx, Scalar dy,
                  const model::TwoPhaseModel::Params& params )
{
    using M = model::TwoPhaseModel;
    const Scalar center =
        mesh::component( state, b, i, j, 0, M::ConservedIndex::alpha );
    const Scalar curvature =
        curvature2D( state, b, i, j, dx, dy, params.interface_width );
    Kokkos::Array<Scalar, 2> force{};
    const Scalar spacing[2] = { dx, dy };
    for ( int d = 0; d < 2; ++d )
    {
        const int di = d == 0 ? 1 : 0, dj = d == 1 ? 1 : 0;
        const Scalar minus = mesh::component( state, b, i - di, j - dj, 0,
                                              M::ConservedIndex::alpha );
        const Scalar plus = mesh::component( state, b, i + di, j + dj, 0,
                                             M::ConservedIndex::alpha );
        const Scalar km =
            0.5 * ( curvature + curvature2D( state, b, i - di, j - dj, dx, dy,
                                             params.interface_width ) );
        const Scalar kp =
            0.5 * ( curvature + curvature2D( state, b, i + di, j + dj, dx, dy,
                                             params.interface_width ) );
        force[d] = 0.5 * params.surface_tension *
                   ( kp * ( plus - center ) + km * ( center - minus ) ) /
                   spacing[d];
    }
    return force;
}

KOKKOS_INLINE_FUNCTION Scalar
regularizationFlux( Scalar left, Scalar right, Scalar normal, Scalar dx,
                    const model::TwoPhaseModel::Params& params )
{
    return params.compression_speed *
           ( params.interface_width * ( right - left ) / dx -
             0.5 * normal *
                 ( left * ( 1.0 - left ) + right * ( 1.0 - right ) ) +
             0.5 * Kokkos::abs( normal ) * ( right - left ) );
}

//! Add the same interface flux to all extensive quantities, without changing
//! a cell's energy independently of its conservative face exchanges.
KOKKOS_INLINE_FUNCTION void
addRegularization( const Scalar* left, const Scalar* right, Scalar j,
                   const model::TwoPhaseModel::Params& params, Scalar* flux )
{
    using M = model::TwoPhaseModel;
    const Scalar al = left[M::PrimitiveIndex::alpha],
                 ar = right[M::PrimitiveIndex::alpha];
    const Scalar ml = left[M::PrimitiveIndex::rho] *
                      left[M::PrimitiveIndex::liquid_mass_fraction];
    const Scalar mr = right[M::PrimitiveIndex::rho] *
                      right[M::PrimitiveIndex::liquid_mass_fraction];
    const Scalar liquid_density =
        al + ar > 0.0 ? ( ml + mr ) / ( al + ar ) : 0.0;
    const Scalar gas_density =
        2.0 - al - ar > 0.0 ? ( left[M::PrimitiveIndex::rho] +
                                right[M::PrimitiveIndex::rho] - ml - mr ) /
                                  ( 2.0 - al - ar )
                            : 0.0;
    const Scalar mass_flux = ( liquid_density - gas_density ) * j;
    flux[M::ConservedIndex::rho] -= mass_flux;
    flux[M::ConservedIndex::liquid_mass] -= liquid_density * j;
    flux[M::ConservedIndex::alpha] -= j;
    Scalar kinetic = 0.0;
    for ( std::size_t d = 0; d < Dim; ++d )
    {
        const Scalar velocity = 0.5 * ( left[M::PrimitiveIndex::u + d] +
                                        right[M::PrimitiveIndex::u + d] );
        flux[M::ConservedIndex::rhou + d] -= velocity * mass_flux;
        kinetic += 0.5 * velocity * velocity;
    }
    const Scalar pressure =
        0.5 * ( left[M::PrimitiveIndex::p] + right[M::PrimitiveIndex::p] );
    const Scalar liquid_internal =
        ( pressure + params.liquid.gamma * params.liquid.pressure_offset ) /
        ( params.liquid.gamma - 1.0 );
    const Scalar gas_internal =
        ( pressure + params.gas.gamma * params.gas.pressure_offset ) /
        ( params.gas.gamma - 1.0 );
    flux[M::ConservedIndex::E] -=
        j * ( liquid_internal - gas_internal ) + kinetic * mass_flux;
}

//! Enclose both frozen-indicator and equilibrium acoustic waves.
struct FrozenAcoustics
{
    KOKKOS_INLINE_FUNCTION static Scalar
    evaluate( const Scalar* p, const model::TwoPhaseModel::Params& params )
    {
        return Kokkos::sqrt( Kokkos::fmax(
            model::TwoPhaseModel::frozenSoundSpeedSquared( p, params ),
            model::TwoPhaseModel::soundSpeedSquared( p, params ) ) );
    }
};

//! Return the number of sides contracted towards their own cell. All
//! primitive components on a side share one admissibility coefficient.
template <class Reconstruction>
KOKKOS_INLINE_FUNCTION int reconstructFace(
    const Scalar ( &primitive )[2 * Reconstruction::requiredNumGhost()]
                               [model::TwoPhaseModel::nprim()],
    Scalar* left, Scalar* right, const model::TwoPhaseModel::Params& params )
{
    using M = model::TwoPhaseModel;
    constexpr int g = Reconstruction::requiredNumGhost();
    hydro::reconstructPrimitives<Reconstruction>( primitive, left, right );
    const Scalar theta_l =
        hydro::limitFaceState<M>( primitive[g - 1], left, params );
    const Scalar theta_r =
        hydro::limitFaceState<M>( primitive[g], right, params );
    return ( theta_l < 1 ) + ( theta_r < 1 );
}

//! Device functor kept outside member functions and extended lambdas.
template <int Dir, class Reconstruction, class StateView, class FaceView,
          class SpacingView, class Counts>
struct LevelSetFace
{
    StateView state;
    FaceView face;
    SpacingView dx;
    model::TwoPhaseModel::Params params;
    Counts counts;
    Kokkos::View<const int*, typename StateView::memory_space> radial;

    KOKKOS_INLINE_FUNCTION void evaluate( int b, int i, int j, int k ) const
    {
        using M = model::TwoPhaseModel;
        int l[3] = { i, j, k }, r[3] = { i, j, k };
        --l[Dir];
        using P = M::PrimitiveIndex;
        constexpr int g = Reconstruction::requiredNumGhost();
        Scalar primitive[2 * g][M::nprim()];
        for ( int s = 0; s < 2 * g; ++s )
        {
            Scalar u[M::ncons()];
            for ( int c = 0; c < M::ncons(); ++c )
                u[c] = mesh::component( state, b, i + ( Dir == 0 ? s - g : 0 ),
                                        j + ( Dir == 1 ? s - g : 0 ),
                                        k + ( Dir == 2 ? s - g : 0 ), c );
            M::consToPrim( u, primitive[s], params );
        }
        auto& cl = primitive[g - 1];
        auto& cr = primitive[g];
        const Scalar pressure_l = cl[P::p], pressure_r = cr[P::p];
        const Scalar alpha_mid = 0.5 * ( cl[P::alpha] + cr[P::alpha] );
        Scalar tension_curvature = 0.0;
        if constexpr ( Dim == 2 )
        {
            if ( params.surface_tension > 0.0 )
            {
                const Scalar rl =
                    radial.data() ? ( radial( b ) + l[1] + 0.5 ) * dx( b, 1 )
                                  : 0;
                const Scalar rr =
                    radial.data() ? ( radial( b ) + r[1] + 0.5 ) * dx( b, 1 )
                                  : 0;
                const Scalar curvature =
                    0.5 *
                    ( curvature2D( state, b, l[0], l[1], dx( b, 0 ), dx( b, 1 ),
                                   params.interface_width, rl ) +
                      curvature2D( state, b, r[0], r[1], dx( b, 0 ), dx( b, 1 ),
                                   params.interface_width, rr ) );
                tension_curvature = params.surface_tension * curvature;
                // Reconstruct the pressure perturbation about a common
                // face Laplace pressure. The same mean alpha enters CSF.
                const Scalar jump =
                    tension_curvature * ( cr[P::alpha] - cl[P::alpha] );
                if ( reconstructCapillaryPressure( cl, cr, jump, params ) )
                    for ( int s = 0; s < 2 * g; ++s )
                        if ( s != g - 1 && s != g )
                            primitive[s][P::p] +=
                                tension_curvature *
                                ( alpha_mid - primitive[s][P::alpha] );
            }
        }
        Scalar pl[M::nprim()], pr[M::nprim()];
        if ( reconstructFace<Reconstruction>( primitive, pl, pr, params ) &&
             counts.data() )
            Kokkos::atomic_add( &counts( 0 ), 1ULL );
        // Regularization uses the original cell jump, not the difference
        // between the reconstructed traces of a smooth interface.
        cl[P::p] = pressure_l;
        cr[P::p] = pressure_r;
        using Wave = riemann::RoeAverage<M, FrozenAcoustics>;
        Scalar flux[M::ncons()], velocity;
        riemann::HLLC<M, Wave>::solve( params, pl, pr, Dir, flux, velocity );
        // Integrate the nonconservative volume equation through the acoustic
        // wave as well as across the contact. For K=0 the star indicator is
        // unchanged; alpha+K -> 0 recovers the conservative HLLC mass scaling.
        const bool left = velocity >= 0.0;
        const Scalar* upwind = left ? pl : pr;
        Scalar alpha_face = upwind[M::PrimitiveIndex::alpha];
        if ( params.compressible_volume_fraction )
        {
            Scalar sl, sr;
            Wave::estimate( pl, pr, Dir, sl, sr, params );
            if ( sl < 0.0 && sr > 0.0 )
            {
                const Scalar k = M::volumeDilatationCoefficient(
                                     alpha_face, upwind[P::p], params ) -
                                 alpha_face;
                const Scalar wave = left ? sl : sr;
                alpha_face -=
                    k * ( velocity - upwind[M::PrimitiveIndex::u + Dir] ) /
                    ( wave - velocity );
            }
        }
        flux[M::ConservedIndex::alpha] = velocity * alpha_face;
        Scalar gradient[Dim], norm2 = 0.0;
        for ( std::size_t d = 0; d < Dim; ++d )
        {
            if ( d == Dir )
                gradient[d] = ( cr[P::alpha] - cl[P::alpha] ) / dx( b, d );
            else
            {
                int lp[3] = { l[0], l[1], l[2] }, lm[3] = { l[0], l[1], l[2] };
                int rp[3] = { r[0], r[1], r[2] }, rm[3] = { r[0], r[1], r[2] };
                ++lp[d];
                --lm[d];
                ++rp[d];
                --rm[d];
                gradient[d] = ( mesh::component( state, b, lp[0], lp[1], lp[2],
                                                 M::ConservedIndex::alpha ) -
                                mesh::component( state, b, lm[0], lm[1], lm[2],
                                                 M::ConservedIndex::alpha ) +
                                mesh::component( state, b, rp[0], rp[1], rp[2],
                                                 M::ConservedIndex::alpha ) -
                                mesh::component( state, b, rm[0], rm[1], rm[2],
                                                 M::ConservedIndex::alpha ) ) /
                              ( 4.0 * dx( b, d ) );
            }
            norm2 += gradient[d] * gradient[d];
        }
        const Scalar normal =
            norm2 > 0.0 ? gradient[Dir] / Kokkos::sqrt( norm2 ) : 0.0;
        const Scalar regularization = regularizationFlux(
            cl[P::alpha], cr[P::alpha], normal, dx( b, Dir ), params );
        addRegularization( cl, cr, regularization, params, flux );
        for ( int c = 0; c < M::ncons(); ++c )
            mesh::component( face, b, i, j, k, c ) = flux[c];
        mesh::component( face, b, i, j, k, M::ncons() ) = velocity;
        // These face quantities undergo the same area restriction as the
        // momentum flux before constructing the CSF force on either level.
        mesh::component( face, b, i, j, k, M::ncons() + 1 ) =
            tension_curvature * alpha_mid;
        mesh::component( face, b, i, j, k, M::ncons() + 2 ) = tension_curvature;
    }

    KOKKOS_INLINE_FUNCTION void operator()( int b, int i, int j ) const
    {
        evaluate( b, i, j, 0 );
    }
    KOKKOS_INLINE_FUNCTION void operator()( int b, int i, int j, int k ) const
    {
        evaluate( b, i, j, k );
    }
};

template <int Dir, class Reconstruction = hydro::Weno1, class Field, class Face,
          class Mesh>
void computeLevelSetFlux(
    const Field& state, Face& face, const Mesh& mesh,
    const model::TwoPhaseModel::Params& params,
    Kokkos::View<unsigned long long*, typename Field::FieldMemory> counts = {},
    const typename Field::ExecutionSpace& exec = {} )
{
    if ( mesh.haloWidth() < Reconstruction::requiredNumGhost() ||
         ( params.surface_tension > 0 && mesh.haloWidth() < 2 ) )
        throw std::invalid_argument(
            "Insufficient halo for two-phase face reconstruction" );
    const auto owned = mesh.localGrid()->indexSpace(
        Cabana::Grid::Own(), Cabana::Grid::Face<Dir>(), Cabana::Grid::Local() );
    if ( owned.size() == 0 )
        return;
    const auto dx = mesh.template blockCellSizes<typename Field::FieldMemory>();
    using Policy = Kokkos::MDRangePolicy<
        typename Field::ExecutionSpace, Kokkos::Rank<Dim + 1>,
        Kokkos::IndexType<long>,
        Kokkos::Experimental::WorkItemProperty::HintLightWeight_t>;
    Kokkos::parallel_for(
        "level_set_face", Policy( exec, owned.min(), owned.max() ),
        LevelSetFace<Dir, Reconstruction, typename Field::FieldValues,
                     typename Face::FieldValues, decltype( dx ),
                     decltype( counts )>{ state.view(), face.view(), dx, params,
                                          counts, mesh.radialIndices() } );
}

//! Discrete planar surface force from synchronized face quantities.
template <class CellView, class FaceView, class Spacing>
struct CapillaryForce
{
    CellView u, r;
    FaceView fx, fy;
    Spacing inv_dx;
    Kokkos::View<const int*, typename CellView::memory_space> radial;

    KOKKOS_INLINE_FUNCTION void operator()( int b, int i, int j ) const
    {
        using M = model::TwoPhaseModel;
        constexpr int capillary_pressure = M::ncons() + 1;
        constexpr int tension_curvature = M::ncons() + 2;
        const Scalar alpha = u( b, i, j, M::ConservedIndex::alpha );
        // div(sigma*kappa*alpha_face) - alpha*div(sigma*kappa).
        // Constant-curvature Laplace pressure cancels the matching
        // synchronized hydrodynamic pressure gradient, including at
        // coarse/fine faces. Variable curvature retains
        // kappa*grad(alpha).
        Scalar force[2] = { ( fx( b, i + 1, j, capillary_pressure ) -
                              fx( b, i, j, capillary_pressure ) -
                              alpha * ( fx( b, i + 1, j, tension_curvature ) -
                                        fx( b, i, j, tension_curvature ) ) ) *
                                inv_dx( b, 0 ),
                            ( fy( b, i, j + 1, capillary_pressure ) -
                              fy( b, i, j, capillary_pressure ) -
                              alpha * ( fy( b, i, j + 1, tension_curvature ) -
                                        fy( b, i, j, tension_curvature ) ) ) *
                                inv_dx( b, 1 ) };
        if ( radial.data() )
        {
            const Scalar inv_r = inv_dx( b, 1 ) / ( radial( b ) + j + 0.5 );
            force[1] += 0.5 * inv_r *
                        ( fy( b, i, j + 1, capillary_pressure ) +
                          fy( b, i, j, capillary_pressure ) -
                          alpha * ( fy( b, i, j + 1, tension_curvature ) +
                                    fy( b, i, j, tension_curvature ) ) );
        }
        const Scalar rho =
            mesh::component( u, b, i, j, 0, M::ConservedIndex::rho );
        Scalar work = 0.0;
        for ( int d = 0; d < 2; ++d )
        {
            mesh::component( r, b, i, j, 0, M::ConservedIndex::rhou + d ) +=
                force[d];
            work +=
                mesh::component( u, b, i, j, 0, M::ConservedIndex::rhou + d ) /
                rho * force[d];
        }
        mesh::component( r, b, i, j, 0, M::ConservedIndex::E ) += work;
    }
};

/*! \brief Add planar surface-tension momentum and mechanical work sources.
    Fluid total energy receives u dot f_sigma. Interfacial free energy is not
    an independently evolved conservative component of the present model.
*/
template <class Field, class FaceFlux, class Mesh>
void addSurfaceTensionRhs( const Field& state, Field& rhs,
                           const FaceFlux& face_flux, const Mesh& mesh,
                           const model::TwoPhaseModel::Params& params,
                           const typename Field::ExecutionSpace& exec = {} )
{
    if constexpr ( Field::num_space_dim == 2 )
    {
        if ( params.surface_tension == 0.0 )
            return;
        const auto owned = mesh.localGrid()->indexSpace(
            Cabana::Grid::Own(), Cabana::Grid::Cell(), Cabana::Grid::Local() );
        if ( owned.size() == 0 )
            return;
        const auto inv_dx =
            mesh.template blockInvCellSizes<typename Field::FieldMemory>();
        const auto u = state.view();
        const auto r = rhs.view();
        const auto fx = face_flux.template flux<0>().view();
        const auto fy = face_flux.template flux<1>().view();
        using Cells = Kokkos::MDRangePolicy<
            typename Field::ExecutionSpace, Kokkos::Rank<3>,
            Kokkos::Experimental::WorkItemProperty::HintLightWeight_t>;
        Kokkos::parallel_for(
            "level_set_surface_tension",
            Cells( exec, owned.min(), owned.max() ),
            CapillaryForce<decltype( u ), decltype( fx ), decltype( inv_dx )>{
                u, r, fx, fy, inv_dx, mesh.radialIndices() } );
    }
}

} // namespace multiphase
} // namespace heliosk

#endif // end HELIOSK_MULTIPHASE_CONSERVATIVE_LEVEL_SET_HPP

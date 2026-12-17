//---------------------------------------------------------------------------//
/*! \file level_set.hpp
    \brief Conservative Level Set fluxes and planar capillary coupling.

    alpha=1 denotes liquid, alpha=0 gas and alpha=1/2 the material interface.
    The regularization flux is shared by alpha, both material masses, momentum
    and energy. It preserves an isobaric translating contact algebraically.
    A local Lax-Friedrichs term stabilizes the nonlinear compression flux.
    Optional constant surface tension adds matched face-pressure corrections,
    a CSF momentum source and its mechanical work in Cartesian 2D.
*/
#ifndef HELIOSK_MULTIPHASE_LEVEL_SET_HPP
#define HELIOSK_MULTIPHASE_LEVEL_SET_HPP

#include <Cabana_Grid.hpp>

#include "hydro/riemann/hllc.hpp"
#include "hydro/riemann/wavespeed/roe_average.hpp"
#include "hydro/soundspeed/adiabatic.hpp"
#include "model/two_phase_model.hpp"

namespace heliosk
{
namespace multiphase
{

template <class View>
KOKKOS_INLINE_FUNCTION typename View::reference_type
cellAt( const View& v, int b, int i, int j, int k, int c )
{
    if constexpr ( Dim == 3 )
        return v( b, i, j, k, c );
    else
        return v( b, i, j, c );
}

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
                                           Scalar width )
{
    using M = model::TwoPhaseModel;
    // The logit distance is constant where the whole stencil is clamped to
    // the same pure phase. Avoid nine logarithms in these bulk cells; the
    // unshortened stencil also returns exactly zero there.
    const Scalar center = cellAt( state, b, i, j, 0, M::CIdx::alpha );
    if ( center <= 1.0e-12 || center >= 1.0 - 1.0e-12 )
    {
        bool pure = true;
        for ( int x = -1; x <= 1; ++x )
            for ( int y = -1; y <= 1; ++y )
            {
                const Scalar alpha =
                    cellAt( state, b, i + x, j + y, 0, M::CIdx::alpha );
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
                cellAt( state, b, i + x - 1, j + y - 1, 0, M::CIdx::alpha ),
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
    const Scalar curvature =
        denominator > 1.0e-12 ? local_curvature / denominator : local_curvature;
    const Scalar limit = 1.0 / Kokkos::fmin( dx, dy );
    return Kokkos::fmin( limit, Kokkos::fmax( -limit, curvature ) );
}

//! Matched face-pressure reconstruction for the capillary pressure jump.
//! Constant-curvature p=p_gas+sigma*kappa*alpha gives equal face pressures.
//! If either reconstructed pressure is nonpositive, retain the original
//! admissible HLLC states; the physical capillary force is still applied.
KOKKOS_INLINE_FUNCTION void reconstructCapillaryPressure( Scalar* left,
                                                          Scalar* right,
                                                          Scalar pressure_jump )
{
    using M = model::TwoPhaseModel;
    const Scalar pl = left[M::PIdx::p] + 0.5 * pressure_jump;
    const Scalar pr = right[M::PIdx::p] - 0.5 * pressure_jump;
    if ( pl > 0.0 && pr > 0.0 )
    {
        left[M::PIdx::p] = pl;
        right[M::PIdx::p] = pr;
    }
}

//! CSF force sigma*kappa*grad(alpha), using the same face curvature and
//! indicator jumps as the capillary pressure reconstruction above.
template <class View>
KOKKOS_INLINE_FUNCTION Kokkos::Array<Scalar, 2>
capillaryForce2D( const View& state, int b, int i, int j, Scalar dx, Scalar dy,
                  const model::TwoPhaseModel::Params& params )
{
    using M = model::TwoPhaseModel;
    const Scalar center = cellAt( state, b, i, j, 0, M::CIdx::alpha );
    const Scalar curvature =
        curvature2D( state, b, i, j, dx, dy, params.interface_width );
    Kokkos::Array<Scalar, 2> force{};
    const Scalar spacing[2] = { dx, dy };
    for ( int d = 0; d < 2; ++d )
    {
        const int di = d == 0 ? 1 : 0, dj = d == 1 ? 1 : 0;
        const Scalar minus =
            cellAt( state, b, i - di, j - dj, 0, M::CIdx::alpha );
        const Scalar plus =
            cellAt( state, b, i + di, j + dj, 0, M::CIdx::alpha );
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
    const Scalar al = left[M::PIdx::alpha], ar = right[M::PIdx::alpha];
    const Scalar ml = left[M::PIdx::rho] * left[M::PIdx::liquid_mass_fraction];
    const Scalar mr =
        right[M::PIdx::rho] * right[M::PIdx::liquid_mass_fraction];
    const Scalar liquid_density =
        al + ar > 0.0 ? ( ml + mr ) / ( al + ar ) : 0.0;
    const Scalar gas_density =
        2.0 - al - ar > 0.0
            ? ( left[M::PIdx::rho] + right[M::PIdx::rho] - ml - mr ) /
                  ( 2.0 - al - ar )
            : 0.0;
    const Scalar mass_flux = ( liquid_density - gas_density ) * j;
    flux[M::CIdx::rho] -= mass_flux;
    flux[M::CIdx::liquid_mass] -= liquid_density * j;
    flux[M::CIdx::alpha] -= j;
    Scalar kinetic = 0.0;
    for ( std::size_t d = 0; d < Dim; ++d )
    {
        const Scalar velocity =
            0.5 * ( left[M::PIdx::u + d] + right[M::PIdx::u + d] );
        flux[M::CIdx::rhou + d] -= velocity * mass_flux;
        kinetic += 0.5 * velocity * velocity;
    }
    const Scalar pressure = 0.5 * ( left[M::PIdx::p] + right[M::PIdx::p] );
    const Scalar liquid_internal =
        ( pressure + params.liquid.gamma * params.liquid.pressure_offset ) /
        ( params.liquid.gamma - 1.0 );
    const Scalar gas_internal =
        ( pressure + params.gas.gamma * params.gas.pressure_offset ) /
        ( params.gas.gamma - 1.0 );
    flux[M::CIdx::E] -=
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

//! Device functor kept outside member functions and extended lambdas.
template <int Dir, class StateView, class FaceView, class SpacingView>
struct LevelSetFace
{
    StateView state;
    FaceView face;
    SpacingView dx;
    model::TwoPhaseModel::Params params;

    KOKKOS_INLINE_FUNCTION void evaluate( int b, int i, int j, int k ) const
    {
        using M = model::TwoPhaseModel;
        int l[3] = { i, j, k }, r[3] = { i, j, k };
        --l[Dir];
        Scalar ul[M::ncons()], ur[M::ncons()], pl[M::nprim()], pr[M::nprim()];
        for ( int c = 0; c < M::ncons(); ++c )
        {
            ul[c] = cellAt( state, b, l[0], l[1], l[2], c );
            ur[c] = cellAt( state, b, r[0], r[1], r[2], c );
        }
        M::consToPrim( ul, pl, params );
        M::consToPrim( ur, pr, params );
        Scalar tension_curvature = 0.0;
        if constexpr ( Dim == 2 )
        {
            if ( params.surface_tension > 0.0 )
            {
                const Scalar curvature =
                    0.5 * ( curvature2D( state, b, l[0], l[1], dx( b, 0 ),
                                         dx( b, 1 ), params.interface_width ) +
                            curvature2D( state, b, r[0], r[1], dx( b, 0 ),
                                         dx( b, 1 ), params.interface_width ) );
                const Scalar jump = params.surface_tension * curvature *
                                    ( pr[M::PIdx::alpha] - pl[M::PIdx::alpha] );
                reconstructCapillaryPressure( pl, pr, jump );
                tension_curvature = params.surface_tension * curvature;
            }
        }
        using Wave = riemann::RoeAverage<M, FrozenAcoustics>;
        Scalar flux[M::ncons()], velocity;
        riemann::HLLC<M, Wave>::solve( params, pl, pr, Dir, flux, velocity );
        // Integrate the nonconservative volume equation through the acoustic
        // wave as well as across the contact. For K=0 the star indicator is
        // unchanged; alpha+K -> 0 recovers the conservative HLLC mass scaling.
        const bool left = velocity >= 0.0;
        const Scalar* upwind = left ? pl : pr;
        Scalar alpha_face = upwind[M::PIdx::alpha];
        if ( params.compressible_volume_fraction )
        {
            Scalar sl, sr;
            Wave::estimate( pl, pr, Dir, sl, sr, params );
            if ( sl < 0.0 && sr > 0.0 )
            {
                const Scalar k =
                    M::volumeDilatationCoefficient( left ? ul : ur, params ) -
                    alpha_face;
                const Scalar wave = left ? sl : sr;
                alpha_face -= k * ( velocity - upwind[M::PIdx::u + Dir] ) /
                              ( wave - velocity );
            }
        }
        flux[M::CIdx::alpha] = velocity * alpha_face;
        Scalar gradient[Dim], norm2 = 0.0;
        for ( std::size_t d = 0; d < Dim; ++d )
        {
            if ( d == Dir )
                gradient[d] =
                    ( pr[M::PIdx::alpha] - pl[M::PIdx::alpha] ) / dx( b, d );
            else
            {
                int lp[3] = { l[0], l[1], l[2] }, lm[3] = { l[0], l[1], l[2] };
                int rp[3] = { r[0], r[1], r[2] }, rm[3] = { r[0], r[1], r[2] };
                ++lp[d];
                --lm[d];
                ++rp[d];
                --rm[d];
                gradient[d] =
                    ( cellAt( state, b, lp[0], lp[1], lp[2], M::CIdx::alpha ) -
                      cellAt( state, b, lm[0], lm[1], lm[2], M::CIdx::alpha ) +
                      cellAt( state, b, rp[0], rp[1], rp[2], M::CIdx::alpha ) -
                      cellAt( state, b, rm[0], rm[1], rm[2],
                              M::CIdx::alpha ) ) /
                    ( 4.0 * dx( b, d ) );
            }
            norm2 += gradient[d] * gradient[d];
        }
        const Scalar normal =
            norm2 > 0.0 ? gradient[Dir] / Kokkos::sqrt( norm2 ) : 0.0;
        const Scalar regularization =
            regularizationFlux( pl[M::PIdx::alpha], pr[M::PIdx::alpha], normal,
                                dx( b, Dir ), params );
        addRegularization( pl, pr, regularization, params, flux );
        for ( int c = 0; c < M::ncons(); ++c )
            cellAt( face, b, i, j, k, c ) = flux[c];
        cellAt( face, b, i, j, k, M::ncons() ) = velocity;
        // These face quantities undergo the same area restriction as the
        // momentum flux before constructing the CSF force on either level.
        cellAt( face, b, i, j, k, M::ncons() + 1 ) =
            0.5 * tension_curvature *
            ( pl[M::PIdx::alpha] + pr[M::PIdx::alpha] );
        cellAt( face, b, i, j, k, M::ncons() + 2 ) = tension_curvature;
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

template <int Dir, class Field, class Face, class Mesh>
void computeLevelSetFlux( const Field& state, Face& face, const Mesh& mesh,
                          const model::TwoPhaseModel::Params& params )
{
    const auto owned = mesh.localGrid()->indexSpace(
        Cabana::Grid::Own(), Cabana::Grid::Face<Dir>(), Cabana::Grid::Local() );
    const auto dx =
        mesh.template blockCellSizes<typename Field::memory_space>();
    Kokkos::Array<long, Dim + 1> lo, hi;
    for ( std::size_t d = 0; d < Dim + 1; ++d )
    {
        lo[d] = owned.min( d );
        hi[d] = owned.max( d );
    }
    using Policy =
        Kokkos::MDRangePolicy<typename Field::execution_space,
                              Kokkos::Rank<Dim + 1>, Kokkos::IndexType<long>>;
    Kokkos::parallel_for(
        "level_set_face", Policy( lo, hi ),
        LevelSetFace<Dir, typename Field::view_type, typename Face::view_type,
                     decltype( dx )>{ state.view(), face.view(), dx, params } );
}

/*! \brief Add planar surface-tension momentum and mechanical work sources.
    Fluid total energy receives u dot f_sigma. Interfacial free energy is not
    an independently evolved conservative component of the present model.
*/
template <class Field, class FaceFlux, class Mesh>
void addSurfaceTensionRhs( const Field& state, Field& rhs,
                           const FaceFlux& face_flux, const Mesh& mesh,
                           const model::TwoPhaseModel::Params& params )
{
    if constexpr ( Field::num_space_dim == 2 )
    {
        if ( params.surface_tension == 0.0 )
            return;
        using M = model::TwoPhaseModel;
        const auto owned = mesh.localGrid()->indexSpace(
            Cabana::Grid::Own(), Cabana::Grid::Cell(), Cabana::Grid::Local() );
        const auto inv_dx =
            mesh.template blockInvCellSizes<typename Field::memory_space>();
        const auto u = state.view();
        const auto r = rhs.view();
        const auto fx = face_flux.template flux<0>().view();
        const auto fy = face_flux.template flux<1>().view();
        Kokkos::parallel_for(
            "level_set_surface_tension",
            Cabana::Grid::createExecutionPolicy(
                owned, typename Field::execution_space() ),
            KOKKOS_LAMBDA( int b, int i, int j ) {
                constexpr int capillary_pressure = M::ncons() + 1;
                constexpr int tension_curvature = M::ncons() + 2;
                const Scalar alpha = u( b, i, j, M::CIdx::alpha );
                // div(sigma*kappa*alpha_face) - alpha*div(sigma*kappa).
                // Constant-curvature Laplace pressure cancels the matching
                // synchronized hydrodynamic pressure gradient, including at
                // coarse/fine faces. Variable curvature retains
                // kappa*grad(alpha).
                const Scalar force[2] = {
                    ( fx( b, i + 1, j, capillary_pressure ) -
                      fx( b, i, j, capillary_pressure ) -
                      alpha * ( fx( b, i + 1, j, tension_curvature ) -
                                fx( b, i, j, tension_curvature ) ) ) *
                        inv_dx( b, 0 ),
                    ( fy( b, i, j + 1, capillary_pressure ) -
                      fy( b, i, j, capillary_pressure ) -
                      alpha * ( fy( b, i, j + 1, tension_curvature ) -
                                fy( b, i, j, tension_curvature ) ) ) *
                        inv_dx( b, 1 ) };
                const Scalar rho = cellAt( u, b, i, j, 0, M::CIdx::rho );
                Scalar work = 0.0;
                for ( int d = 0; d < 2; ++d )
                {
                    cellAt( r, b, i, j, 0, M::CIdx::rhou + d ) += force[d];
                    work += cellAt( u, b, i, j, 0, M::CIdx::rhou + d ) / rho *
                            force[d];
                }
                cellAt( r, b, i, j, 0, M::CIdx::E ) += work;
            } );
    }
}

} // namespace multiphase
} // namespace heliosk

#endif // end HELIOSK_MULTIPHASE_LEVEL_SET_HPP

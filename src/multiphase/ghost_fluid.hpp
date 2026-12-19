//---------------------------------------------------------------------------//
/*! \file ghost_fluid.hpp
    \brief Signed-distance tracking and two-material Riemann ghost fluids.

    Liquid and gas Euler states remain separate. Surface tension enters the
    interfacial jump p_liquid-p_gas=sigma*kappa, without a CSF body force.
    This cell-centered Ghost Fluid method is not a conservative cut-cell
    scheme: geometric phase mass is a diagnostic, not an enforced invariant.
*/
#ifndef HELIOSK_MULTIPHASE_GHOST_FLUID_HPP
#define HELIOSK_MULTIPHASE_GHOST_FLUID_HPP

#include "finite_volume/euler_flux.hpp"
#include "hydro/acoustics/adiabatic.hpp"
#include "hydro/positivity.hpp"
#include "hydro/riemann/hllc.hpp"
#include "hydro/riemann/wave_speed/roe_average.hpp"
#include "math/slope_limiter.hpp"
#include "model/sharp_interface_model.hpp"
#include <Cabana_Grid.hpp>

namespace heliosk
{
namespace multiphase
{
namespace sharp
{

using M = model::SharpInterfaceModel;
using Phase = model::SharpPhaseModel;

struct InterfaceState
{
    Scalar liquid_pressure, gas_pressure, normal_velocity;
    bool valid;
};

//! Exact stiffened-gas wave curve and its pressure derivative.
KOKKOS_INLINE_FUNCTION Scalar
waveCurve( Scalar pressure, const Scalar* p,
           const model::StiffenedMaterial& material, Scalar& derivative )
{
    const Scalar gamma = material.gamma;
    const Scalar rho = p[0], initial_pressure = p[Dim + 1];
    const Scalar shifted = initial_pressure + material.pressure_offset;
    if ( pressure > initial_pressure )
    {
        const Scalar denominator =
            pressure + ( ( gamma - 1.0 ) * initial_pressure +
                         2.0 * gamma * material.pressure_offset ) /
                           ( gamma + 1.0 );
        const Scalar factor =
            Kokkos::sqrt( 2.0 / ( ( gamma + 1.0 ) * rho * denominator ) );
        derivative = factor * ( 1.0 - 0.5 * ( pressure - initial_pressure ) /
                                          denominator );
        return ( pressure - initial_pressure ) * factor;
    }
    const Scalar sound = Kokkos::sqrt( gamma * shifted / rho );
    const Scalar ratio = ( pressure + material.pressure_offset ) / shifted;
    derivative = Kokkos::pow( ratio, -( gamma + 1.0 ) / ( 2.0 * gamma ) ) /
                 ( rho * sound );
    return 2.0 * sound / ( gamma - 1.0 ) *
           ( Kokkos::pow( ratio, ( gamma - 1.0 ) / ( 2.0 * gamma ) ) - 1.0 );
}

//! Outward liquid normal. Positive curvature gives positive liquid pressure
//! jump.
KOKKOS_INLINE_FUNCTION InterfaceState
solveInterface( const Scalar* liquid, const Scalar* gas,
                const Kokkos::Array<Scalar, 2>& normal, Scalar pressure_jump,
                const M::Params& params )
{
    const Scalar ul = liquid[1] * normal[0] + liquid[2] * normal[1];
    const Scalar ug = gas[1] * normal[0] + gas[2] * normal[1];
    const Scalar zl =
        Kokkos::sqrt( params.liquid.gamma * liquid[0] *
                      ( liquid[3] + params.liquid.pressure_offset ) );
    const Scalar zg = Kokkos::sqrt( params.gas.gamma * gas[0] *
                                    ( gas[3] + params.gas.pressure_offset ) );
    Scalar low = Kokkos::fmax( 1.0e-12, 1.0e-12 - pressure_jump );
    Scalar high = Kokkos::fmax( low + 1.0, Kokkos::fmax( liquid[3], gas[3] ) +
                                               Kokkos::abs( pressure_jump ) );
    Scalar dl, dg;
    const Scalar f_low =
        waveCurve( low + pressure_jump, liquid, params.liquid, dl ) +
        waveCurve( low, gas, params.gas, dg ) + ug - ul;
    Scalar f_high = 0.0;
    for ( int bracket = 0; bracket < 40; ++bracket )
    {
        f_high = waveCurve( high + pressure_jump, liquid, params.liquid, dl ) +
                 waveCurve( high, gas, params.gas, dg ) + ug - ul;
        if ( f_high >= 0.0 )
            break;
        high = 2.0 * high + 1.0;
    }
    if ( f_low > 0.0 || f_high < 0.0 )
        return { 0.0, 0.0, 0.0, false };
    Scalar pressure = ( zg * liquid[3] + zl * gas[3] + zl * zg * ( ul - ug ) -
                        zg * pressure_jump ) /
                      ( zl + zg );
    pressure = Kokkos::fmax( low, Kokkos::fmin( high, pressure ) );
    for ( int iteration = 0; iteration < 40; ++iteration )
    {
        const Scalar f =
            waveCurve( pressure + pressure_jump, liquid, params.liquid, dl ) +
            waveCurve( pressure, gas, params.gas, dg ) + ug - ul;
        if ( Kokkos::abs( f ) <
             1.0e-12 * ( 1.0 + Kokkos::abs( ul ) + Kokkos::abs( ug ) ) )
            break;
        if ( f > 0.0 )
            high = pressure;
        else
            low = pressure;
        const Scalar trial = pressure - f / ( dl + dg );
        pressure = trial > low && trial < high ? trial : 0.5 * ( low + high );
    }
    const Scalar fl =
        waveCurve( pressure + pressure_jump, liquid, params.liquid, dl );
    const Scalar fg = waveCurve( pressure, gas, params.gas, dg );
    return { pressure + pressure_jump, pressure, 0.5 * ( ul + ug + fg - fl ),
             true };
}

KOKKOS_INLINE_FUNCTION Scalar starDensity(
    const Scalar* p, Scalar pressure, const model::StiffenedMaterial& material )
{
    const Scalar ratio = ( pressure + material.pressure_offset ) /
                         ( p[3] + material.pressure_offset );
    if ( pressure <= p[3] )
        return p[0] * Kokkos::pow( ratio, 1.0 / material.gamma );
    const Scalar beta = ( material.gamma - 1.0 ) / ( material.gamma + 1.0 );
    return p[0] * ( ratio + beta ) / ( beta * ratio + 1.0 );
}

template <class View>
KOKKOS_INLINE_FUNCTION void phasePrimitive( const View& u, int b, int i, int j,
                                            int phase, Scalar* p,
                                            const M::Params& params )
{
    Scalar q[M::phase_components];
    for ( int c = 0; c < M::phase_components; ++c )
        q[c] = u( b, i, j, phase * M::phase_components + c );
    Phase::consToPrim( q, p, phase == 0 ? params.liquid : params.gas );
}

template <class View>
KOKKOS_INLINE_FUNCTION Kokkos::Array<Scalar, 2>
outwardNormal( const View& u, int b, int i, int j, Scalar dx, Scalar dy )
{
    const Scalar gx = ( u( b, i + 1, j, M::ConservedIndex::phi ) -
                        u( b, i - 1, j, M::ConservedIndex::phi ) ) /
                      ( 2.0 * dx );
    const Scalar gy = ( u( b, i, j + 1, M::ConservedIndex::phi ) -
                        u( b, i, j - 1, M::ConservedIndex::phi ) ) /
                      ( 2.0 * dy );
    const Scalar norm = Kokkos::sqrt( gx * gx + gy * gy );
    return norm > 1.0e-14 ? Kokkos::Array<Scalar, 2>{ -gx / norm, -gy / norm }
                          : Kokkos::Array<Scalar, 2>{ 1.0, 0.0 };
}

template <class View>
KOKKOS_INLINE_FUNCTION Scalar curvature( const View& u, int b, int i, int j,
                                         Scalar dx, Scalar dy )
{
    constexpr int c = M::ConservedIndex::phi;
    const Scalar phi = u( b, i, j, c );
    const Scalar gx =
        ( u( b, i + 1, j, c ) - u( b, i - 1, j, c ) ) / ( 2.0 * dx );
    const Scalar gy =
        ( u( b, i, j + 1, c ) - u( b, i, j - 1, c ) ) / ( 2.0 * dy );
    const Scalar norm2 = gx * gx + gy * gy;
    if ( norm2 < 1.0e-24 )
        return 0.0;
    const Scalar hxx =
        ( u( b, i + 1, j, c ) - 2.0 * phi + u( b, i - 1, j, c ) ) / ( dx * dx );
    const Scalar hyy =
        ( u( b, i, j + 1, c ) - 2.0 * phi + u( b, i, j - 1, c ) ) / ( dy * dy );
    const Scalar hxy = ( u( b, i + 1, j + 1, c ) - u( b, i + 1, j - 1, c ) -
                         u( b, i - 1, j + 1, c ) + u( b, i - 1, j - 1, c ) ) /
                       ( 4.0 * dx * dy );
    const Scalar local =
        -( hxx * gy * gy - 2.0 * hxy * gx * gy + hyy * gx * gx ) /
        ( norm2 * Kokkos::sqrt( norm2 ) );
    const Scalar denominator = 1.0 + phi / Kokkos::sqrt( norm2 ) * local;
    const Scalar value = denominator > 1.0e-12 ? local / denominator : local;
    const Scalar limit = 1.0 / Kokkos::fmin( dx, dy );
    return Kokkos::fmax( -limit, Kokkos::fmin( limit, value ) );
}

//! Exact area fraction of the positive half-plane in a rectangular cell.
KOKKOS_INLINE_FUNCTION Scalar liquidAreaFraction( Scalar phi, Scalar gx,
                                                  Scalar gy, Scalar dx,
                                                  Scalar dy )
{
    const Scalar reach =
        0.5 * ( Kokkos::abs( gx ) * dx + Kokkos::abs( gy ) * dy );
    if ( phi >= reach )
        return 1.0;
    if ( phi <= -reach )
        return 0.0;
    const Scalar x[4] = { -0.5 * dx, 0.5 * dx, 0.5 * dx, -0.5 * dx };
    const Scalar y[4] = { -0.5 * dy, -0.5 * dy, 0.5 * dy, 0.5 * dy };
    Scalar px[8], py[8];
    int count = 0;
    for ( int v = 0; v < 4; ++v )
    {
        const int next = ( v + 1 ) % 4;
        const Scalar a = phi + gx * x[v] + gy * y[v];
        const Scalar z = phi + gx * x[next] + gy * y[next];
        if ( a >= 0.0 )
        {
            px[count] = x[v];
            py[count++] = y[v];
        }
        if ( ( a >= 0.0 ) != ( z >= 0.0 ) )
        {
            const Scalar t = a / ( a - z );
            px[count] = x[v] + t * ( x[next] - x[v] );
            py[count++] = y[v] + t * ( y[next] - y[v] );
        }
    }
    Scalar area = 0.0;
    for ( int v = 0; v < count; ++v )
    {
        const int next = ( v + 1 ) % count;
        area += px[v] * py[next] - px[next] * py[v];
    }
    return Kokkos::fmin(
        1.0, Kokkos::fmax( 0.0, 0.5 * Kokkos::abs( area ) / ( dx * dy ) ) );
}

/*! \brief Extend each material into the other side using Riemann ghost states.
    Sources are read only from their own physical phase; inactive components
    are the only components overwritten, so the kernel is race-free.
*/
template <class Field, class Mesh>
int extendPhaseStates( Field& state, const Mesh& mesh, const M::Params& params )
{
    const auto u = state.view();
    const auto spacing =
        mesh.template blockCellSizes<typename Field::FieldMemory>();
    const int ni = u.extent_int( 1 ), nj = u.extent_int( 2 );
    int invalid = 0;
    using Policy =
        Kokkos::MDRangePolicy<typename Field::ExecutionSpace, Kokkos::Rank<3>>;
    Kokkos::parallel_reduce(
        "sharp_ghost_states",
        Policy( { 0, 1, 1 }, { mesh.numLocalBlocks(), ni - 1, nj - 1 } ),
        KOKKOS_LAMBDA( int b, int i, int j, int& bad ) {
            const Scalar dx = spacing( b, 0 ), dy = spacing( b, 1 );
            const Scalar phi = u( b, i, j, M::ConservedIndex::phi );
            const Scalar gx = ( u( b, i + 1, j, M::ConservedIndex::phi ) -
                                u( b, i - 1, j, M::ConservedIndex::phi ) ) /
                              ( 2.0 * dx );
            const Scalar gy = ( u( b, i, j + 1, M::ConservedIndex::phi ) -
                                u( b, i, j - 1, M::ConservedIndex::phi ) ) /
                              ( 2.0 * dy );
            u( b, i, j, M::ConservedIndex::alpha ) =
                liquidAreaFraction( phi, gx, gy, dx, dy );
            if ( Kokkos::abs( phi ) > 4.0 * Kokkos::fmax( dx, dy ) )
                return;
            const int inactive = phi >= 0.0 ? 1 : 0;
            Scalar extrapolated[4]{};
            Scalar weights = 0.0;
            for ( int di = -2; di <= 2; ++di )
                for ( int dj = -2; dj <= 2; ++dj )
                {
                    const int ii = i + di, jj = j + dj;
                    if ( ii < 0 || ii >= ni || jj < 0 || jj >= nj ||
                         ( di == 0 && dj == 0 ) )
                        continue;
                    if ( ( u( b, ii, jj, M::ConservedIndex::phi ) >= 0.0
                               ? 0
                               : 1 ) != inactive )
                        continue;
                    Scalar p[4];
                    phasePrimitive( u, b, ii, jj, inactive, p, params );
                    const Scalar weight =
                        1.0 / ( di * di * dx * dx + dj * dj * dy * dy );
                    for ( int c = 0; c < 4; ++c )
                        extrapolated[c] += weight * p[c];
                    weights += weight;
                }
            if ( weights == 0.0 )
                return;
            for ( int c = 0; c < 4; ++c )
                extrapolated[c] /= weights;
            Scalar physical[4];
            phasePrimitive( u, b, i, j, 1 - inactive, physical, params );
            const auto normal = outwardNormal( u, b, i, j, dx, dy );
            const Scalar jump =
                params.surface_tension * curvature( u, b, i, j, dx, dy );
            const auto star = solveInterface(
                inactive == 0 ? extrapolated : physical,
                inactive == 1 ? extrapolated : physical, normal, jump, params );
            if ( !star.valid )
            {
                ++bad;
                return;
            }
            const auto material = inactive == 0 ? params.liquid : params.gas;
            const Scalar pressure =
                inactive == 0 ? star.liquid_pressure : star.gas_pressure;
            const Scalar un =
                extrapolated[1] * normal[0] + extrapolated[2] * normal[1];
            extrapolated[0] = starDensity( extrapolated, pressure, material );
            extrapolated[1] += ( star.normal_velocity - un ) * normal[0];
            extrapolated[2] += ( star.normal_velocity - un ) * normal[1];
            extrapolated[3] = pressure;
            Scalar q[4];
            Phase::primToCons( extrapolated, q, material );
            for ( int c = 0; c < 4; ++c )
                u( b, i, j, inactive * 4 + c ) = q[c];
        },
        invalid );
    return invalid;
}

template <class View>
KOKKOS_INLINE_FUNCTION void
reconstructPhase( const View& u, int b, int i, int j, int dir, int phase,
                  Scalar sign, Scalar* face, const M::Params& params )
{
    const int di = dir == 0, dj = dir == 1;
    Scalar minus[4], plus[4], center[4];
    phasePrimitive( u, b, i - di, j - dj, phase, minus, params );
    phasePrimitive( u, b, i, j, phase, center, params );
    phasePrimitive( u, b, i + di, j + dj, phase, plus, params );
    for ( int c = 0; c < 4; ++c )
    {
        const Scalar dl = center[c] - minus[c], dr = plus[c] - center[c];
        const Scalar slope = math::minmod( math::minmod( 2.0 * dl, 2.0 * dr ),
                                           0.5 * ( dl + dr ) );
        face[c] = center[c] + 0.5 * sign * slope;
    }
    hydro::limitFaceState<Phase>( center, face,
                                  phase == 0 ? params.liquid : params.gas );
}

template <int Dir, class Field, class Face, class Mesh>
void computeFlux( const Field& state, Face& face, const Mesh& mesh,
                  const M::Params& params )
{
    const auto owned = mesh.localGrid()->indexSpace(
        Cabana::Grid::Own(), Cabana::Grid::Face<Dir>(), Cabana::Grid::Local() );
    const auto u = state.view(), f = face.view();
    Kokkos::parallel_for(
        "sharp_phase_flux",
        Cabana::Grid::createExecutionPolicy( owned,
                                             typename Field::ExecutionSpace() ),
        KOKKOS_LAMBDA( int b, int i, int j ) {
            const int il = i - ( Dir == 0 ), jl = j - ( Dir == 1 );
            for ( int c = 0; c < M::ncons(); ++c )
                f( b, i, j, c ) = 0.0;
            const int left_phase =
                u( b, il, jl, M::ConservedIndex::phi ) >= 0.0 ? 0 : 1;
            const int right_phase =
                u( b, i, j, M::ConservedIndex::phi ) >= 0.0 ? 0 : 1;
            for ( int phase = 0; phase < 2; ++phase )
            {
                if ( phase != left_phase && phase != right_phase )
                    continue;
                Scalar left[4], right[4], flux[4];
                reconstructPhase( u, b, il, jl, Dir, phase, 1.0, left, params );
                reconstructPhase( u, b, i, j, Dir, phase, -1.0, right, params );
                using Wave =
                    riemann::RoeAverage<Phase, hydro::Adiabatic<Phase>>;
                riemann::HLLC<Phase, Wave>::solve( phase == 0 ? params.liquid
                                                              : params.gas,
                                                   left, right, Dir, flux );
                for ( int c = 0; c < 4; ++c )
                    f( b, i, j, phase * 4 + c ) = flux[c];
            }
        } );
}

template <class View>
KOKKOS_INLINE_FUNCTION Scalar upwindDerivative( const View& u, int b, int i,
                                                int j, int dir, Scalar speed,
                                                Scalar h )
{
    const int di = dir == 0, dj = dir == 1, c = M::ConservedIndex::phi;
    const Scalar center = u( b, i, j, c );
    const Scalar minus = u( b, i - di, j - dj, c ),
                 plus = u( b, i + di, j + dj, c );
    const Scalar second = plus - 2.0 * center + minus;
    if ( speed >= 0.0 )
        return ( center - minus +
                 0.5 * math::minmod( second,
                                     center - 2.0 * minus +
                                         u( b, i - 2 * di, j - 2 * dj, c ) ) ) /
               h;
    return ( plus - center -
             0.5 * math::minmod( second, u( b, i + 2 * di, j + 2 * dj, c ) -
                                             2.0 * plus + center ) ) /
           h;
}

template <class Field, class FaceFlux, class Mesh>
void computeRhs( Field& rhs, const Field& state, FaceFlux& faces,
                 const Mesh& mesh, const M::Params& params, Scalar dt = 0 )
{
    computeFlux<0>( state, faces.template flux<0>(), mesh, params );
    computeFlux<1>( state, faces.template flux<1>(), mesh, params );
    // Interface stencils are finest-level locked. In pure-phase regions,
    // restrict fine Euler fluxes onto their coarse faces before divergence.
    finite_volume::limitFaceFluxes<M>( state, faces, mesh, params, dt );
    faces.synchronize();
    const auto u = state.view(), r = rhs.view();
    const auto fx = faces.template flux<0>().view(),
               fy = faces.template flux<1>().view();
    const auto spacing =
        mesh.template blockCellSizes<typename Field::FieldMemory>();
    const auto owned = mesh.localGrid()->indexSpace(
        Cabana::Grid::Own(), Cabana::Grid::Cell(), Cabana::Grid::Local() );
    Kokkos::parallel_for(
        "sharp_phase_rhs",
        Cabana::Grid::createExecutionPolicy( owned,
                                             typename Field::ExecutionSpace() ),
        KOKKOS_LAMBDA( int b, int i, int j ) {
            const Scalar dx = spacing( b, 0 ), dy = spacing( b, 1 );
            const Scalar phi = u( b, i, j, M::ConservedIndex::phi );
            const int active = phi >= 0.0 ? 0 : 1;
            for ( int c = 0; c < M::ncons(); ++c )
                r( b, i, j, c ) = 0.0;
            for ( int c = active * 4; c < ( active + 1 ) * 4; ++c )
                r( b, i, j, c ) =
                    -( fx( b, i + 1, j, c ) - fx( b, i, j, c ) ) / dx -
                    ( fy( b, i, j + 1, c ) - fy( b, i, j, c ) ) / dy;
            Scalar liquid[4], gas[4];
            phasePrimitive( u, b, i, j, 0, liquid, params );
            phasePrimitive( u, b, i, j, 1, gas, params );
            Scalar velocity[2] = { active == 0 ? liquid[1] : gas[1],
                                   active == 0 ? liquid[2] : gas[2] };
            if ( Kokkos::abs( phi ) < 3.0 * Kokkos::fmax( dx, dy ) )
            {
                const auto normal = outwardNormal( u, b, i, j, dx, dy );
                const auto star = solveInterface(
                    liquid, gas, normal,
                    params.surface_tension * curvature( u, b, i, j, dx, dy ),
                    params );
                const Scalar tangential[2] = { 0.5 * ( liquid[1] + gas[1] ),
                                               0.5 * ( liquid[2] + gas[2] ) };
                const Scalar un =
                    tangential[0] * normal[0] + tangential[1] * normal[1];
                if ( star.valid )
                    for ( int d = 0; d < 2; ++d )
                        velocity[d] = tangential[d] +
                                      ( star.normal_velocity - un ) * normal[d];
            }
            r( b, i, j, M::ConservedIndex::phi ) =
                -velocity[0] *
                    upwindDerivative( u, b, i, j, 0, velocity[0], dx ) -
                velocity[1] *
                    upwindDerivative( u, b, i, j, 1, velocity[1], dy );
        } );
}

/*! \brief Subcell-anchored signed-distance reinitialization in a narrow band.
    Cells adjacent to a sign change are held fixed, preserving the existing
    zero crossings. Reinitialization does not alter either material state.
*/
template <class Field, class Mesh, class Sync>
void reinitialize( Field& state, Field& stage, const Mesh& mesh,
                   const M::Params& params, Sync sync )
{
    sync( state );
    const auto u = state.view(), next = stage.view();
    Kokkos::View<Scalar***, typename Field::FieldMemory> original(
        "signed_distance_reference", u.extent( 0 ), u.extent( 1 ),
        u.extent( 2 ) );
    using Policy =
        Kokkos::MDRangePolicy<typename Field::ExecutionSpace, Kokkos::Rank<3>>;
    Kokkos::parallel_for(
        "sharp_distance_reference",
        Policy( { 0, 0, 0 },
                { u.extent_int( 0 ), u.extent_int( 1 ), u.extent_int( 2 ) } ),
        KOKKOS_LAMBDA( int b, int i, int j ) {
            original( b, i, j ) = u( b, i, j, M::ConservedIndex::phi );
        } );
    const auto spacing =
        mesh.template blockCellSizes<typename Field::FieldMemory>();
    const auto owned = mesh.localGrid()->indexSpace(
        Cabana::Grid::Own(), Cabana::Grid::Cell(), Cabana::Grid::Local() );
    for ( int iteration = 0; iteration < params.reinitialization_steps;
          ++iteration )
    {
        sync( state );
        Kokkos::parallel_for(
            "sharp_distance_reinitialize",
            Cabana::Grid::createExecutionPolicy(
                owned, typename Field::ExecutionSpace() ),
            KOKKOS_LAMBDA( int b, int i, int j ) {
                constexpr int c = M::ConservedIndex::phi;
                const Scalar phi = u( b, i, j, c ),
                             reference = original( b, i, j );
                const Scalar h =
                    Kokkos::fmin( spacing( b, 0 ), spacing( b, 1 ) );
                next( b, i, j, c ) = phi;
                if ( Kokkos::abs( reference ) > 6.0 * h )
                    return;
                Scalar norm2 = 0.0;
                for ( int d = 0; d < 2; ++d )
                {
                    const int di = d == 0, dj = d == 1;
                    const Scalar minus = u( b, i - di, j - dj, c ),
                                 plus = u( b, i + di, j + dj, c );
                    if ( ( reference >= 0.0 ) !=
                             ( original( b, i - di, j - dj ) >= 0.0 ) ||
                         ( reference >= 0.0 ) !=
                             ( original( b, i + di, j + dj ) >= 0.0 ) )
                        return;
                    const Scalar back = ( phi - minus ) / spacing( b, d ),
                                 forward = ( plus - phi ) / spacing( b, d );
                    const Scalar a = reference >= 0.0
                                         ? Kokkos::fmax( back, 0.0 )
                                         : Kokkos::fmin( back, 0.0 );
                    const Scalar z = reference >= 0.0
                                         ? Kokkos::fmin( forward, 0.0 )
                                         : Kokkos::fmax( forward, 0.0 );
                    norm2 += Kokkos::fmax( a * a, z * z );
                }
                const Scalar sign =
                    reference / Kokkos::sqrt( reference * reference + h * h );
                next( b, i, j, c ) = phi - params.reinitialization_cfl * h *
                                               sign *
                                               ( Kokkos::sqrt( norm2 ) - 1.0 );
            } );
        Kokkos::parallel_for(
            "sharp_distance_commit",
            Cabana::Grid::createExecutionPolicy(
                owned, typename Field::ExecutionSpace() ),
            KOKKOS_LAMBDA( int b, int i, int j ) {
                u( b, i, j, M::ConservedIndex::phi ) =
                    next( b, i, j, M::ConservedIndex::phi );
            } );
    }
    sync( state );
}

} // namespace sharp
} // namespace multiphase
} // namespace heliosk
#endif // end HELIOSK_MULTIPHASE_GHOST_FLUID_HPP

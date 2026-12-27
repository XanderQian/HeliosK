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
#include "hydro/riemann/all_speed_hllc.hpp"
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
        const Scalar denominator = ( pressure + material.pressure_offset ) +
                                   ( gamma - 1.0 ) / ( gamma + 1.0 ) * shifted;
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
    if ( !( liquid[0] > hydro::density_min && gas[0] > hydro::density_min ) ||
         !M::EOSType::admissiblePressures( liquid[3], gas[3], params,
                                           hydro::pressure_min ) ||
         !Kokkos::isfinite( pressure_jump ) )
        return {};
    const Scalar ul = liquid[1] * normal[0] + liquid[2] * normal[1];
    const Scalar ug = gas[1] * normal[0] + gas[2] * normal[1];
    const Scalar zl =
        Kokkos::sqrt( params.liquid.gamma * liquid[0] *
                      ( liquid[3] + params.liquid.pressure_offset ) );
    const Scalar zg = Kokkos::sqrt( params.gas.gamma * gas[0] *
                                    ( gas[3] + params.gas.pressure_offset ) );
    // Solve for p_g*. Both p_g* and p_l* = p_g* + jump must lie
    // strictly above their own acoustic limits. When p_inf is large,
    // subtracting it can erase the pressure floor in floating point.
    constexpr Scalar infinity = Kokkos::infinity_v<Scalar>;
    Scalar liquid_low = hydro::pressure_min - params.liquid.pressure_offset;
    if ( liquid_low + params.liquid.pressure_offset <= hydro::pressure_min )
        liquid_low = Kokkos::nextafter( liquid_low, infinity );
    Scalar low = Kokkos::max( hydro::pressure_min - params.gas.pressure_offset,
                              liquid_low - pressure_jump );
    // Advance only if translating the jump or the gas bound rounded down.
    if ( low + pressure_jump < liquid_low ||
         low + params.gas.pressure_offset <= hydro::pressure_min )
        low = Kokkos::nextafter( low, infinity );
    if ( !M::EOSType::admissiblePressures( low + pressure_jump, low, params,
                                           hydro::pressure_min ) )
        return {};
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
        // Expand the bracket upwards even when both endpoints are negative.
        high += high - low + 1.0;
    }
    if ( !Kokkos::isfinite( f_low ) || !Kokkos::isfinite( f_high ) ||
         f_low > 0.0 || f_high < 0.0 )
        return { 0.0, 0.0, 0.0, false };
    Scalar pressure = ( zg * liquid[3] + zl * gas[3] + zl * zg * ( ul - ug ) -
                        zg * pressure_jump ) /
                      ( zl + zg );
    pressure = Kokkos::fmax( low, Kokkos::fmin( high, pressure ) );
    Scalar fl, fg;
    for ( int iteration = 0;; ++iteration )
    {
        fl = waveCurve( pressure + pressure_jump, liquid, params.liquid, dl );
        fg = waveCurve( pressure, gas, params.gas, dg );
        const Scalar f = fl + fg + ug - ul;
        if ( iteration == 40 ||
             Kokkos::abs( f ) <
                 1.0e-12 * ( 1.0 + Kokkos::abs( ul ) + Kokkos::abs( ug ) ) )
            break;
        if ( f > 0.0 )
            high = pressure;
        else
            low = pressure;
        const Scalar trial = pressure - f / ( dl + dg );
        pressure = trial > low && trial < high ? trial : 0.5 * ( low + high );
    }
    const Scalar velocity = 0.5 * ( ul + ug + fg - fl );
    return { pressure + pressure_jump, pressure, velocity,
             Kokkos::isfinite( velocity ) &&
                 M::EOSType::admissiblePressures( pressure + pressure_jump,
                                                  pressure, params,
                                                  hydro::pressure_min ) };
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
                                         Scalar dx, Scalar dy,
                                         Scalar radius = 0 )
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
    Scalar value = denominator > 1.0e-12 ? local / denominator : local;
    if ( radius != 0 )
    {
        const Scalar hoop = -gy / ( Kokkos::sqrt( norm2 ) * radius );
        const Scalar scale = 1 + phi / Kokkos::sqrt( norm2 ) * hoop;
        value += scale > 1.0e-12 ? hoop / scale : hoop;
    }
    const Scalar limit = 1.0 / Kokkos::fmin( dx, dy );
    return Kokkos::fmax( -limit, Kokkos::fmin( limit, value ) );
}

//! Exact positive half-plane fraction. For an annulus, include the first
//! radial moment of the trapezoid or corner triangle in the volume.
KOKKOS_INLINE_FUNCTION Scalar liquidAreaFraction( Scalar phi, Scalar gx,
                                                  Scalar gy, Scalar dx,
                                                  Scalar dy, Scalar radius = 0 )
{
    const Scalar x = Kokkos::abs( gx ) * dx;
    const Scalar y = Kokkos::abs( gy ) * dy;
    const Scalar reach = 0.5 * ( x + y );
    if ( phi >= reach )
        return 1.0;
    if ( phi <= -reach )
        return 0.0;

    // Between opposite edges the cut is a trapezoid. Beyond that interval
    // its smaller side is a corner triangle with intercepts t/a and t/b.
    const Scalar a = Kokkos::max( x, y ), b = Kokkos::min( x, y );
    const Scalar weight = radius != 0 ? ( gy < 0 ? -dy : dy ) / radius : 0;
    if ( Kokkos::abs( phi ) <= 0.5 * ( a - b ) )
    {
        const Scalar area = 0.5 + phi / a;
        if ( weight == 0 )
            return area;
        const Scalar moment =
            x >= y ? y / ( 12 * x )
                   : 0.5 * ( 0.25 - ( phi * phi + x * x / 12 ) / ( y * y ) );
        return area + weight * moment;
    }
    const Scalar t = reach - Kokkos::abs( phi );
    const Scalar corner = 0.5 * ( t / a ) * ( t / b );
    return ( phi < 0 ? corner : 1.0 - corner ) +
           weight * corner * ( 0.5 - t / ( 3 * y ) );
}

//! Extrapolate the inactive phase using physical donors on the opposite side.
template <class View>
KOKKOS_INLINE_FUNCTION bool
extendGhostPhase( const View& u, int b, int i, int j, Scalar phi, Scalar dx,
                  Scalar dy, const M::Params& params, Scalar radius, int width )
{
    const int inactive = phi >= 0.0 ? 1 : 0;
    const auto donor = [&]( int di, int dj )
    {
        return ( u( b, i + di, j + dj, M::ConservedIndex::phi ) >= 0 ) !=
               ( phi >= 0 );
    };
    // Advection can stretch phi between reinitializations. Outside the
    // nominal band, check the axial stencils and the four diagonal cells
    // used by the transverse pressure sensor before skipping an extension.
    if ( Kokkos::abs( phi ) > 4 * Kokkos::max( dx, dy ) )
    {
        bool crossing = donor( -1, -1 ) || donor( -1, 1 ) || donor( 1, -1 ) ||
                        donor( 1, 1 );
        for ( int d = 1; d <= width && !crossing; ++d )
            crossing = donor( -d, 0 ) || donor( d, 0 ) || donor( 0, -d ) ||
                       donor( 0, d );
        if ( !crossing )
            return true;
    }
    Scalar extrapolated[4]{};
    Scalar weights = 0.0;
    // Preserve the original near-interface donors. Only reach farther
    // when a wider face stencil needs a more distant ghost state.
    for ( int reach = 2; reach <= width && weights == 0; ++reach )
        for ( int di = -reach; di <= reach; ++di )
            for ( int dj = -reach; dj <= reach; ++dj )
            {
                if ( !donor( di, dj ) )
                    continue;
                Scalar p[4];
                phasePrimitive( u, b, i + di, j + dj, inactive, p, params );
                const Scalar weight =
                    1.0 / ( di * di * dx * dx + dj * dj * dy * dy );
                for ( int c = 0; c < 4; ++c )
                    extrapolated[c] += weight * p[c];
                weights += weight;
            }
    if ( weights == 0.0 )
        return true;
    for ( int c = 0; c < 4; ++c )
        extrapolated[c] /= weights;
    Scalar physical[4];
    phasePrimitive( u, b, i, j, 1 - inactive, physical, params );
    const auto normal = outwardNormal( u, b, i, j, dx, dy );
    const Scalar jump =
        params.surface_tension > 0
            ? params.surface_tension * curvature( u, b, i, j, dx, dy, radius )
            : 0;
    const auto star = solveInterface( inactive == 0 ? extrapolated : physical,
                                      inactive == 1 ? extrapolated : physical,
                                      normal, jump, params );
    if ( !star.valid )
        return false;
    const auto material = inactive == 0 ? params.liquid : params.gas;
    const Scalar pressure =
        inactive == 0 ? star.liquid_pressure : star.gas_pressure;
    const Scalar un = extrapolated[1] * normal[0] + extrapolated[2] * normal[1];
    extrapolated[0] = starDensity( extrapolated, pressure, material );
    extrapolated[1] += ( star.normal_velocity - un ) * normal[0];
    extrapolated[2] += ( star.normal_velocity - un ) * normal[1];
    extrapolated[3] = pressure;
    Scalar q[4];
    Phase::primToCons( extrapolated, q, material );
    if ( !hydro::isAdmissibleState<Phase>( q, material ) )
        return false;
    for ( int c = 0; c < 4; ++c )
        u( b, i, j, inactive * 4 + c ) = q[c];
    return true;
}

//! A failed Riemann problem takes precedence over invalid cell averages.
enum PhaseError : int
{
    invalid_extension = 1,
    invalid_material = 2
};

//! Reconstruct the local interface and test both material states. Only
//! physical donors are read in adjacent cells, so extensions are independent.
template <class Field>
struct PhaseExtension
{
    typename Field::FieldValues u;
    Kokkos::View<Scalar**, Kokkos::LayoutRight, typename Field::FieldMemory>
        spacing;
    M::Params params;
    int ng, width;
    int* phase_error;
    Kokkos::View<const int*, typename Field::FieldMemory> radial;

    KOKKOS_INLINE_FUNCTION void operator()( int b, int i, int j,
                                            int& bad ) const
    {
        const Scalar dx = spacing( b, 0 ), dy = spacing( b, 1 );
        const Scalar phi = u( b, i, j, M::ConservedIndex::phi );
        const Scalar gx = ( u( b, i + 1, j, M::ConservedIndex::phi ) -
                            u( b, i - 1, j, M::ConservedIndex::phi ) ) /
                          ( 2.0 * dx );
        const Scalar gy = ( u( b, i, j + 1, M::ConservedIndex::phi ) -
                            u( b, i, j - 1, M::ConservedIndex::phi ) ) /
                          ( 2.0 * dy );
        const Scalar radius =
            radial.data() ? ( radial( b ) + j + 0.5 ) * dy : 0;
        u( b, i, j, M::ConservedIndex::alpha ) =
            liquidAreaFraction( phi, gx, gy, dx, dy, radius );
        if ( !extendGhostPhase( u, b, i, j, phi, dx, dy, params, radius,
                                width ) )
            bad |= invalid_extension;

        // Check both material states after the local extension. Neighbours
        // only read physical donors, so this needs no second mesh pass.
        if ( i >= ng && j >= ng && i < u.extent_int( 1 ) - ng &&
             j < u.extent_int( 2 ) - ng )
        {
            Scalar q[M::ncons()];
            for ( int c = 0; c < M::ncons(); ++c )
                q[c] = u( b, i, j, c );
            if ( !hydro::isAdmissibleState<M>( q, params ) )
                bad |= invalid_material;
        }
    }

    //! During replay only failing cells publish error bits on the device.
    KOKKOS_INLINE_FUNCTION void operator()( int b, int i, int j ) const
    {
        int bad = 0;
        ( *this )( b, i, j, bad );
        if ( bad )
            Kokkos::atomic_fetch_or( phase_error, bad );
    }
};

//! Ordinary execution reduces the same bits for the MPI exchange.
template <class Reconstruction, class Field, class Mesh>
int extendPhaseStates( Field& state, const Mesh& mesh, const M::Params& params,
                       const typename Field::ExecutionSpace& exec = {},
                       int* phase_error = nullptr )
{
    const auto u = state.view();
    const auto spacing =
        mesh.template blockCellSizes<typename Field::FieldMemory>();
    const int ni = u.extent_int( 1 ), nj = u.extent_int( 2 );
    const int ng = mesh.haloWidth();
    using Policy = Kokkos::MDRangePolicy<
        typename Field::ExecutionSpace, Kokkos::Rank<3>, Kokkos::IndexType<int>,
        Kokkos::Experimental::WorkItemProperty::HintLightWeight_t>;
    constexpr int width = std::max( 2, Reconstruction::requiredNumGhost() );
    const int margin = ng - width;
    if ( margin < width )
        throw std::invalid_argument(
            "Insufficient halo for sharp phase extension" );
    const Policy cells( exec, { 0, margin, margin },
                        { mesh.numLocalBlocks(), ni - margin, nj - margin } );
    const PhaseExtension<Field> extend{
        u, spacing, params, ng, width, phase_error, mesh.radialIndices() };
    if ( phase_error )
    {
        Kokkos::parallel_for( "sharp_ghost_states", cells, extend );
        return 0;
    }
    int invalid = 0;
    Kokkos::parallel_reduce( "sharp_ghost_states", cells, extend,
                             Kokkos::BOr<int>( invalid ) );
    return invalid;
}

//! Reconstruct each material on its own Euler stencil, including the
//! extended states. Only an interface face needs both numerical fluxes.
template <int Dir, class Reconstruction, class Field, class Faces, class Mesh>
void computeFlux( const Field& state, Faces& faces, const Mesh& mesh,
                  const M::Params& params, TimeStep dt,
                  const typename Field::ExecutionSpace& exec = {} )
{
    const auto owned = mesh.localGrid()->indexSpace(
        Cabana::Grid::Own(), Cabana::Grid::Face<Dir>(), Cabana::Grid::Local() );
    const auto u = state.view(), f = faces.template flux<Dir>().view();
    const auto counts = faces.limitCounts();
    const auto inv_dx =
        mesh.template blockInvCellSizes<typename Field::FieldMemory>();
    using Wave = riemann::RoeAverage<Phase, hydro::Adiabatic<Phase>>;
    using Riemann = std::conditional_t<
        std::same_as<Reconstruction, hydro::HybridCentralWeno>,
        riemann::AllSpeedHLLC<Phase>, riemann::HLLC<Phase, Wave>>;
    const auto physical =
        mesh.template physicalBoundaryMasks<typename Field::FieldMemory>();
    const auto phase_flux = [&]( int offset, const Phase::Params& material )
    {
        const Kokkos::pair<int, int> range{ offset,
                                            offset + M::phase_components };
        auto cells =
            Kokkos::subview( u, Kokkos::ALL, Kokkos::ALL, Kokkos::ALL, range );
        auto flux =
            Kokkos::subview( f, Kokkos::ALL, Kokkos::ALL, Kokkos::ALL, range );
        return finite_volume::EulerFace<Dir, Phase, Reconstruction, Riemann,
                                        decltype( cells ), decltype( flux ),
                                        decltype( counts ), decltype( inv_dx )>{
            cells,  flux, material, counts,
            inv_dx, dt,   physical, mesh.haloWidth() };
    };
    const auto liquid = phase_flux( 0, params.liquid );
    const auto gas = phase_flux( M::phase_components, params.gas );
    using FacesPolicy = Kokkos::MDRangePolicy<
        typename Field::ExecutionSpace, Kokkos::Rank<3>,
        Kokkos::Experimental::WorkItemProperty::HintLightWeight_t>;
    Kokkos::parallel_for(
        "sharp_phase_flux", FacesPolicy( exec, owned.min(), owned.max() ),
        KOKKOS_LAMBDA( int b, int i, int j ) {
            constexpr int di = Dir == 0, dj = Dir == 1;
            constexpr int n = M::phase_components;
            constexpr int phi = M::ConservedIndex::phi;
            const int il = i - di, jl = j - dj;
            const int left_phase = u( b, il, jl, phi ) >= 0.0 ? 0 : 1;
            const int right_phase = u( b, i, j, phi ) >= 0.0 ? 0 : 1;
            Scalar theta = 1;
            f( b, i, j, phi ) = 0;
            f( b, i, j, M::ConservedIndex::alpha ) = 0;
            for ( int phase = 0; phase < 2; ++phase )
            {
                const int offset = phase * n;
                if ( phase != left_phase && phase != right_phase )
                {
                    for ( int c = 0; c < n; ++c )
                        f( b, i, j, offset + c ) = 0;
                    continue;
                }
                const auto& phase_face = phase == 0 ? liquid : gas;
                theta = Kokkos::min( theta, phase_face.evaluate( b, i, j ) );
            }
            // An interface can limit two phase fluxes on one physical face.
            if ( theta < 1 )
                Kokkos::atomic_add( &counts( 1 ), 1ULL );
            if ( theta < 0 )
                Kokkos::atomic_add( &counts( 2 ), 1ULL );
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

template <class Reconstruction, class Field, class FaceFlux, class Mesh>
void computeRhs( Field& rhs, const Field& state, FaceFlux& faces,
                 const Mesh& mesh, const M::Params& params, TimeStep dt = 0,
                 const typename Field::ExecutionSpace& exec = {} )
{
    // Both phases are limited before restricting fine fluxes to coarse faces.
    computeFlux<0, Reconstruction>( state, faces, mesh, params, dt, exec );
    computeFlux<1, Reconstruction>( state, faces, mesh, params, dt, exec );
    faces.synchronize( exec );
    const auto radial = mesh.radialIndices();
    const auto u = state.view(), r = rhs.view();
    const auto fx = faces.template flux<0>().view(),
               fy = faces.template flux<1>().view();
    const auto spacing =
        mesh.template blockCellSizes<typename Field::FieldMemory>();
    const auto owned = mesh.localGrid()->indexSpace(
        Cabana::Grid::Own(), Cabana::Grid::Cell(), Cabana::Grid::Local() );
    using Cells = Kokkos::MDRangePolicy<
        typename Field::ExecutionSpace, Kokkos::Rank<3>,
        Kokkos::Experimental::WorkItemProperty::HintLightWeight_t>;
    Kokkos::parallel_for(
        "sharp_phase_rhs", Cells( exec, owned.min(), owned.max() ),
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
            const int offset = active * M::phase_components;
            const Scalar radius =
                radial.data() ? ( radial( b ) + j + 0.5 ) * dy : 0;
            if ( radial.data() )
            {
                Scalar primitive[4];
                phasePrimitive( u, b, i, j, active, primitive, params );
                for ( int c = offset; c < offset + M::phase_components; ++c )
                    r( b, i, j, c ) -=
                        ( 0.5 * ( fy( b, i, j + 1, c ) + fy( b, i, j, c ) ) -
                          ( c == offset + 2 ? primitive[3] : 0 ) ) /
                        radius;
            }
            const Scalar rho = u( b, i, j, offset );
            Scalar velocity[2] = { u( b, i, j, offset + 1 ) / rho,
                                   u( b, i, j, offset + 2 ) / rho };
            if ( Kokkos::abs( phi ) < 3.0 * Kokkos::fmax( dx, dy ) )
            {
                Scalar liquid[4], gas[4];
                phasePrimitive( u, b, i, j, 0, liquid, params );
                phasePrimitive( u, b, i, j, 1, gas, params );
                const auto normal = outwardNormal( u, b, i, j, dx, dy );
                const Scalar jump =
                    params.surface_tension > 0
                        ? params.surface_tension *
                              curvature( u, b, i, j, dx, dy, radius )
                        : 0;
                const auto star =
                    solveInterface( liquid, gas, normal, jump, params );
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
template <class Field, class Mesh>
void advanceDistance( Field& state, Field& stage, const Mesh& mesh,
                      const M::Params& params, int iteration,
                      const typename Field::ExecutionSpace& exec = {} )
{
    const auto u = state.view(), next = stage.view();
    // Only stage.phi is advanced here. Use the otherwise idle stage area
    // fraction to retain the original signs, including those in the halo.
    const auto original =
        Kokkos::subview( next, Kokkos::ALL, Kokkos::ALL, Kokkos::ALL,
                         static_cast<int>( M::ConservedIndex::alpha ) );
    using Policy = Kokkos::MDRangePolicy<
        typename Field::ExecutionSpace, Kokkos::Rank<3>,
        Kokkos::Experimental::WorkItemProperty::HintLightWeight_t>;
    if ( iteration == 0 )
        Kokkos::parallel_for(
            "sharp_distance_reference",
            Policy(
                exec, { 0, 0, 0 },
                { u.extent_int( 0 ), u.extent_int( 1 ), u.extent_int( 2 ) } ),
            KOKKOS_LAMBDA( int b, int i, int j ) {
                original( b, i, j ) = u( b, i, j, M::ConservedIndex::phi );
            } );
    const auto spacing =
        mesh.template blockCellSizes<typename Field::FieldMemory>();
    const auto owned = mesh.localGrid()->indexSpace(
        Cabana::Grid::Own(), Cabana::Grid::Cell(), Cabana::Grid::Local() );
    Kokkos::parallel_for(
        "sharp_distance_reinitialize", Policy( exec, owned.min(), owned.max() ),
        KOKKOS_LAMBDA( int b, int i, int j ) {
            constexpr int c = M::ConservedIndex::phi;
            const Scalar phi = u( b, i, j, c ), reference = original( b, i, j );
            const Scalar h = Kokkos::fmin( spacing( b, 0 ), spacing( b, 1 ) );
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
                const Scalar a = reference >= 0.0 ? Kokkos::fmax( back, 0.0 )
                                                  : Kokkos::fmin( back, 0.0 );
                const Scalar z = reference >= 0.0
                                     ? Kokkos::fmin( forward, 0.0 )
                                     : Kokkos::fmax( forward, 0.0 );
                norm2 += Kokkos::fmax( a * a, z * z );
            }
            const Scalar sign =
                reference / Kokkos::sqrt( reference * reference + h * h );
            next( b, i, j, c ) = phi - params.reinitialization_cfl * h * sign *
                                           ( Kokkos::sqrt( norm2 ) - 1.0 );
        } );
    Kokkos::parallel_for(
        "sharp_distance_commit", Policy( exec, owned.min(), owned.max() ),
        KOKKOS_LAMBDA( int b, int i, int j ) {
            u( b, i, j, M::ConservedIndex::phi ) =
                next( b, i, j, M::ConservedIndex::phi );
        } );
}

//! Each distance update needs the newly exchanged signs, including the
//! final exchange that restores the geometric fraction and phase extensions.
template <class Field, class Mesh, class Sync>
void reinitialize( Field& state, Field& stage, const Mesh& mesh,
                   const M::Params& params, Sync sync )
{
    sync( state );
    for ( int iteration = 0; iteration < params.reinitialization_steps;
          ++iteration )
    {
        advanceDistance( state, stage, mesh, params, iteration );
        sync( state );
    }
}

} // namespace sharp
} // namespace multiphase
} // namespace heliosk
#endif // end HELIOSK_MULTIPHASE_GHOST_FLUID_HPP

#include <algorithm>
#include <cmath>
#include <numbers>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "finite_volume/euler_flux.hpp"
#include "hydro/reconstruction/weno1.hpp"
#include "hydro/riemann/all_speed_hllc.hpp"

namespace heliosk::test::gas_flux
{
using Gas = model::EulerModel<model::eos::IdealGas>;
using P = Gas::PrimitiveIndex;
using C = Gas::ConservedIndex;
using Kinetic = riemann::KineticEnergyPreserving<Gas>;
using Entropy = riemann::EntropyStable<Gas>;
using AllSpeed = riemann::AllSpeedHLLC<Gas>;
using Hybrid = hydro::HybridCentralWeno;
constexpr Gas::Params gas{ 1.4 };
constexpr int n = Gas::ncons();

TEST_CASE(
    "Two-point flux preserves kinetic energy and satisfies the entropy balance",
    "[equation][entropy]" )
{
    const auto entropyVariables = []( const Scalar* p, Scalar* v )
    {
        const Scalar rho = p[P::rho], pressure = p[P::p];
        const Scalar s = std::log( pressure ) - gas.gamma * std::log( rho );
        v[C::rho] = ( gas.gamma - s ) / ( gas.gamma - 1 );
        for ( std::size_t d = 0; d < Dim; ++d )
        {
            v[C::rhou + d] = rho / pressure * p[P::u + d];
            v[C::rho] -= 0.5 * v[C::rhou + d] * p[P::u + d];
        }
        v[C::E] = -rho / pressure;
    };
    Scalar l[n]{}, r[n]{};
    l[P::rho] = 0.7;
    r[P::rho] = 1.2;
    l[P::p] = 3.8;
    r[P::p] = 1.5;
    for ( std::size_t d = 0; d < Dim; ++d )
    {
        l[P::u + d] = 1.5 - 0.7 * d;
        r[P::u + d] = -0.3 + 0.2 * d;
    }
    Scalar vl[n], vr[n];
    entropyVariables( l, vl );
    entropyVariables( r, vr );
    for ( int dir = 0; dir < static_cast<int>( Dim ); ++dir )
    {
        Scalar ec[n], es[n], reverse[n], physical[n], equal[n];
        Kinetic::solve( gas, l, r, dir, ec );
        Kinetic::solve( gas, r, l, dir, reverse );
        Entropy::solve( gas, l, r, dir, es );
        Entropy::solve( gas, l, l, dir, equal );
        Gas::fluxFromPrim( l, dir, physical, gas );
        Scalar production = 0, dissipative = 0;
        for ( int c = 0; c < n; ++c )
        {
            CHECK( reverse[c] == Catch::Approx( ec[c] ).margin( 1e-13 ) );
            CHECK( equal[c] == Catch::Approx( physical[c] ).margin( 1e-13 ) );
            production += ( vr[c] - vl[c] ) * ec[c];
            dissipative += ( vr[c] - vl[c] ) * es[c];
        }
        const Scalar potential =
            r[P::rho] * r[P::u + dir] - l[P::rho] * l[P::u + dir];
        CHECK( production == Catch::Approx( potential ).margin( 1e-13 ) );
        CHECK( dissipative < potential );
        for ( int d = 0; d < static_cast<int>( Dim ); ++d )
        {
            const Scalar advected =
                ec[C::rho] * 0.5 * ( l[P::u + d] + r[P::u + d] );
            const Scalar pressure = d == dir ? 0.5 * ( l[P::p] + r[P::p] ) : 0;
            CHECK( ec[C::rhou + d] ==
                   Catch::Approx( advected + pressure ).margin( 1e-13 ) );
        }
    }
    CHECK( math::logarithmicMean( 1, 1 + 1.e-11 ) ==
           Catch::Approx( 1 + 5.e-12 ).epsilon( 1.e-15 ) );
}

TEST_CASE( "Characteristic WENO resolves a contact and reproduces a linear "
           "acoustic field",
           "[equation][weno]" )
{
    Scalar p[6][n]{};
    for ( int s = 0; s < 6; ++s )
    {
        p[s][P::rho] = s < 3 ? 1 : 5;
        p[s][P::p] = 2;
        p[s][P::u] = s < 3 ? -0.25 : 0.25;
        p[s][P::u + 1] = 0.1;
    }
    Scalar l[n], r[n];
    hydro::CharacteristicWeno5Z::reconstruct<1, Gas>( p, gas, l, r );
    for ( int c = 0; c < n; ++c )
    {
        CHECK( l[c] == Catch::Approx( p[2][c] ).margin( 1e-12 ) );
        CHECK( r[c] == Catch::Approx( p[3][c] ).margin( 1e-12 ) );
    }
    CHECK( Hybrid::order<Gas>( p, gas, 0 ) == 3 );
    for ( int s = 0; s < 6; ++s )
        for ( int c = 0; c < n; ++c )
            p[s][c] = 1 + c + ( s - 2.5 ) * ( c + 1 ) * 0.01;
    hydro::CharacteristicWeno5Z::reconstruct<0, Gas>( p, gas, l, r );
    for ( int c = 0; c < n; ++c )
    {
        CHECK( l[c] == Catch::Approx( 1 + c ).margin( 1e-13 ) );
        CHECK( r[c] == Catch::Approx( 1 + c ).margin( 1e-13 ) );
    }
    CHECK( Hybrid::order<Gas>( p, gas, 0 ) == 6 );
    CHECK( Hybrid::order<Gas>( p, gas, 0.1 ) == 5 );
    CHECK( Hybrid::order<Gas>( p, gas, 0.2 ) == 3 );
    CHECK( Hybrid::order<Gas>( p, gas, 0.3 ) == 1 );

    // Cell averages of sin(x) about x = 0. Both traces tend to zero
    // with fifth order, so halving dx reduces their error by about 32.
    const auto traceError = []( int cells )
    {
        const Scalar dx = 2 * std::numbers::pi_v<Scalar> / cells;
        Scalar wave[6][n]{}, a[n], b[n];
        for ( int s = 0; s < 6; ++s )
        {
            wave[s][P::rho] = wave[s][P::p] = 1;
            wave[s][P::u] =
                ( std::cos( ( s - 3 ) * dx ) - std::cos( ( s - 2 ) * dx ) ) /
                dx;
        }
        hydro::CharacteristicWeno5Z::reconstruct<0, Gas>( wave, gas, a, b );
        return std::abs( a[P::u] ) + std::abs( b[P::u] );
    };
    CHECK( traceError( 32 ) / traceError( 64 ) > 31 );
}

TEST_CASE( "Six-point central differencing converges on a smooth velocity wave",
           "[equation][entropy]" )
{
    // At constant density the exact mass flux is the normal velocity.
    const auto error = []( int cells )
    {
        const Scalar dx = 2 * std::numbers::pi_v<Scalar> / cells;
        Scalar p[7][n]{};
        for ( int s = 0; s < 7; ++s )
        {
            p[s][P::rho] = p[s][P::p] = 1;
            p[s][P::u] = std::sin( ( s - 3 ) * dx );
        }
        Scalar l[n], r[n];
        riemann::centralFlux<Gas>( gas, p, 0, l );
        riemann::centralFlux<Gas>( gas, p + 1, 0, r );
        return std::abs( ( r[C::rho] - l[C::rho] ) / dx - 1 );
    };
    CHECK( error( 16 ) / error( 32 ) > 60 );
    CHECK( error( 32 ) / error( 64 ) > 62 );
}

TEST_CASE( "All-speed HLLC retains a stationary shear except near a shock",
           "[equation][riemann]" )
{
    Scalar l[n]{}, r[n]{};
    l[P::rho] = r[P::rho] = l[P::p] = r[P::p] = 1;
    l[P::u + 1] = 1;
    r[P::u + 1] = -1;
    Scalar flux[n], shock[n], speed;
    AllSpeed::solve( gas, l, r, 0, flux );
    CHECK( flux[C::rhou + 1] == 0 );
    AllSpeed::Shock::solve( gas, l, r, 0, shock );
    CHECK( shock[C::rhou + 1] > 0 );
    AllSpeed::solve( gas, l, r, 0, flux, speed, 0.15 );
    CHECK( flux[C::rhou + 1] == Catch::Approx( 0.5 * shock[C::rhou + 1] ) );
    AllSpeed::solve( gas, l, r, 0, flux, speed, 0.4 );
    CHECK( flux[C::rhou + 1] == shock[C::rhou + 1] );
    r[P::p] = 20;
    AllSpeed::solve( gas, l, r, 0, flux );
    AllSpeed::Shock::solve( gas, l, r, 0, shock );
    for ( int c = 0; c < n; ++c )
        CHECK( flux[c] == shock[c] );
}

TEST_CASE(
    "All-speed momentum dissipation scales quadratically with Mach number",
    "[equation][riemann]" )
{
    const auto pressureRise = []( Scalar u )
    {
        Scalar l[n]{}, r[n]{}, flux[n];
        l[P::rho] = r[P::rho] = l[P::p] = r[P::p] = 1;
        l[P::u] = u;
        r[P::u] = -u;
        AllSpeed::solve( gas, l, r, 0, flux );
        return flux[C::rhou] - 1;
    };
    CHECK( pressureRise( 0.002 ) / pressureRise( 0.001 ) ==
           Catch::Approx( 4 ).epsilon( 1.e-3 ) );
}

TEST_CASE( "A pressure jump across a transverse row damps odd-even shear",
           "[equation][riemann]" )
{
    // A slice through an aligned shock. Both cells at the x face have
    // equal pressure, only the upper y neighbor exposes the shock.
    using Plane = Kokkos::View<Scalar****, Kokkos::HostSpace>;
    using Counts = Kokkos::View<unsigned long long*, Kokkos::HostSpace>;
    Plane state( "state", 1, 6, 3, n ), flux( "flux", 1, 6, 3, n );
    const finite_volume::EulerFace<0, Gas, Hybrid, AllSpeed, Plane, Plane,
                                   Counts, std::nullptr_t>
        face{ state, flux, gas, {}, nullptr, 0 };
    for ( int i = 0; i < 6; ++i )
        for ( int j = 0; j < 3; ++j )
        {
            Scalar p[n]{}, q[n];
            p[P::rho] = 1;
            p[P::u + 1] = i < 3 ? 1 : -1;
            p[P::p] = 1;
            Gas::primToCons( p, q, gas );
            for ( int c = 0; c < n; ++c )
                state( 0, i, j, c ) = q[c];
        }
    face( 0, 3, 1 );
    CHECK( flux( 0, 3, 1, C::rhou + 1 ) ==
           Catch::Approx( 0 ).margin( 1.e-13 ) );
    state( 0, 3, 2, C::E ) += 9 / ( gas.gamma - 1 );
    face( 0, 3, 1 );
    CHECK( flux( 0, 3, 1, C::rhou + 1 ) > 1 );
}

TEST_CASE( "Central fluxes close at physical faces and cross block interfaces "
           "unchanged",
           "[equation][boundary]" )
{
    using Plane = Kokkos::View<Scalar****, Kokkos::HostSpace>;
    using Counts = Kokkos::View<unsigned long long*, Kokkos::HostSpace>;
    Kokkos::View<int**, Kokkos::LayoutRight, Kokkos::HostSpace> physical(
        "physical_faces", 1, 4 );
    constexpr int ng = 3, cells = 8;
    Plane state( "state", 1, cells + 2 * ng, 3, n );
    const finite_volume::EulerFace<0, Gas, Hybrid, AllSpeed, Plane, Plane,
                                   Counts, std::nullptr_t>
        hybrid{ state, {}, gas, {}, nullptr, 0, physical, ng };
    const finite_volume::EulerFace<0, Gas, hydro::Weno1, Kinetic, Plane, Plane,
                                   Counts, std::nullptr_t>
        two_point{ state, {}, gas, {}, nullptr, 0, physical, ng };
    Scalar p[6][n]{}, q[n], flux[n], central[n], upwind[n], l[n], r[n];
    for ( int s = 0; s < 6; ++s )
    {
        p[s][P::rho] = 1 + 0.001 * std::min( s, 3 );
        p[s][P::u] = 0.2;
        p[s][P::p] = 1;
    }
    Gas::primToCons( p[0], q, gas );
    for ( int i = 0; i < state.extent_int( 1 ); ++i )
        for ( int j = 0; j < 3; ++j )
            for ( int c = 0; c < n; ++c )
                state( 0, i, j, c ) = q[c];
    riemann::centralFlux<Gas>( gas, p, 0, central );
    hydro::reconstructCharacteristics<hydro::Weno3Z, 0, Gas>( p + 1, gas, l,
                                                              r );
    AllSpeed::solve( gas, l, r, 0, upwind );
    REQUIRE( std::abs( upwind[C::rho] - central[C::rho] ) > 1.e-7 );
    hybrid.inviscidFlux( p, 0, ng + cells, 1, 0, flux );
    CHECK( flux[C::rho] == central[C::rho] );
    physical( 0, 1 ) = 1;
    for ( int d = 0; d <= 3; ++d )
    {
        hybrid.inviscidFlux( p, 0, ng + cells - d, 1, 0, flux );
        CHECK( flux[C::rho] == ( d < 3 ? upwind[C::rho] : central[C::rho] ) );
    }
    Scalar pair[2][n];
    for ( int c = 0; c < n; ++c )
    {
        pair[0][c] = p[2][c];
        pair[1][c] = p[3][c];
    }
    Kinetic::solve( gas, pair[0], pair[1], 0, central );
    Entropy::solve( gas, pair[0], pair[1], 0, upwind );
    two_point.inviscidFlux( pair, 0, ng, 1, 0, flux );
    CHECK( flux[C::rho] == central[C::rho] );
    physical( 0, 0 ) = 1;
    for ( int d = 0; d <= 4; ++d )
    {
        const Scalar ramp = 1 - d / 4.0;
        two_point.inviscidFlux( pair, 0, ng + d, 1, 0, flux );
        CHECK(
            flux[C::rho] ==
            Catch::Approx( central[C::rho] +
                           ramp * ramp * ( upwind[C::rho] - central[C::rho] ) )
                .epsilon( 1.e-14 ) );
    }
}
} // namespace heliosk::test::gas_flux

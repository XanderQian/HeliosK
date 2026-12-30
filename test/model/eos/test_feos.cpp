//---------------------------------------------------------------------------//
/*!
  \file test_feos.cpp
  \brief Thermodynamic and device inversion tests for equilibrium Sn.
*/
#include "model/eos/feos.hpp"
#include "model/euler_model.hpp"
#include "physics/physical_constants.hpp"

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <vector>

namespace tin_test
{
using heliosk::Scalar;
using heliosk::model::eos::Feos;
using Euler = heliosk::model::EulerModel<Feos>;

static_assert( heliosk::model::eos::EquationOfState<Feos> );
static_assert( heliosk::model::PhysicalModel<Euler> );

Feos::Params tin()
{
    static const auto p =
        Feos::load( ( std::filesystem::path( __FILE__ ).parent_path() /
                      "../../../data/feos/sn_pte.bin" )
                        .string() );
    return p;
}

//---------------------------------------------------------------------------//
TEST_CASE( "FEOS rejects oversized and truncated tables before allocation",
           "[model][eos][feos]" )
{
    const auto stamp =
        std::chrono::steady_clock::now().time_since_epoch().count();
    const auto path = std::filesystem::temp_directory_path() /
                      ( "test_heliosk_feos_header_" + std::to_string( stamp ) );
    for ( std::uint32_t n : { UINT32_MAX, 32u } )
    {
        std::ofstream out( path, std::ios::binary );
        out.write( "SnPTE01", 8 );
        out.write( reinterpret_cast<const char*>( &n ), sizeof( n ) );
        out.write( reinterpret_cast<const char*>( &n ), sizeof( n ) );
        out.close();
        REQUIRE( out.good() );
        CHECK_THROWS_AS( Feos::load( path.string() ), std::runtime_error );
        std::filesystem::remove( path );
    }
}

//---------------------------------------------------------------------------//
TEST_CASE( "FEOS tin covers the liquid, critical point and hot plasma",
           "[model][eos][feos]" )
{
    const auto p = tin();
    REQUIRE( Feos::valid( p ) );
    CHECK_FALSE( Feos::valid( {} ) );
    constexpr Scalar rho = 6900, t = 505;
    const Scalar pressure = Feos::pressureAtTemperature( rho, t, p );
    CHECK( pressure == Catch::Approx( 99.15 ).margin( 1.0 ) );
    CHECK( std::sqrt( Feos::soundSpeedSquared( rho, pressure, p ) ) ==
           Catch::Approx( 2467 ).epsilon( 0.01 ) );
    CHECK( Feos::vaporFraction( rho, t, p ) == 0 );
    CHECK( Feos::meanCharge( rho, t, p ) ==
           Catch::Approx( 3.519 ).epsilon( 0.001 ) );
    CHECK( Feos::criticalTemperature( p ) ==
           Catch::Approx( 5505 ).margin( 1.0 ) );
    CHECK( Feos::criticalDensity( p ) == Catch::Approx( 599.5 ).margin( 1.0 ) );
    CHECK( Feos::criticalPressure( p ) ==
           Catch::Approx( 68.85e6 ).epsilon( 0.001 ) );
    constexpr Scalar hot =
        50 * heliosk::physics::elementary_charge / heliosk::physics::boltzmann;
    CHECK( Feos::maximumTemperature( p ) > hot );
    CHECK( Feos::meanCharge( rho, hot, p ) ==
           Catch::Approx( 8.798 ).epsilon( 0.001 ) );
    CHECK( Feos::meanCharge( 1.e-5, hot, p ) ==
           Catch::Approx( 15.164 ).epsilon( 0.001 ) );
    const Scalar cold =
        rho * Feos::specificEnergy( rho, Feos::minimumTemperature( p ), p );
    CHECK( Feos::inRange( rho, cold, p ) );
    CHECK_FALSE( Feos::inRange( rho, cold - 1, p ) );
    CHECK_FALSE(
        Feos::inRange( rho, std::numeric_limits<Scalar>::infinity(), p ) );
    CHECK_FALSE( Feos::inRange( 0, cold, p ) );
}

//---------------------------------------------------------------------------//
TEST_CASE(
    "Maxwell coexistence has constant pressure and the volume lever rule",
    "[model][eos][feos]" )
{
    const auto p = tin();
    constexpr Scalar t = 3000, dense = 4000, dilute = 2;
    const Scalar pressure = Feos::pressureAtTemperature( dense, t, p );
    CHECK( pressure == Catch::Approx( 183301.59 ).epsilon( 1.e-5 ) );
    const Scalar vapor = Feos::specificEnergy( dilute, t, p );
    const Scalar liquid = Feos::specificEnergy( dense, t, p );
    REQUIRE( vapor - liquid > 1.e6 );
    for ( const Scalar f : { 0.01, 0.25, 0.75, 1. } )
    {
        const Scalar rho = 1.0 / ( ( 1 - f ) / dense + f / dilute );
        CAPTURE( f, rho );
        CHECK( Feos::pressureAtTemperature( rho, t, p ) == pressure );
        CHECK(
            Feos::specificEnergy( rho, t, p ) ==
            Catch::Approx( ( 1 - f ) * liquid + f * vapor ).epsilon( 1.e-11 ) );
        CHECK( Feos::vaporFraction( rho, t, p ) > 0 );
        CHECK( Feos::vaporFraction( rho, t, p ) < 1 );
    }

    // The isochoric heat capacity is the slope used by the energy update.
    constexpr Scalar dt = 1.e-3, mid = 3021.37;
    const Scalar derivative = ( Feos::specificEnergy( 7.2, mid + dt, p ) -
                                Feos::specificEnergy( 7.2, mid - dt, p ) ) /
                              ( 2 * dt );
    CHECK( Feos::heatCapacity( 7.2, mid, p ) ==
           Catch::Approx( derivative ).epsilon( 1.e-8 ) );
}

//---------------------------------------------------------------------------//
TEST_CASE( "FEOS clips interpolation at both moving saturation densities",
           "[model][eos][feos][maxwell]" )
{
    const auto p = tin();
    // The 3001 K isotherm crosses a density cell on each side of the dome.
    constexpr Scalar t = 3001.;
    const Scalar pressure = Feos::pressureAtTemperature( 4000., t, p );
    for ( const Scalar rho : { 0.78, 2., 4590. } )
    {
        CAPTURE( rho );
        CHECK( Feos::vaporFraction( rho, t, p ) > 0 );
        CHECK( Feos::vaporFraction( rho, t, p ) < 1 );
        CHECK( Feos::pressureAtTemperature( rho, t, p ) == pressure );
    }
    CHECK( Feos::pressureAtTemperature( 0.773, t, p ) < pressure );
    CHECK( Feos::pressureAtTemperature( 4600, t, p ) > pressure );
    CHECK( Feos::pressureAtTemperature( Feos::criticalDensity( p ),
                                        Feos::criticalTemperature( p ), p ) ==
           Catch::Approx( Feos::criticalPressure( p ) ).epsilon( 1.e-13 ) );
}

//---------------------------------------------------------------------------//
TEST_CASE( "Radiation exchange crosses the Maxwell dome independently of the "
           "energy datum",
           "[model][eos][feos][maxwell][radiation]" )
{
    const auto p = tin();
    // Shift the specific energies and the intercept of each cached
    // Maxwell line e=A+B/rho together in a private host copy.
    constexpr Scalar datum = 1.e5;
    constexpr int quantities = 5;
    const int states = ( p.nr + 1 ) * p.nt;
    std::vector<Scalar> table( p.host, p.states() + quantities * states + 4 );
    auto shifted = p;
    shifted.host = table.data();
    for ( int k = 0; k < states; ++k )
        table[p.states() - p.host + quantities * k + 1] += datum;

    // The trial temperature differs from both the initial state and the
    // root. Include heating and cooling across the latent heat interval,
    // both moving saturation boundaries and the critical isotherm.
    constexpr Scalar trial = 4100.;
    for ( Scalar rho : { 0.773, 0.78, 2., 4590., 4600., 595., 605.,
                         Feos::criticalDensity( p ) } )
        for ( Scalar target :
              { 3001., 5503., Feos::criticalTemperature( p ), 6000. } )
        {
            const Scalar start = target < trial ? 6000. : 505.;
            const Scalar initial = rho * Feos::specificEnergy( rho, start, p );
            const Scalar final = rho * Feos::specificEnergy( rho, target, p );
            const Scalar tangent = rho * Feos::heatCapacity( rho, trial, p );
            const Scalar gain =
                ( final - initial ) + tangent * ( target - trial );
            CAPTURE( rho, target, tangent );
            CHECK( Feos::exchangeTemperature( rho, initial, final - initial,
                                              trial, 0., p ) ==
                   Catch::Approx( target ).epsilon( 1.e-11 ) );
            CHECK( Feos::exchangeTemperature( rho, initial, gain, trial,
                                              tangent, p ) ==
                   Catch::Approx( target ).epsilon( 1.e-11 ) );
            CHECK( Feos::exchangeTemperature( rho, initial + rho * datum, gain,
                                              trial, tangent, shifted ) ==
                   Catch::Approx( target ).epsilon( 1.e-11 ) );
        }
}

//---------------------------------------------------------------------------//
TEST_CASE( "FEOS exchange rejects unbracketed temperatures without clipping",
           "[model][eos][feos][radiation]" )
{
    const auto p = tin();
    constexpr Scalar rho = 6900;
    const Scalar low = Feos::minimumTemperature( p );
    const Scalar high = Feos::maximumTemperature( p );
    const Scalar cold = rho * Feos::specificEnergy( rho, low, p );
    const Scalar hot = rho * Feos::specificEnergy( rho, high, p );
    CHECK( Feos::exchangeTemperature( rho, cold, 0., low, 0., p ) == low );
    CHECK( Feos::exchangeTemperature( rho, hot, 0., high, 1., p ) == high );
    CHECK(
        std::isnan( Feos::exchangeTemperature( rho, cold, -1., low, 1., p ) ) );
    CHECK(
        std::isnan( Feos::exchangeTemperature( rho, hot, 1., high, 0., p ) ) );
    CHECK(
        std::isnan( Feos::exchangeTemperature( rho, cold, 0., low, -1., p ) ) );
    CHECK(
        std::isnan( Feos::exchangeTemperature( 0., cold, 0., low, 1., p ) ) );
    CHECK( std::isnan( Feos::exchangeTemperature(
        rho, cold, std::numeric_limits<Scalar>::infinity(), low, 1., p ) ) );
}

//---------------------------------------------------------------------------//
TEST_CASE( "FEOS acoustic speed follows the isentropic pressure derivative",
           "[model][eos][feos][maxwell]" )
{
    const auto p = tin();
    // Move along de = p drho/rho^2, independently of the EOS interpolator's
    // analytic derivatives. Include both pure phases, mixture, and Tc edges.
    const auto check = [&]( Scalar rho, Scalar t )
    {
        CAPTURE( rho, t );
        const Scalar e = Feos::specificEnergy( rho, t, p );
        const Scalar pressure = Feos::pressure( rho, rho * e, p );
        const auto isentrope = [&]( Scalar dr )
        {
            const Scalar energy =
                ( rho + dr ) * ( e + dr * pressure / ( rho * rho ) );
            return Feos::pressure( rho + dr, energy, p );
        };
        const Scalar h = 2.e-6 * rho;
        const Scalar c2 = ( isentrope( h ) - isentrope( -h ) ) / ( 2 * h );
        REQUIRE( c2 > 0 );
        CHECK( Feos::soundSpeedSquared( rho, pressure, p ) ==
               Catch::Approx( c2 ).epsilon( 2.e-6 ) );
        CHECK( Feos::soundSpeedSquaredAtTemperature( rho, t, p ) ==
               Catch::Approx( c2 ).epsilon( 2.e-6 ) );
    };
    for ( const Scalar rho : { 0.773, 0.78, 4590., 4600. } )
        check( rho, 3001. );
    for ( const Scalar rho : { 595., 605., 639. } )
        check( rho, 5503. );
    check( 605., 5505. );
}

//---------------------------------------------------------------------------//
TEST_CASE( "FEOS isochores are monotone and invertible in every table cell",
           "[model][eos][feos]" )
{
    const auto p = tin();
    int failures = 0;
    Kokkos::parallel_reduce(
        "tin_equilibrium_inverse", ( p.nr - 1 ) * ( p.nt - 1 ),
        KOKKOS_LAMBDA( int k, int& failed ) {
            const int i = k / ( p.nt - 1 ), j = k % ( p.nt - 1 );
            const Scalar rho =
                0.63 * p.density()[i] + 0.37 * p.density()[i + 1];
            const Scalar low = p.temperature()[j],
                         high = p.temperature()[j + 1];
            const Scalar t = 0.29 * low + 0.71 * high;
            const Scalar rho_e = rho * Feos::specificEnergy( rho, t, p );
            const Scalar pressure = Feos::pressure( rho, rho_e, p );
            const Scalar back = Feos::temperature( rho, rho_e, p );
            const Scalar energy = Feos::internalEnergy( rho, pressure, p );
            const Scalar tangent = rho * Feos::heatCapacity( rho, t, p );
            const Scalar exchange = Feos::exchangeTemperature(
                rho, rho_e, tangent * ( t - low ), low, tangent, p );
            if ( !( Feos::inRange( rho, rho_e, p ) &&
                    pressure > Feos::pressureAtTemperature( rho, low, p ) &&
                    pressure < Feos::pressureAtTemperature( rho, high, p ) &&
                    Feos::pressureAtTemperature( p.density()[i], t, p ) <=
                        Feos::pressureAtTemperature( p.density()[i + 1], t,
                                                     p ) &&
                    tangent > 0 && Kokkos::abs( exchange - t ) < 1.e-11 * t &&
                    Feos::soundSpeedSquaredAtTemperature( rho, t, p ) > 0 &&
                    Kokkos::abs( back - t ) < 1.e-11 * t &&
                    Kokkos::abs( energy - rho_e ) < 1.e-11 * rho_e ) )
                ++failed;
        },
        failures );
    CHECK( failures == 0 );
}

//---------------------------------------------------------------------------//
TEST_CASE( "Euler preserves kinetic and FEOS thermal energy on a cold plateau",
           "[model][eos][feos]" )
{
    const auto p = tin();
    using C = Euler::ConservedIndex;
    using P = Euler::PrimitiveIndex;
    constexpr Scalar rho = 1000, velocity = 560;
    Scalar state[Euler::ncons()]{}, back[Euler::ncons()]{},
        prim[Euler::nprim()]{};
    state[C::rho] = rho;
    state[C::rhou] = rho * velocity;
    state[C::E] = rho * ( Feos::specificEnergy( rho, 531.4, p ) +
                          0.5 * velocity * velocity );
    Euler::consToPrim( state, prim, p );
    CHECK( prim[P::p] > 0 );
    CHECK( prim[P::p] < 1.e-15 );
    Euler::primToCons( prim, back, p );
    CHECK( back[C::E] == Catch::Approx( state[C::E] ).epsilon( 1.e-14 ) );
}
} // namespace tin_test

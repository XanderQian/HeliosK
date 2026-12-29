#include "laser/energy_deposition.hpp"
#include "laser/optics.hpp"
#include "solver/compressible_scheme.hpp"
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <filesystem>
#include <fstream>

namespace heliosk
{
namespace test
{
struct OpticalDomain
{
    using Mesh = FlowMesh;
    using Field = ConservedField;
    EOSParams params{};
    laser::LaserConfig config;
    Mesh mesh;
    Field state;
    Scalar fraction;
    Scalar temperature = 1.0e6;

    static Mesh makeMesh( bool adaptive, int nx = 16, int ny = 4,
                          Scalar y_length = 8.0e-6 )
    {
        std::array<Scalar, Dim> low{}, high;
        high.fill( 8.0e-6 );
        high[0] = 16.0e-6;
        high[1] = y_length;
        std::array<int, Dim> cells, block;
        cells.fill( 4 );
        cells[0] = nx;
        cells[1] = ny;
        block.fill( 4 );
        block[0] = 8;
        std::array<bool, Dim> periodic, refine{};
        periodic.fill( true );
        refine[0] = true;
        Mesh mesh( MPI_COMM_WORLD, low, high, cells, periodic,
                   ReconstructorType::requiredNumGhost(), adaptive ? 1 : 0,
                   block, refine );
        if ( adaptive )
        {
            std::vector<Cabana::Grid::RefineFlag> flags(
                mesh.numLocalBlocks(), Cabana::Grid::RefineFlag::Keep );
            for ( int b = 0; b < mesh.numLocalBlocks(); ++b )
                if ( mesh.globalGrid()->localLeaf( b ).coord[0] == 0 )
                    flags[b] = Cabana::Grid::RefineFlag::Refine;
            mesh.adapt( flags, 0 );
        }
        return mesh;
    }

    OpticalDomain( Scalar density_fraction, bool adaptive = false, int nx = 16,
                   int ny = 4, Scalar y_length = 8.0e-6 )
        : mesh( makeMesh( adaptive, nx, ny, y_length ) )
        , state( "optical_test_state", mesh.localGrid() )
        , fraction( density_fraction )
    {
        config.enabled = true;
        config.max_steps_per_launch = 2; // Force repeated compaction/migration.
        config.coulomb_log_model = laser::CoulombLog::Spitzer;
        config.cell_wall_thickness_frac = 1.0e-10;
        laser::Pulse pulse;
        pulse.type = "flat_top";
        pulse.start = 0.0;
        pulse.end = 1.0;
        pulse.peak_power = 1.0e8;
        config.pulses.push_back( pulse );
        laser::Beam beam;
        beam.wavelength = 1.0e-6;
        beam.num_rays = 8;
        beam.grid_type = Dim == 2 ? "uniform_1d" : "radial";
        beam.lens_position.fill( 4.0e-6 );
        beam.target_position.fill( 4.0e-6 );
        beam.lens_position[0] = -1.0e-6;
        beam.target_position[0] = 16.0e-6;
        beam.lens_semi_axes.fill( 1.0e-6 );
        beam.target_semi_axes.fill( 1.0e-6 );
        config.beams.push_back( beam );
        const Scalar ne = fraction * laser::criticalDensity( beam.wavelength );
        Scalar prim[ModelType::PrimitiveIndex::nprim]{},
            cons[ModelType::ConservedIndex::ncons];
        const Scalar ni = ne / config.plasma.ionization_Z;
        // A density-free medium is used only for frozen optical validation.
        prim[ModelType::PrimitiveIndex::rho] =
            ni * config.plasma.atomic_mass_A * physics::atomic_mass;
        prim[ModelType::PrimitiveIndex::p] =
            ( 1.0 + config.plasma.ionization_Z ) * ni * physics::boltzmann *
            temperature;
        ModelType::primToCons( prim, cons, params );
        auto h = Kokkos::create_mirror_view( state.view() );
        const int ng = mesh.haloWidth();
        for ( int b = 0; b < mesh.numLocalBlocks(); ++b )
            for ( int i = 0; i < mesh.blockCells()[0] + 2 * ng; ++i )
                for ( int j = 0; j < mesh.blockCells()[1] + 2 * ng; ++j )
                    for ( int k = 0;
                          k < ( Dim == 3 ? mesh.blockCells()[Dim - 1] + 2 * ng
                                         : 1 );
                          ++k )
                        for ( int c = 0; c < ModelType::ConservedIndex::ncons;
                              ++c )
                            mesh::component( h, b, i, j, k, c ) = cons[c];
        Kokkos::deep_copy( state.view(), h );
    }
};
} // namespace test
} // namespace heliosk

using namespace heliosk;

TEST_CASE( "Vacuum rays cross MPI and AMR without deposition or loss",
           "[laser][mpi][amr]" )
{
    test::OpticalDomain d( 0.0, true );
    laser::EnergyDeposition laser( d.config );
    const auto a = laser.trace( d.state, d.mesh, d.params, 0.0, 1.0e-12 );
    CHECK( a.input == Catch::Approx( 1.0e8 ) );
    CHECK( a.deposited == 0.0 );
    CHECK( a.escaped == Catch::Approx( a.input ).epsilon( 1.0e-12 ) );
    CHECK( a.relative_error < 1.0e-12 );
}

TEST_CASE( "Unilluminated laser source does not shrink the fluid timestep",
           "[laser][mpi][timestep]" )
{
    test::OpticalDomain d( 0.1 );
    d.config.pulses[0].peak_power = 0.0;
    laser::EnergyDeposition heating( d.config );
    heating.deposit( d.state, d.mesh, d.params, 0.0, 1.0e-12, 1,
                     []( auto& ) {} );
    CHECK( heating.limitDt( d.state, d.mesh, d.params, 1.0e-12, 1.0e-11 ) ==
           Catch::Approx( 1.0e-11 ) );
}

TEST_CASE( "Uniform plasma agrees with Beer attenuation on uniform and "
           "adaptive meshes",
           "[laser][mpi][amr]" )
{
    for ( bool adaptive : { false, true } )
    {
        test::OpticalDomain d( 0.2, adaptive );
        laser::EnergyDeposition laser( d.config );
        const auto a = laser.trace( d.state, d.mesh, d.params, 0.0, 1.0e-12 );
        const Scalar ne = d.fraction * laser::criticalDensity( 1.0e-6 );
        const Scalar logl = laser::coulombLog(
            ne, d.temperature, d.config.plasma.ionization_Z,
            2.0 * physics::pi * physics::light_speed / 1.0e-6,
            d.config.coulomb_log_model, d.config.coulomb_log_min );
        const Scalar nu = d.fraction * laser::collisionFrequency(
                                           ne, d.temperature,
                                           d.config.plasma.ionization_Z, logl );
        const Scalar transit =
            16.0e-6 / ( physics::light_speed * std::sqrt( 1.0 - d.fraction ) );
        const Scalar absorbed = -std::expm1( -nu * transit );
        CHECK( a.deposited / a.input ==
               Catch::Approx( absorbed ).epsilon( 2.0e-7 ) );
        CHECK( a.relative_error < 1.0e-12 );
    }
}

TEST_CASE(
    "Source coupling conserves mass and momentum and deposits audited energy",
    "[laser][mpi][coupling]" )
{
    test::OpticalDomain d( 0.2 );
    d.config.coupling = "strang_midpoint";
    laser::EnergyDeposition laser( d.config );
    auto before = Kokkos::create_mirror( d.state.view() );
    Kokkos::deep_copy( before, d.state.view() );
    const Scalar dt = 1.0e-12;
    laser.deposit( d.state, d.mesh, d.params, 0.0, dt, 1,
                   []( test::OpticalDomain::Field& field )
                   { field.fillGhosts(); } );
    auto after = Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(),
                                                      d.state.view() );
    const int ng = d.mesh.haloWidth();
    Scalar local = 0.0;
    for ( int b = 0; b < d.mesh.numLocalBlocks(); ++b )
    {
        Scalar volume = 1.0;
        for ( std::size_t axis = 0; axis < Dim; ++axis )
            volume *= d.mesh.cellSize(
                d.mesh.globalGrid()->localLeaf( b ).level, axis );
        for ( int i = ng; i < ng + d.mesh.blockCells()[0]; ++i )
            for ( int j = ng; j < ng + d.mesh.blockCells()[1]; ++j )
                for ( int k = Dim == 3 ? ng : 0;
                      k < ( Dim == 3 ? ng + d.mesh.blockCells()[Dim - 1] : 1 );
                      ++k )
                {
                    for ( int c = 0; c < ModelType::ConservedIndex::E; ++c )
                        CHECK( mesh::component( after, b, i, j, k, c ) ==
                               mesh::component( before, b, i, j, k, c ) );
                    local +=
                        volume *
                        ( mesh::component( after, b, i, j, k,
                                           ModelType::ConservedIndex::E ) -
                          mesh::component( before, b, i, j, k,
                                           ModelType::ConservedIndex::E ) );
                }
    }
    Scalar global;
    MPI_Allreduce( &local, &global, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD );
    CHECK(
        global ==
        Catch::Approx( laser.lastAudit().deposited * dt ).epsilon( 1.0e-7 ) );
}

namespace heliosk
{
namespace test
{
//! Manufactured optical media; these tests intentionally freeze hydrodynamics.
void fillOpticalProfile( OpticalDomain& d, bool quadratic )
{
    auto h = Kokkos::create_mirror( d.state.view() );
    const int ng = d.mesh.haloWidth();
    const Scalar nc = laser::criticalDensity( 1.0e-6 );
    d.temperature = quadratic ? 1.0e10 : 1.0e7;
    d.config.coulomb_log_min =
        20.0; // Constant ln Lambda for the Kruer solution.
    for ( int b = 0; b < d.mesh.numLocalBlocks(); ++b )
    {
        const auto& leaf = d.mesh.globalGrid()->localLeaf( b );
        const auto low = d.mesh.globalGrid()->blockLowCorner( leaf );
        for ( int i = 0; i < d.mesh.blockCells()[0] + 2 * ng; ++i )
            for ( int j = 0; j < d.mesh.blockCells()[1] + 2 * ng; ++j )
                for ( int k = 0;
                      k <
                      ( Dim == 3 ? d.mesh.blockCells()[Dim - 1] + 2 * ng : 1 );
                      ++k )
                {
                    const Scalar x =
                        low[0] +
                        ( i - ng + 0.5 ) * d.mesh.cellSize( leaf.level, 0 );
                    const Scalar y =
                        low[1] +
                        ( j - ng + 0.5 ) * d.mesh.cellSize( leaf.level, 1 );
                    const Scalar fraction =
                        quadratic
                            ? 0.1 + 0.1 * std::pow( ( y - 4.0e-6 ) / 4.0e-6, 2 )
                            : std::max( 1.0e-10, 1.2 * x / 16.0e-6 );
                    const Scalar ni =
                        fraction * nc / d.config.plasma.ionization_Z;
                    Scalar p[ModelType::PrimitiveIndex::nprim]{},
                        c[ModelType::ConservedIndex::ncons];
                    p[ModelType::PrimitiveIndex::rho] =
                        ni * d.config.plasma.atomic_mass_A *
                        physics::atomic_mass;
                    p[ModelType::PrimitiveIndex::p] =
                        ( 1.0 + d.config.plasma.ionization_Z ) * ni *
                        physics::boltzmann * d.temperature;
                    ModelType::primToCons( p, c, d.params );
                    for ( int m = 0; m < ModelType::ConservedIndex::ncons; ++m )
                        mesh::component( h, b, i, j, k, m ) = c[m];
                }
    }
    Kokkos::deep_copy( d.state.view(), h );
}
} // namespace test
} // namespace heliosk

TEST_CASE( "Linear density ramp converges to the Kruer round-trip absorption",
           "[laser][mpi][ramp]" )
{
    Scalar errors[2];
    int index = 0;
    for ( int nx : { 16, 64 } )
    {
        test::OpticalDomain d( 0.2, false, nx );
        test::fillOpticalProfile( d, false );
        laser::EnergyDeposition optical( d.config );
        const auto a = optical.trace( d.state, d.mesh, d.params, 0.0, 1.0e-12 );
        const Scalar nu = laser::collisionFrequency(
            laser::criticalDensity( 1.0e-6 ), d.temperature,
            d.config.plasma.ionization_Z, 20.0 );
        const Scalar exact = -std::expm1(
            -( 32.0 / 15.0 ) * nu * ( 16.0e-6 / 1.2 ) / physics::light_speed );
        errors[index++] = std::abs( a.deposited / a.input - exact );
        CHECK( a.relative_error < 1.0e-12 );
    }
    INFO( "coarse=" << errors[0] << " fine=" << errors[1] );
    CHECK( errors[1] < errors[0] );
    CHECK( errors[1] < 0.003 );
}

TEST_CASE( "Quadratic density well converges to its harmonic ray trajectory",
           "[laser][mpi][quadratic]" )
{
    Scalar errors[2];
    int index = 0;
    // MC limiting flattens the cells immediately adjacent to the density
    // minimum. The fine mesh must resolve the exit outside that flat band.
    for ( int ny : { 8, 64 } )
    {
        test::OpticalDomain d( 0.2, false, 32, ny );
        test::fillOpticalProfile( d, true );
        auto& beam = d.config.beams.front();
        beam.num_rays = 1;
        beam.lens_semi_axes.fill( 0.0 );
        beam.target_semi_axes.fill( 0.0 );
        beam.lens_position[1] = beam.target_position[1] = 5.0e-6;
        d.config.write_ray_paths_every = 1;
        laser::EnergyDeposition optical( d.config );
        optical.trace( d.state, d.mesh, d.params, 0.0, 1.0e-12 );
        const Scalar vx = physics::light_speed * std::sqrt( 1.0 - 0.10625 );
        const Scalar omega = physics::light_speed * std::sqrt( 0.1 ) / 4.0e-6;
        const Scalar exact = 4.0e-6 + 1.0e-6 * std::cos( omega * 16.0e-6 / vx );
        Scalar error = 0.0;
        int local_count = 0, count = 0;
        for ( const auto& point : optical.sampledPaths() )
            if ( point.position[0] >= 16.0e-6 )
            {
                error =
                    std::max( error, std::abs( point.position[1] - exact ) );
                ++local_count;
            }
        MPI_Allreduce( &error, &errors[index++], 1, MPI_DOUBLE, MPI_MAX,
                       MPI_COMM_WORLD );
        MPI_Allreduce( &local_count, &count, 1, MPI_INT, MPI_SUM,
                       MPI_COMM_WORLD );
        REQUIRE( count > 0 );
    }
    INFO( "coarse=" << errors[0] << " fine=" << errors[1] );
    CHECK( errors[1] < errors[0] );
    CHECK( errors[1] < 2.0e-8 );
}

TEST_CASE( "Oblique rays turn at the analytical critical-density fraction",
           "[laser][mpi][turning]" )
{
    for ( Scalar degrees : { 0.0, 20.0, 45.0 } )
    {
        test::OpticalDomain d( 0.2, false, 64, 4, 80.0e-6 );
        test::fillOpticalProfile( d, false );
        auto& beam = d.config.beams.front();
        beam.num_rays = 1;
        beam.lens_semi_axes.fill( 0.0 );
        beam.target_semi_axes.fill( 0.0 );
        const Scalar angle = degrees * physics::pi / 180.0;
        beam.lens_position[1] = 20.0e-6;
        beam.target_position[1] = 20.0e-6 + 17.0e-6 * std::tan( angle );
        d.config.write_ray_paths_every = 1;
        laser::EnergyDeposition optical( d.config );
        const auto audit =
            optical.trace( d.state, d.mesh, d.params, 0.0, 1.0e-12 );
        Scalar local_max = 0.0, global_max;
        for ( const auto& p : optical.sampledPaths() )
            local_max = std::max( local_max, p.position[0] );
        MPI_Allreduce( &local_max, &global_max, 1, MPI_DOUBLE, MPI_MAX,
                       MPI_COMM_WORLD );
        const Scalar expected_turn =
            ( 16.0e-6 / 1.2 ) * std::pow( std::cos( angle ), 2 );
        INFO( "angle=" << degrees << " turning point=" << global_max );
        CHECK( global_max == Catch::Approx( expected_turn ).epsilon( 2.0e-6 ) );
        const Scalar nu = laser::collisionFrequency(
            laser::criticalDensity( 1.0e-6 ), d.temperature,
            d.config.plasma.ionization_Z, 20.0 );
        const Scalar expected_absorption = -std::expm1(
            -( 32.0 / 15.0 ) * nu * ( 16.0e-6 / 1.2 ) / physics::light_speed *
            std::pow( std::cos( angle ), 5 ) );
        CHECK( audit.deposited / audit.input ==
               Catch::Approx( expected_absorption ).epsilon( 0.002 ) );
    }
}

TEST_CASE( "Laser diagnostics wait for the complete coupled step",
           "[laser][mpi][positivity]" )
{
    test::OpticalDomain d( 0.2 );
    const int rank = d.mesh.globalGrid()->commRank();
    const std::string path = "output/positivity_test/accepted.csv";
    d.config.summary_csv = path;
    d.config.write_ray_paths_every = 1;
    const auto rays =
        std::filesystem::path( path ).parent_path() /
        ( "laser_paths_step_1_rank_" + std::to_string( rank ) + ".csv" );
    std::filesystem::remove( rays );
    if ( rank == 0 )
        std::filesystem::remove( path );
    MPI_Barrier( MPI_COMM_WORLD );
    laser::EnergyDeposition laser( d.config );
    laser.refresh( d.state, d.mesh, d.params );
    const Scalar dt = 1.0e-12;
    laser.deposit(
        d.state, d.mesh, d.params, 0, dt, 1,
        []( test::OpticalDomain::Field& f ) { f.fillGhosts(); },
        /*defer_output=*/true );
    CHECK( laser.lastAudit().deposited > 0 );
    CHECK_FALSE( std::filesystem::exists( rays ) );
    if ( rank == 0 )
        CHECK_FALSE( std::filesystem::exists( path ) );
    laser.writeDiagnostics( d.mesh, 1, 0, dt );
    CHECK( std::filesystem::exists( rays ) );
    if ( rank == 0 )
    {
        std::ifstream file( path );
        std::string line;
        int lines = 0;
        while ( std::getline( file, line ) )
            ++lines;
        CHECK( lines == 2 );
    }
}

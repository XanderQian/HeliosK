#include "solver/compressible_flow.hpp"
#include <array>
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <cmath>

/*! \file test_robust_hydro.cpp
    \brief Concentrated laser heating with conservative PCM/HLLE evolution. */
TEST_CASE( "Robust laser hydro evolves a heated dense sphere without clipping",
           "[laser][mpi][run][robust]" )
{
    using namespace heliosk;
    io::SimulationInput input;
    input.case_name = "laser_droplet";
    input.eos_params.gamma = 5.0 / 3.0;
    input.low_corner.fill( -40.0e-6 );
    input.low_corner[0] = 0.0;
    input.high_corner.fill( 40.0e-6 );
    input.high_corner[0] = 120.0e-6;
    input.num_cells.fill( 16 );
    input.periodic.fill( true );
    for ( int d = 0; d < static_cast<int>( Dim ); ++d )
        for ( int side = 0; side < 2; ++side )
            input.boundaries.setFace( d, side, boundary::Condition::Periodic );
    input.max_time = 1.0e-10;
    input.max_steps = 2000;
    input.cfl = 0.25;
    input.output.plot_interval = 0;
    input.laser.enabled = true;
    input.laser.hydro_scheme = "pcm_hlle";
    input.laser.coupling = "strang_midpoint";
    input.laser.plasma.atomic_mass_A = 118.71;
    input.laser.plasma.ionization_Z = 1.0;
    auto& droplet = input.laser.droplet;
    droplet.enabled = true;
    droplet.center[0] = 70.0e-6;
    droplet.radius = 15.0e-6;
    droplet.interface_width = 2.5e-6;
    droplet.density = 7000.0;
    droplet.ambient_density = 17.85;
    droplet.temperature = 3000.0;
    laser::Pulse pulse;
    pulse.type = "flat_top";
    pulse.end = 1.0e-10;
    pulse.peak_power = 1.0e6;
    input.laser.pulses.push_back( pulse );
    laser::Beam beam;
    beam.wavelength = 0.351e-6;
    beam.num_rays = 16;
    beam.profile = "gaussian";
    beam.grid_type = Dim == 2 ? "uniform_1d" : "radial";
    beam.lens_position[0] = -10.0e-6;
    beam.target_position[0] = 70.0e-6;
    beam.lens_semi_axes.fill( 22.5e-6 );
    beam.target_semi_axes.fill( 22.5e-6 );
    beam.decay_radii.fill( 7.5e-6 / std::sqrt( 2.0 ) );
    input.laser.beams.push_back( beam );
    solver::CompressibleFlow solver( MPI_COMM_WORLD, input );
    CHECK( solver.mesh().haloWidth() == 1 );
    const auto totals = [&solver]()
    {
        const auto& mesh = solver.mesh();
        const auto u = Kokkos::create_mirror_view_and_copy(
            Kokkos::HostSpace{}, solver.state().view() );
        const auto dx = mesh.template blockCellSizes<Kokkos::HostSpace>();
        Scalar local[3]{};
        const int ng = mesh.haloWidth();
        for ( int b = 0; b < mesh.numLocalBlocks(); ++b )
        {
            Scalar volume = 1.0;
            for ( std::size_t d = 0; d < Dim; ++d )
                volume *= dx( b, d );
            for ( int i = ng; i < ng + mesh.blockCells()[0]; ++i )
                for ( int j = ng; j < ng + mesh.blockCells()[1]; ++j )
                    for ( int k = Dim == 3 ? ng : 0;
                          k <
                          ( Dim == 3 ? ng + mesh.blockCells()[Dim - 1] : 1 );
                          ++k )
                    {
                        Scalar conserved[ModelType::ConservedIndex::ncons],
                            prim[ModelType::PrimitiveIndex::nprim];
                        for ( int c = 0; c < ModelType::ConservedIndex::ncons;
                              ++c )
                            conserved[c] = mesh::component( u, b, i, j, k, c );
                        ModelType::consToPrim( conserved, prim,
                                               solver.params() );
                        for ( int c = 0; c < ModelType::PrimitiveIndex::nprim;
                              ++c )
                            if ( !std::isfinite( prim[c] ) )
                                local[2] += 1.0;
                        if ( prim[ModelType::PrimitiveIndex::rho] <= 0.0 ||
                             prim[ModelType::PrimitiveIndex::p] <= 0.0 )
                            local[2] += 1.0;
                        local[0] +=
                            conserved[ModelType::ConservedIndex::rho] * volume;
                        local[1] +=
                            conserved[ModelType::ConservedIndex::E] * volume;
                    }
        }
        std::array<Scalar, 3> global;
        MPI_Allreduce( local, global.data(), 3, MPI_DOUBLE, MPI_SUM,
                       MPI_COMM_WORLD );
        return global;
    };
    const auto before = totals();
    solver.run();
    const auto after = totals();
    CHECK( solver.time() == Catch::Approx( input.max_time ) );
    CHECK( solver.stepCount() > 1 );
    CHECK( after[2] == 0.0 );
    CHECK( after[0] == Catch::Approx( before[0] ).epsilon( 1.0e-11 ) );
    CHECK( after[1] > before[1] );
}

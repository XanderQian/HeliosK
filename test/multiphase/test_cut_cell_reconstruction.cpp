//---------------------------------------------------------------------------//
/*!
  \file test_cut_cell_reconstruction.cpp
  \brief Same-material extension and area-weighted hydro face fluxes.
*/
#include "multiphase/sharp_cut_cell.hpp"
#include "solver/compressible_flow.hpp"

#include <catch2/catch_approx.hpp>
#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <limits>

namespace heliosk
{
namespace test
{
namespace material_face
{
namespace cut = multiphase::cut_cell;
using C = ModelType::ConservedIndex;
using P = ModelType::PrimitiveIndex;
constexpr int n = ModelType::phase_components;

TEST_CASE( "Extension reads only the physical side of a block-aligned contact",
           "[sharp_cut_cell][extension][mpi]" )
{
    io::SimulationInput cfg;
    cfg.case_name = "two_phase_droplet";
    cfg.two_phase.center.fill( 0.5 );
    cfg.num_cells.fill( 12 );
    cfg.amr.block_cells.fill( 12 );
    cfg.num_cells[0] = 24;
    cfg.high_corner[0] = 2;
    cfg.periodic.fill( true );
    cfg.boundaries.types.fill( boundary::Condition::Periodic );
    cfg.eos_params.liquid.pressure_offset = 6;
    solver::CompressibleFlow flow( MPI_COMM_WORLD, cfg );
    const auto& mesh = flow.mesh();
    const auto params = flow.params();
    auto& field = flow.state();
    const auto low = mesh.blockLowCorners();
    const int ng = mesh.haloWidth();
    const auto u = field.view();
    const auto own = mesh.localGrid()->indexSpace(
        Cabana::Grid::Own(), Cabana::Grid::Cell(), Cabana::Grid::Local() );
    Kokkos::parallel_for(
        "discontinuous_pressure_and_slip",
        Cabana::Grid::createExecutionPolicy( own, cut::ExecutionSpace{} ),
        KOKKOS_LAMBDA( int b, int i, int j, int k = 0 ) {
            const Scalar x = low( b, 0 ) + ( i - ng + 0.5 ) / 12;
            Scalar w[ModelType::nprim()]{}, q[ModelType::ncons()];
            w[P::alpha] = x < 1 ? 1 : 0;
            w[P::phi] = 1 - x;
            w[P::liquid] = 25;
            w[P::liquid + P::u] = 1;
            w[P::liquid + P::p] = -2;
            w[P::gas] = 3;
            w[P::gas + P::u] = -4;
            w[P::gas + P::p] = 8;
            ModelType::primToCons( w, q, params );
            for ( int c = 0; c < ModelType::ncons(); ++c )
                mesh::component( u, b, i, j, k, c ) = q[c];
        } );
    flow.prepareGhosts( field );
    ConservedField stencil( "phase_traces", mesh.localGrid() );
    multiphase::sharp::DistanceBand band( mesh );
    band.locate( field, mesh );
    cut::extendStencils( field, stencil, mesh, band );
    const auto data = Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(),
                                                           stencil.view() );
    const auto state = Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(),
                                                            field.view() );
    const auto corner = mesh.blockLowCorners<Kokkos::HostSpace>();
    for ( int b = 0; b < mesh.numLocalBlocks(); ++b )
    {
        const int phase = corner( b, 0 ) == 0 ? 1 : 0;
        for ( int s = 0; s < ReconstructorType::requiredNumGhost() + 1; ++s )
        {
            CAPTURE( phase, s );
            int i = ng + ( phase ? 11 - s : s );
            Scalar q[n], p[n];
            for ( int c = 0; c < n; ++c )
            {
                q[c] = mesh::component( data, b, i, ng, ng, phase * n + c );
                CHECK( mesh::component( state, b, i, ng, ng, phase * n + c ) ==
                       0 );
            }
            ModelType::phasePrimitive( q, p, params.phase( phase ) );
            CHECK( p[0] == Catch::Approx( phase ? 3 : 25 ) );
            CHECK( p[1] == Catch::Approx( phase ? -4 : 1 ) );
            CHECK( p[n - 1] == Catch::Approx( phase ? 8 : -2 ) );
        }
    }
}

//---------------------------------------------------------------------------//
//! Exercise the actual device path, including the wide stencil, pressure
//! sensor, same-material Riemann solver, limiter and aperture integration.
template <class Reconstruction, class Phase>
void checkAperture( const typename Phase::Params& material, Scalar pressure )
{
    constexpr bool table = model::eos::Tabulated<typename Phase::EOSType>;
    constexpr int radius = Reconstruction::requiredNumGhost();
    constexpr int i = 6;
    using Cells = std::conditional_t<Dim == 3, Kokkos::View<Scalar*****>,
                                     Kokkos::View<Scalar****>>;
    Cells u, f;
#if HELIOSK_DIM == 3
    u = Cells( "material_stencil", 1, 12, 3, 3, n );
    f = Cells( "material_flux", 1, 12, 3, 3, n );
#else
    u = Cells( "material_stencil", 1, 12, 3, n );
    f = Cells( "material_flux", 1, 12, 3, n );
#endif
    Kokkos::View<Scalar**> inverse( "reciprocal_width", 1, Dim );
    Kokkos::deep_copy( inverse, 1. );
    Kokkos::View<unsigned long long*> counts( "limits", 3 );
    Kokkos::View<Scalar**> measured( "face_integrals", 3, n );
    Kokkos::parallel_for(
        "cut_face_reconstruction",
        Kokkos::RangePolicy<cut::ExecutionSpace>( 0, 1 ), KOKKOS_LAMBDA( int ) {
            for ( int sample = 0; sample < 3; ++sample )
            {
                for ( int s = -radius; s < radius; ++s )
                {
                    Scalar w[n]{}, q[n];
                    w[0] = 5 + ( sample == 1 ? 0.01 * ( s + 0.5 ) : 0 );
                    w[1] = table ? 20 : 0.5;
                    w[2] = -0.2;
                    w[n - 1] = pressure;
                    Phase::primToCons( w, q, material );
                    for ( int j = 0; j < 3; ++j )
                        for ( int k = 0; k < ( Dim == 3 ? 3 : 1 ); ++k )
                            for ( int c = 0; c < n; ++c )
                                mesh::component( u, 0, i + s, j, k, c ) =
                                    sample == 2 ? std::numeric_limits<
                                                      Scalar>::quiet_NaN()
                                                : q[c];
                }
                cut::apertureFlux<0, Reconstruction, Phase>(
                    u, f, material, counts, inverse, 1.e-8, {}, 0, 0, i, 1, 1,
                    sample == 2 ? 0 : 0.375 );
                for ( int c = 0; c < n; ++c )
                    measured( sample, c ) = mesh::component( f, 0, i, 1, 1, c );
            }
        } );
    const auto host =
        Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(), measured );
    Scalar w[n]{}, flux[n];
    w[0] = 5;
    w[1] = table ? 20 : 0.5;
    w[2] = -0.2;
    w[n - 1] = pressure;
    Phase::fluxFromPrim( w, 0, flux, material );
    for ( int c = 0; c < n; ++c )
    {
        CAPTURE( table, c );
        CHECK(
            host( 0, c ) ==
            Catch::Approx( 0.375 * flux[c] ).epsilon( 5e-10 ).margin( 1e-12 ) );
        CHECK( std::isfinite( host( 1, c ) ) );
        CHECK( host( 2, c ) == 0 );
    }
    CHECK( host( 1, 0 ) == Catch::Approx( 0.375 * flux[0] ).epsilon( 0.01 ) );
}

TEMPLATE_TEST_CASE( "Partial faces use every hydro reconstruction with "
                    "analytic and tabulated EOS",
                    "[sharp_cut_cell][reconstruction]", hydro::MusclMC,
                    hydro::Weno1, hydro::Linear, hydro::Upwind3, hydro::Upwind5,
                    hydro::Weno3JS, hydro::Weno3Z, hydro::Weno3N,
                    hydro::Weno3FP, hydro::Weno5JS, hydro::Weno5Z,
                    hydro::Weno6CU, hydro::Weno6CUM1, hydro::Weno6CUM2,
                    hydro::Weno7JS, hydro::Weno7Z, hydro::Weno9JS, hydro::Teno5,
                    hydro::Teno5A, hydro::Teno6, hydro::Teno6A,
                    hydro::CharacteristicWeno5Z, hydro::HybridCentralWeno )
{
    checkAperture<TestType, model::SharpPhaseModel>( { 2, 6 }, -1.5 );
    using Sn = model::eos::Feos;
    const auto table = Sn::load( HELIOSK_SOURCE_DIR "/data/feos/sn_pte.bin" );
    checkAperture<TestType, model::EulerModel<Sn>>(
        table, Sn::pressureAtTemperature( 5, 32000, table ) );
}

} // namespace material_face
} // namespace test
} // namespace heliosk

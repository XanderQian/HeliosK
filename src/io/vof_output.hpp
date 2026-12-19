//---------------------------------------------------------------------------//
/*!
  \file vof_output.hpp
  \brief Cell and face diagnostics of the incompressible two-phase flow.
*/
#ifndef HELIOSK_IO_VOF_OUTPUT_HPP
#define HELIOSK_IO_VOF_OUTPUT_HPP

#include <ostream>

#include "io/silo_writer.hpp"
#include "vof/mixture_fields.hpp"
#include "vof/sheet_geometry.hpp"

namespace heliosk
{
namespace vof
{
//---------------------------------------------------------------------------//
//! Write one row per projected liquid layer, in physical coordinates.
inline void writeGeometry( std::ostream& out, const Mesh& mesh,
                           const MixtureState& state, const GeometryConfig& cfg,
                           int step, Scalar time,
                           const Faces<1>* velocity = nullptr,
                           Scalar horizon = 0 )
{
    const auto local = measureGeometry( mesh, state, cfg, velocity, horizon );
    for ( const auto& s : sheet::gather( mesh, local, false ) )
    {
        out << step << ',' << time << ',' << s.center[0] << ',' << s.center[1]
            << ',' << s.center[2] << ',' << s.dx << ',' << s.thickness << ','
            << static_cast<int>( s.kind ) << ',' << s.level << ',' << s.target;
        if ( cfg.predictive )
            out << ',' << s.half_span << ',' << s.predicted_thickness;
        out << '\n';
    }
}

//---------------------------------------------------------------------------//
/*!
  \brief Sample velocity from cell momentum and divergence from projected
  volume fluxes. At refinement boundaries the coarse normal speed is the
  area average over fine subfaces computed by the projection.
*/
struct TwoPhaseOutput
{
    struct Params
    {
        const Mesh& mesh;
        const Cells<1>& pressure;
        const Cells<1>& curvature;
        const Cells<3>& patch;
        const Faces<1>& velocity;
        PhaseProperties properties;
    };

    static constexpr int ncomp() { return 9; }

    static std::vector<std::string> names()
    {
        return { "C",   "p",     "curvature",       "u", "v", "w",
                 "rho", "div_u", "curvature_method" };
    }

    using Samples = Kokkos::View<Scalar*****, Kokkos::LayoutLeft,
                                 MixtureState::FieldMemory>;

    static Samples sampleOwned( const MixtureState& state,
                                const Params& params )
    {
        const auto& mesh = params.mesh;
        const auto& n = mesh.blockCells();
        Samples out(
            Kokkos::ViewAllocateWithoutInitializing( "two_phase_output" ), n[0],
            n[1], n[2], ncomp(), mesh.numLocalBlocks() );
        const int g = mesh.haloWidth();
        const auto inv = mesh.blockInvCellSizes();
        const auto q = state.view();
        const auto p = params.pressure.view();
        const auto kappa = params.curvature.view();
        const auto patch = params.patch.view();
        const auto v = faceViews( params.velocity );
        const auto properties = params.properties;
        Kokkos::parallel_for(
            "sample_two_phase_output", cellRange( mesh ),
            KOKKOS_LAMBDA( int b, int i, int j, int k ) {
                const Scalar c = q( b, i, j, k, 0 );
                const Scalar rho = properties.density( c );
                Scalar div = 0;
                out( i - g, j - g, k - g, 0, b ) = c;
                out( i - g, j - g, k - g, 1, b ) = p( b, i, j, k, 0 );
                out( i - g, j - g, k - g, 2, b ) = kappa( b, i, j, k, 0 );
                for ( int d = 0; d < 3; ++d )
                {
                    out( i - g, j - g, k - g, 3 + d, b ) =
                        q( b, i, j, k, 1 + d ) / rho;
                    div +=
                        inv( b, d ) * ( v[d]( b, i + ( d == 0 ), j + ( d == 1 ),
                                              k + ( d == 2 ), 0 ) -
                                        v[d]( b, i, j, k, 0 ) );
                }
                out( i - g, j - g, k - g, 6, b ) = rho;
                out( i - g, j - g, k - g, 7, b ) = div;
                out( i - g, j - g, k - g, 8, b ) = patch( b, i, j, k, 2 );
            } );
        Kokkos::fence();
        return out;
    }
};

//---------------------------------------------------------------------------//
inline void writePlot( const Mesh& mesh, const MixtureState& state,
                       const Cells<1>& pressure, const Cells<1>& curvature,
                       const Cells<3>& patch, const Faces<1>& velocity,
                       const PhaseProperties& properties,
                       const std::string& directory, int step, Scalar time )
{
    io::SiloConfig config;
    config.output_dir = directory;
    io::writeSiloPlotfile<TwoPhaseOutput>(
        mesh, state, { mesh, pressure, curvature, patch, velocity, properties },
        step, time, config );
}

} // namespace vof
} // namespace heliosk

#endif // end HELIOSK_IO_VOF_OUTPUT_HPP

//---------------------------------------------------------------------------//
/*!
  \file sharp_cut_cell.hpp
  \brief Moving material cuts, acoustic interface traces and swept apertures.

  The signed distance is positive in the liquid. A face is shared by both
  materials. Each phase sees its own Euler stencil and the complementary
  parts of that face. The moving interior surface transmits pressure and
  pressure work but no mass.
*/
#ifndef HELIOSK_MULTIPHASE_SHARP_CUT_CELL_HPP
#define HELIOSK_MULTIPHASE_SHARP_CUT_CELL_HPP

#include "boundary/physical_boundary.hpp"
#include "finite_volume/euler_flux.hpp"
#include "hydro/riemann/all_speed_hllc.hpp"
#include "ibm/marching_tetrahedra.hpp"
#include "model/cut_cell_model.hpp"
#include "multiphase/level_set.hpp"
#include "solver/compressible_scheme.hpp"

namespace heliosk
{
namespace multiphase
{
namespace cut_cell
{
using M = model::CutCellModel;
using C = M::ConservedIndex;
using Vector = Kokkos::Array<Scalar, Dim>;
using Field = mesh::Field<Scalar, Dim, M::ncons()>;
using Faces = finite_volume::FaceFlux<Field>;
using ExecutionSpace = Field::ExecutionSpace;

struct Contact
{
    Scalar pressure;
    Scalar normal_velocity;
    Vector velocity;
};

//! Linear acoustic matching, with the unit normal pointing into the gas.
//! The difference form preserves a uniform moving contact even for Zl >> Zg.
KOKKOS_INLINE_FUNCTION Contact acousticContact( const Scalar* liquid,
                                                const Scalar* gas,
                                                const Vector& normal,
                                                const M::Params& params )
{
    const Scalar zl =
        liquid[0] * Kokkos::sqrt( params.liquid.soundSpeedSquared( liquid ) );
    const Scalar zg =
        gas[0] * Kokkos::sqrt( params.gas.soundSpeedSquared( gas ) );
    Scalar ul = 0, ug = 0;
    for ( std::size_t d = 0; d < Dim; ++d )
    {
        ul += liquid[1 + d] * normal[d];
        ug += gas[1 + d] * normal[d];
    }
    const Scalar pl = liquid[Dim + 1], pg = gas[Dim + 1];
    const Scalar du = ( pl - pg + zg * ( ug - ul ) ) / ( zl + zg );
    // The normal speed is unique. Tangential motion only parametrizes
    // the surface. Use the same impedance weights in all components, so
    // slip in a light gas does not convect the discrete heavy-fluid contour.
    Contact contact{ pg + zg * ( ul - ug + du ), ul + du, {} };
    for ( std::size_t d = 0; d < Dim; ++d )
        contact.velocity[d] =
            liquid[1 + d] +
            ( zg * ( gas[1 + d] - liquid[1 + d] ) + ( pl - pg ) * normal[d] ) /
                ( zl + zg );
    return contact;
}

//---------------------------------------------------------------------------//
//! Vertex samples in bit order x + 2y + 4z. All blocks use the same order.
template <class View>
KOKKOS_INLINE_FUNCTION Scalar vertexDistance( const View& state, int b, int i,
                                              int j, int k )
{
    if constexpr ( Dim == 2 )
    {
        const auto phi = [&]( int x, int y )
        { return mesh::component( state, b, i - x, j - y, k, C::phi ); };
        return 0.25 * ( ( phi( 0, 0 ) + phi( 1, 1 ) ) +
                        ( phi( 0, 1 ) + phi( 1, 0 ) ) );
    }
    Scalar sum = 0;
    for ( int m = 0; m < ( 1 << Dim ); ++m )
        sum += mesh::component( state, b, i - ( m & 1 ), j - ( ( m >> 1 ) & 1 ),
                                k - ( m >> 2 ), C::phi );
    return sum / ( 1 << Dim );
}

//! Cell in space, or a Cartesian face swept over one time interval.
//! Unit measures suffice for a volume fraction. The physical normal follows
//! from the projected area, including the anisotropic cell dimensions.
KOKKOS_INLINE_FUNCTION Scalar fraction( const Scalar* phi, const Vector& h,
                                        Scalar* outward = nullptr )
{
    Scalar low = phi[0], high = phi[0];
    for ( int m = 1; m < ( 1 << Dim ); ++m )
    {
        low = Kokkos::min( low, phi[m] );
        high = Kokkos::max( high, phi[m] );
    }
    if ( low == 0 && high == 0 )
        return 0.5;
    if ( low >= 0 || high <= 0 )
        return low >= 0 ? 1 : 0;
    Scalar alpha;
    if constexpr ( Dim == 3 )
    {
        Scalar area, beta[3], normal[3];
        ibm::clipCell3D( phi, h[0], h[1], h[2], alpha, beta, area, normal );
        if ( outward )
            for ( std::size_t d = 0; d < Dim; ++d )
                outward[d] = -normal[d];
    }
    else
    {
        // A fixed diagonal gives two different cuts of a reflected curved
        // interface. Use the bilinear value at the centre and four equal
        // triangles, both for spatial areas and for swept face apertures.
        const Scalar centre =
            0.25 * ( ( phi[0] + phi[3] ) + ( phi[1] + phi[2] ) );
        const auto wedge = [&]( int i, int j )
        { return ibm::triangleFluidFraction( phi[i], phi[j], centre ); };
        alpha = 0.25 * ( ( wedge( 0, 1 ) + wedge( 2, 3 ) ) +
                         ( wedge( 0, 2 ) + wedge( 1, 3 ) ) );
        if ( outward )
        {
            // The projected interface area closes the four open edges.
            const auto open = [&]( int i, int j )
            {
                return ibm::segmentFluidFraction(
                    Kokkos::max( phi[i], phi[j] ),
                    Kokkos::min( phi[i], phi[j] ) );
            };
            const Scalar x = h[1] * ( open( 0, 2 ) - open( 1, 3 ) );
            const Scalar y = h[0] * ( open( 0, 1 ) - open( 2, 3 ) );
            const Scalar length = Kokkos::sqrt( x * x + y * y );
            outward[0] = length > 0 ? x / length : 0;
            outward[1] = length > 0 ? y / length : 0;
        }
    }
    return Kokkos::clamp( alpha, 0., 1. );
}

template <class View>
KOKKOS_INLINE_FUNCTION Scalar volumeFraction( const View& u, int b, int i,
                                              int j, int k, const Vector& h,
                                              Scalar* outward = nullptr )
{
    Scalar phi[1 << Dim];
    for ( int m = 0; m < ( 1 << Dim ); ++m )
        phi[m] = vertexDistance( u, b, i + ( m & 1 ), j + ( ( m >> 1 ) & 1 ),
                                 k + ( m >> 2 ) );
    return fraction( phi, h, outward );
}

//! Integrate in space and time with the same simplex rule. The three
//! vertex fields are the initial, current and proposed signed distances.
//! For a stage at c_out with Shu-Osher weight w, the flux integral already
//! present is w c_in B(0,c_in). Subtract it once to get the stage increment.
template <int Dir, class View>
KOKKOS_INLINE_FUNCTION Scalar sweptAperture( const View& vertex, int b, int i,
                                             int j, int k, int stage, Scalar h )
{
    constexpr int n = 1 << ( Dim - 1 );
    Scalar next[2 * n], previous[2 * n];
    for ( int m = 0; m < n; ++m )
    {
        constexpr int mask = ( 1 << Dir ) - 1;
        const int r = ( m & mask ) | ( ( m & ~mask ) << 1 );
        const int x = i + ( r & 1 ), y = j + ( ( r >> 1 ) & 1 ),
                  z = k + ( r >> 2 );
        next[m] = mesh::component( vertex, b, x, y, z, 0 );
        next[m + n] = mesh::component( vertex, b, x, y, z, 2 );
        previous[m] = next[m];
        previous[m + n] = mesh::component( vertex, b, x, y, z, 1 );
    }
    Vector scale;
    for ( std::size_t d = 0; d < Dim; ++d )
        scale[d] = h;
    const Scalar end = fraction( next, scale );
    if ( stage == 1 )
        return end;
    const Scalar start = fraction( previous, scale );
    return end + ( stage == 2 ? 1. : 0.5 ) * ( end - start );
}

//---------------------------------------------------------------------------//
//! Apply the project's ordinary reconstruction, same-phase Riemann solver
//! and positivity limiters. No inter-material Riemann data enter this stencil.
template <int Dir, class Reconstruction, class Phase, class CellView,
          class FaceView, class Counts, class Metric>
KOKKOS_INLINE_FUNCTION Scalar
apertureFlux( const CellView& cells, const FaceView& flux,
              const typename Phase::Params& material, const Counts& counts,
              const Metric& inverse, TimeStep dt,
              const Kokkos::View<const int**, Kokkos::LayoutRight,
                                 typename CellView::memory_space>& physical,
              int ng, int b, int i, int j, int k, Scalar aperture )
{
    using Wave = riemann::RoeAverage<Phase, hydro::Adiabatic<Phase>>;
    using Riemann = std::conditional_t<
        std::same_as<Reconstruction, hydro::HybridCentralWeno>,
        riemann::AllSpeedHLLC<Phase>, riemann::HLLC<Phase, Wave>>;
    Scalar theta = 1;
    if ( aperture != 0 )
    {
        finite_volume::EulerFace<Dir, Phase, Reconstruction, Riemann, CellView,
                                 FaceView, Counts, Metric>
            face{ cells, flux, material, counts, inverse, dt, physical, ng };
        theta = face.evaluate( b, i, j, k );
    }
    for ( int c = 0; c < M::phase_components; ++c )
    {
        auto& f = mesh::component( flux, b, i, j, k, c );
        f = aperture != 0 ? aperture * f : 0;
    }
    return theta;
}

//---------------------------------------------------------------------------//
//! Convert the two initial intensive states exactly once, after phi exchange.
void initializeVolumes( Field& state, const FlowMesh& mesh );

//! Intensive same-material reconstruction data. Only the first two Euler
//! vectors of stencil are written. Conserved subcell integrals are read-only.
void extendStencils( const Field& state, Field& stencil, const FlowMesh& mesh,
                     const sharp::DistanceBand& band,
                     const ExecutionSpace& exec = {} );

//! Redistribute extensive RK trials between same-material neighbors. The
//! trial phi slot tags the leaf level plus one. Stencil holds the new phi.
void redistribute( Field& trial, Field& stencil, Field& destination,
                   const FlowMesh& mesh, const M::Params& params,
                   const ExecutionSpace& exec = {}, int* rejected = nullptr,
                   int stage = 1 );

//! One signed-distance and conservative SSPRK3 stage, including redistribution.
void advanceStage( int stage, Field& initial, Field& intermediate, Field& trial,
                   Field& stencil, Faces& faces, const FlowMesh& mesh,
                   const sharp::DistanceBand& band, const M::Params& params,
                   const boundary::DomainBoundary<M, Dim>& boundaries,
                   TimeStep dt, const ExecutionSpace& exec = {},
                   int* rejected = nullptr );

} // namespace cut_cell
} // namespace multiphase
} // namespace heliosk

#endif // end HELIOSK_MULTIPHASE_SHARP_CUT_CELL_HPP

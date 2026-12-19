#include <cmath>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "../mesh/conserved_integral.hpp"
#include "finite_volume/face_flux.hpp"
#include "finite_volume/viscous_flux.hpp"
#include "mesh/field.hpp"
#include "mesh/mesh.hpp"
#include "model/eos/ideal_gas.hpp"
#include "model/navier_stokes_model.hpp"

using heliosk::Dim;
using heliosk::Scalar;
using heliosk::finite_volume::computeViscousFluxDir;
using heliosk::finite_volume::FaceFlux;
using heliosk::mesh::component;
using heliosk::mesh::Field;
using heliosk::mesh::Mesh;
using heliosk::model::NavierStokesModel;
using heliosk::model::eos::IdealGas;
using heliosk::test::firstK;
using heliosk::test::pastLastK;

using NS = NavierStokesModel<IdealGas>;

namespace viscous_flow
{

constexpr Scalar pi = 3.141592653589793238462643383279502884;

NS::Params makeViscousParams()
{
    NS::Params params{};
    params.gamma = 1.4;
    params.enabled = true;
    params.shear_viscosity = 0.01;
    params.bulk_viscosity = 0.0;
    params.prandtl = 0.5;
    return params;
}

Mesh<Scalar, Dim> makePeriodicMesh()
{
    std::array<Scalar, Dim> low{}, high{};
    high.fill( 1.0 );
    std::array<int, Dim> ncells{}, block_hint{};
    ncells.fill( 16 );
    block_hint.fill( 8 );
    std::array<bool, Dim> periodic{};
    periodic.fill( true );
    return Mesh<Scalar, Dim>( MPI_COMM_WORLD, low, high, ncells, periodic, 3, 0,
                              block_hint );
}

template <class FieldType>
void initializeShearAndTemperature( const Mesh<Scalar, Dim>& mesh,
                                    FieldType& state, const NS::Params& params,
                                    const bool shear_velocity )
{
    const auto& ggrid = *mesh.globalGrid();
    auto own = mesh.localGrid()->indexSpace(
        Cabana::Grid::Own(), Cabana::Grid::Cell(), Cabana::Grid::Local() );
    const int ng = mesh.haloWidth();

    auto host = Kokkos::create_mirror_view( state.view() );
    Kokkos::deep_copy( host, Scalar( 0.0 ) );
    for ( long b = own.min( 0 ); b < own.max( 0 ); ++b )
    {
        const auto& blk = ggrid.localLeaf( static_cast<int>( b ) );
        const auto x0 = ggrid.blockLowCorner( blk );
        const Scalar dx = ggrid.cellSize( blk.level, 0 );
        const Scalar dy = ggrid.cellSize( blk.level, 1 );
        for ( long i = own.min( 1 ); i < own.max( 1 ); ++i )
            for ( long j = own.min( 2 ); j < own.max( 2 ); ++j )
                for ( long k = firstK( own ); k < pastLastK( own ); ++k )
                {
                    const Scalar x = x0[0] + ( ( i - ng ) + 0.5 ) * dx;
                    const Scalar y = x0[1] + ( ( j - ng ) + 0.5 ) * dy;
                    Scalar P[NS::PrimitiveIndex::nprim]{};
                    P[NS::PrimitiveIndex::rho] = 1.0;
                    if ( shear_velocity )
                    {
                        P[NS::PrimitiveIndex::u] = std::sin( 2.0 * pi * y );
                        P[NS::PrimitiveIndex::u + 1] = std::sin( 2.0 * pi * x );
                        P[NS::PrimitiveIndex::p] = 1.0;
                    }
                    else
                    {
                        const Scalar temperature =
                            1.0 + 0.1 * std::sin( 2.0 * pi * y );
                        P[NS::PrimitiveIndex::p] = temperature;
                    }
                    Scalar C[NS::ConservedIndex::ncons]{};
                    NS::primToCons( P, C, params );
                    for ( int m = 0; m < NS::ConservedIndex::ncons; ++m )
                        component( host, b, i, j, k, m ) = C[m];
                }
    }
    Kokkos::deep_copy( state.view(), host );
    Kokkos::fence();
    state.fillGhosts();
}

} // namespace viscous_flow

using namespace viscous_flow;

TEST_CASE( "Viscous y-face stress uses normal and tangential derivatives",
           "[equation][viscous]" )
{
    const auto params = makeViscousParams();
    auto mesh = makePeriodicMesh();
    using FieldT = Field<Scalar, Dim, NS::ConservedIndex::ncons>;
    FieldT state( "U", mesh.localGrid() );
    FaceFlux<FieldT> flux( mesh.localGrid() );
    initializeShearAndTemperature( mesh, state, params, true );

    Kokkos::deep_copy( flux.template flux<1>().view(), Scalar( 0.0 ) );
    computeViscousFluxDir<1, NS>( flux.template flux<1>(), state, mesh,
                                  params );
    Kokkos::fence();

    const auto& ggrid = *mesh.globalGrid();
    const int ng = mesh.haloWidth();
    auto owned_faces = mesh.localGrid()->indexSpace(
        Cabana::Grid::Own(), Cabana::Grid::Face<1>(), Cabana::Grid::Local() );
    auto fh = Kokkos::create_mirror_view_and_copy(
        Kokkos::HostSpace(), flux.template flux<1>().view() );

    for ( long b = owned_faces.min( 0 ); b < owned_faces.max( 0 ); ++b )
    {
        const auto& blk = ggrid.localLeaf( static_cast<int>( b ) );
        const auto x0 = ggrid.blockLowCorner( blk );
        const Scalar dx = ggrid.cellSize( blk.level, 0 );
        const Scalar dy = ggrid.cellSize( blk.level, 1 );
        for ( long i = owned_faces.min( 1 ); i < owned_faces.max( 1 ); ++i )
            for ( long j = owned_faces.min( 2 ); j < owned_faces.max( 2 ); ++j )
                for ( long k = firstK( owned_faces );
                      k < pastLastK( owned_faces ); ++k )
                {
                    const auto xcenter = [&]( const long ii )
                    { return x0[0] + ( ( ii - ng ) + 0.5 ) * dx; };
                    const auto ycenter = [&]( const long jj )
                    { return x0[1] + ( ( jj - ng ) + 0.5 ) * dy; };

                    // Face (i,j) is the low y-face of cell (i,j): the normal
                    // derivative uses cells j-1 and j; the tangential x
                    // derivative is centered at cell i.
                    const Scalar u_right = std::sin( 2.0 * pi * ycenter( j ) );
                    const Scalar u_left =
                        std::sin( 2.0 * pi * ycenter( j - 1 ) );
                    const Scalar v_plus =
                        std::sin( 2.0 * pi * xcenter( i + 1 ) );
                    const Scalar v_minus =
                        std::sin( 2.0 * pi * xcenter( i - 1 ) );
                    const Scalar stress = params.shear_viscosity *
                                          ( ( u_right - u_left ) / dy +
                                            0.5 * ( v_plus - v_minus ) / dx );

                    REQUIRE(
                        component( fh, b, i, j, k, NS::ConservedIndex::rhou ) ==
                        Catch::Approx( -stress ).epsilon( 1e-10 ) );
                }
    }
}

TEST_CASE( "Viscous heat flux has the diffusive sign and magnitude",
           "[equation][viscous]" )
{
    const auto params = makeViscousParams();
    auto mesh = makePeriodicMesh();
    using FieldT = Field<Scalar, Dim, NS::ConservedIndex::ncons>;
    FieldT state( "U", mesh.localGrid() );
    FaceFlux<FieldT> flux( mesh.localGrid() );
    initializeShearAndTemperature( mesh, state, params, false );

    Kokkos::deep_copy( flux.template flux<1>().view(), Scalar( 0.0 ) );
    computeViscousFluxDir<1, NS>( flux.template flux<1>(), state, mesh,
                                  params );
    Kokkos::fence();

    const auto& ggrid = *mesh.globalGrid();
    const int ng = mesh.haloWidth();
    auto owned_faces = mesh.localGrid()->indexSpace(
        Cabana::Grid::Own(), Cabana::Grid::Face<1>(), Cabana::Grid::Local() );
    auto fh = Kokkos::create_mirror_view_and_copy(
        Kokkos::HostSpace(), flux.template flux<1>().view() );
    const Scalar kappa = NS::thermalConductivity( params );

    for ( long b = owned_faces.min( 0 ); b < owned_faces.max( 0 ); ++b )
    {
        const auto& blk = ggrid.localLeaf( static_cast<int>( b ) );
        const auto x0 = ggrid.blockLowCorner( blk );
        const Scalar dy = ggrid.cellSize( blk.level, 1 );
        for ( long i = owned_faces.min( 1 ); i < owned_faces.max( 1 ); ++i )
            for ( long j = owned_faces.min( 2 ); j < owned_faces.max( 2 ); ++j )
                for ( long k = firstK( owned_faces );
                      k < pastLastK( owned_faces ); ++k )
                {
                    const auto temperature = [&]( const long jj )
                    {
                        const Scalar y = x0[1] + ( ( jj - ng ) + 0.5 ) * dy;
                        return 1.0 + 0.1 * std::sin( 2.0 * pi * y );
                    };
                    const Scalar heat_flux =
                        kappa * ( temperature( j ) - temperature( j - 1 ) ) /
                        dy;
                    REQUIRE(
                        component( fh, b, i, j, k, NS::ConservedIndex::E ) ==
                        Catch::Approx( -heat_flux ).epsilon( 1e-10 ) );
                }
    }
}

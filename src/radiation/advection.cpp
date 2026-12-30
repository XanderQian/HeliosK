//---------------------------------------------------------------------------//
/*!
  \file advection.cpp
  \brief SSPRK3 advection, pressure forces and work for radiation groups.
*/
#include "radiation/advection.hpp"

#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

#include <mpi.h>

#include "time_integrator/explicit_runge_kutta.hpp"

namespace heliosk
{
namespace radiation
{
//---------------------------------------------------------------------------//
Advection::Advection( const FlowMesh& mesh, int groups )
    : _geometry{ mesh.blockCells()[0],
                 mesh.blockCells()[1],
                 mesh.haloWidth(),
                 mesh.blockCellSizes(),
                 mesh.physicalBoundaryMasks(),
                 mesh.radialIndices() }
    , _owned( mesh.numLocalBlocks() * _geometry.nx * _geometry.ny )
    , _enthalpy( "photon_enthalpy", mesh.localGrid() )
    , _volume_flux( mesh.localGrid() )
    , _photon_flux( mesh.localGrid() )
    , _temperature( "matter_temperature", _owned )
    , _outflow( "outgoing_volume_rate", _owned )
    , _work( "radiation_work", _owned )
    , _energy( "photon_energy", _owned )
    , _escape( "photon_outflow", _owned )
{
    if ( groups <= 0 || mesh.haloWidth() < 1 )
        throw std::invalid_argument(
            "Photon advection requires bands and a halo" );
    _stage.reserve( groups );
    for ( int g = 0; g < groups; ++g )
        _stage.emplace_back( "radiation_stage_" + std::to_string( g ),
                             mesh.localGrid() );
}

//---------------------------------------------------------------------------//
Scalar Advection::computeDt( const ConservedField& state, const FlowMesh& mesh,
                             const EOSParams& params,
                             const std::vector<Band>& groups,
                             Scalar vacuum_density, Scalar cfl ) const
{
    using C = ModelType::ConservedIndex;
    if ( groups.size() != _stage.size() || !EOSType::valid( params ) ||
         state.layout()->localGrid() != mesh.localGrid() ||
         _enthalpy.layout()->localGrid() != mesh.localGrid() ||
         !( cfl > 0 && std::isfinite( cfl ) ) )
        throw std::invalid_argument( "Invalid radiation CFL state" );

    const auto cells = _geometry;
    const auto energy = _energy;
    const auto u = state.view();
    for ( std::size_t g = 0; g < groups.size(); ++g )
    {
        const auto band = groups[g].view();
        Kokkos::parallel_for(
            "radiation_energy_density", _owned, KOKKOS_LAMBDA( int n ) {
                const auto c = cells.cell( n );
                const Scalar e = band( c.b, c.i, c.j, 0 );
                energy( n ) = e >= 0 ? ( g == 0 ? 0 : energy( n ) ) + e
                                     : std::numeric_limits<Scalar>::infinity();
            } );
    }

    // beta * lambda <= 4/9 for each group. As in the gas CFL bound,
    // the outer radial face has the larger area per unit cell volume.
    Scalar rate = 0;
    if ( _owned )
        Kokkos::parallel_reduce(
            "radiation_acoustic_rate", _owned,
            KOKKOS_LAMBDA( int n, Scalar& peak ) {
                const Cell c = cells.cell( n );
                const Scalar rho = u( c.b, c.i, c.j, C::rho );
                const Scalar mz = u( c.b, c.i, c.j, C::rhou );
                const Scalar mr = u( c.b, c.i, c.j, C::rhou + 1 );
                const Scalar internal = u( c.b, c.i, c.j, C::E ) -
                                        0.5 * ( mz * mz + mr * mr ) / rho;
                if ( !EOSType::inRange( rho, internal, params ) ||
                     !Kokkos::isfinite( energy( n ) ) )
                {
                    peak = std::numeric_limits<Scalar>::infinity();
                    return;
                }
                const Scalar t = EOSType::temperature( rho, internal, params );
                const Scalar sound = Kokkos::sqrt(
                    EOSType::soundSpeedSquaredAtTemperature( rho, t, params ) +
                    ( 4. / 9 ) * participation( rho, vacuum_density ) *
                        energy( n ) / rho );
                const Scalar volume = cells.volume( c );
                const Scalar speed =
                    ( Kokkos::abs( mz ) / rho + sound ) /
                        cells.width( c.b, 0 ) +
                    ( Kokkos::abs( mr ) / rho + sound ) *
                        ( cells.area( c.shift( 1, 1 ), 1 ) / volume );
                peak = Kokkos::isfinite( speed )
                           ? Kokkos::max( peak, speed )
                           : std::numeric_limits<Scalar>::infinity();
            },
            Kokkos::Max<Scalar>( rate ) );
    if ( mesh.globalGrid()->commSize() > 1 )
        MPI_Allreduce( MPI_IN_PLACE, &rate, 1, MPI_DOUBLE, MPI_MAX,
                       mesh.globalGrid()->comm() );
    if ( !( rate > 0 && std::isfinite( rate ) ) )
        throw std::runtime_error( "Invalid radiation acoustic rate" );
    return cfl / rate;
}

//---------------------------------------------------------------------------//
void Advection::stage( const ConservedField& state, ConservedField& rhs,
                       const finite_volume::FaceFlux<ConservedField>& mass,
                       const FlowMesh& mesh, const EOSParams& params,
                       const OpacityTable& opacity, std::vector<Band>& groups,
                       Scalar vacuum_density, int stage, Scalar dt,
                       Scalar& stored, Scalar& advected )
{
    using C = ModelType::ConservedIndex;
    if ( stage < 1 || stage > 3 || !( dt > 0 && std::isfinite( dt ) ) ||
         groups.size() != _stage.size() || !EOSType::valid( params ) ||
         groups.size() != static_cast<std::size_t>( opacity.groups() ) ||
         state.layout()->localGrid() != mesh.localGrid() ||
         rhs.layout()->localGrid() != mesh.localGrid() ||
         _enthalpy.layout()->localGrid() != mesh.localGrid() )
        throw std::invalid_argument( "Invalid radiation SSPRK3 stage" );

    const auto cells = _geometry;
    const auto u = state.view(), rate = rhs.view();
    const Faces flow( mass ), velocity( _volume_flux ), flux( _photon_flux );

    // The limited WENO1 mass flux and its upwind density define one
    // volume flux per face. Restrict each sign separately so opposing
    // fine streams cannot cancel in the coarse donor's outflow budget.
    Kokkos::parallel_for(
        "photon_volume_flux", _owned, KOKKOS_LAMBDA( int n ) {
            const Cell c = cells.cell( n );
            for ( int d = 0; d < 2; ++d )
                for ( int s = 0; s <= cells.last( c, d ); ++s )
                {
                    const Cell face = c.shift( d, s );
                    const Scalar f = flow( face, d, C::rho );
                    velocity( face, d, 0 ) = 0;
                    velocity( face, d, 1 ) = 0;
                    // No incident radiation at an open boundary.
                    if ( f == 0 || cells.area( face, d ) == 0 ||
                         ( cells.physical( face, d ) &&
                           ( s == 0 ? f > 0 : f < 0 ) ) )
                        continue;
                    const Cell donor = f > 0 ? face.shift( d, -1 ) : face;
                    const Scalar rho = u( donor.b, donor.i, donor.j, C::rho );
                    velocity( face, d, f < 0 ) =
                        rho > 0 ? Kokkos::abs( f ) / rho
                                : std::numeric_limits<Scalar>::infinity();
                }
        } );
    _volume_flux.synchronize();

    const auto temperature = _temperature, outflow = _outflow;
    const auto energy = _energy, escape = _escape, work = _work;
    const auto enthalpy = _enthalpy.view();
    Kokkos::parallel_for(
        "photon_donor_outflow", _owned, KOKKOS_LAMBDA( int n ) {
            const Cell c = cells.cell( n );
            const Scalar rho = u( c.b, c.i, c.j, C::rho );
            const Scalar mz = u( c.b, c.i, c.j, C::rhou );
            const Scalar mr = u( c.b, c.i, c.j, C::rhou + 1 );
            const Scalar internal =
                u( c.b, c.i, c.j, C::E ) - 0.5 * ( mz * mz + mr * mr ) / rho;
            Scalar out = 0;
            for ( int d = 0; d < 2; ++d )
            {
                const Cell hi = c.shift( d, 1 );
                out += cells.area( hi, d ) * velocity( hi, d, 0 ) +
                       cells.area( c, d ) * velocity( c, d, 1 );
            }
            outflow( n ) = out / cells.volume( c );
            const bool valid = EOSType::inRange( rho, internal, params ) &&
                               Kokkos::isfinite( outflow( n ) );
            // Propagate invalid states to the common stage reduction.
            energy( n ) = valid ? 0 : std::numeric_limits<Scalar>::infinity();
            escape( n ) = 0;
            temperature( n ) =
                valid && participation( rho, vacuum_density ) > 0
                    ? EOSType::temperature( rho, internal, params )
                    : 0;
        } );

    for ( int g = 0; g < opacity.groups(); ++g )
    {
        auto& current = stage == 1 ? groups[g] : _stage[g];
        const auto band = current.view(), base = groups[g].view();
        // Pressure gradients need the photon density at the fine ghost
        // centre. Supply physical traces before Cabana limits coarse slopes.
        if ( mesh.maxLevel() > 0 )
            Kokkos::parallel_for(
                "photon_pressure_boundary", _owned, KOKKOS_LAMBDA( int n ) {
                    const Cell c = cells.cell( n );
                    for ( int d = 0; d < 2; ++d )
                        for ( int s = 0; s < 2; ++s )
                            if ( cells.physical( c.shift( d, s ), d ) )
                            {
                                const Cell ghost = c.shift( d, 2 * s - 1 );
                                band( ghost.b, ghost.i, ghost.j, 0 ) =
                                    band( c.b, c.i, c.j, 0 );
                            }
                } );
        current.fillGhosts(
            1, KOKKOS_LAMBDA( const Scalar* e ) { return e[0] >= 0; },
            []( int ) {} );
        const auto next = stage == 3 ? base : _stage[g].view();
        Kokkos::parallel_for(
            "radiation_force_and_work", _owned, KOKKOS_LAMBDA( int n ) {
                const Cell c = cells.cell( n );
                const Scalar e = band( c.b, c.i, c.j, 0 );
                const Scalar rho = u( c.b, c.i, c.j, C::rho );
                const Scalar active = participation( rho, vacuum_density );
                enthalpy( c.b, c.i, c.j, 0 ) = 0;
                work( n ) = 0;
                if ( !( e >= 0 && Kokkos::isfinite( e ) ) )
                    energy( n ) = std::numeric_limits<Scalar>::infinity();
                if ( active == 0 || e == 0 || !Kokkos::isfinite( energy( n ) ) )
                    return;

                Scalar gradient[2];
                for ( int d = 0; d < 2; ++d )
                {
                    const Cell lo =
                        cells.physical( c, d ) ? c : c.shift( d, -1 );
                    const Cell hi = cells.physical( c.shift( d, 1 ), d )
                                        ? c
                                        : c.shift( d, 1 );
                    gradient[d] = ( band( hi.b, hi.i, hi.j, 0 ) -
                                    band( lo.b, lo.i, lo.j, 0 ) ) /
                                  ( 2 * cells.width( c.b, d ) );
                }
                const auto factors = fldFactors(
                    active * rho *
                        opacity.at( g, rho, temperature( n ) ).rosseland,
                    e, Kokkos::hypot( gradient[0], gradient[1] ) );
                // Reserve all outgoing enthalpy before allowing matter to
                // draw work from this band. One coefficient limits both
                // components of the impulse and the corresponding power.
                constexpr Scalar safety =
                    1 - 64 * std::numeric_limits<Scalar>::epsilon();
                const Scalar swept = dt * outflow( n );
                Scalar h = factors.beta * active * e;
                if ( swept * h > safety * e )
                {
                    h = safety * e / swept;
                    if ( swept * h > e )
                        h = Kokkos::nextafter( h, 0. );
                }
                enthalpy( c.b, c.i, c.j, 0 ) = h;
                const Scalar available =
                    Kokkos::max( 0., safety * e - swept * h );
                const Scalar uz = u( c.b, c.i, c.j, C::rhou ) / rho;
                const Scalar ur = u( c.b, c.i, c.j, C::rhou + 1 ) / rho;
                const Scalar power = -active * factors.lambda *
                                     ( uz * gradient[0] + ur * gradient[1] );
                const Scalar fraction =
                    dt * power > available ? available / ( dt * power ) : 1;
                for ( int d = 0; d < 2; ++d )
                    rate( c.b, c.i, c.j, C::rhou + d ) -=
                        fraction * active * factors.lambda * gradient[d];
                work( n ) = fraction * power;
                rate( c.b, c.i, c.j, C::E ) += work( n );
            } );

        // Every fine subface must read the same limited enthalpy when
        // the donor is coarse. Restrict the actual enthalpy flux only
        // after selecting the upstream cell on each fine subface.
        _enthalpy.fillGhosts( 1, ConstantProlongation<1>{}, []( int ) {} );
        Kokkos::parallel_for(
            "photon_enthalpy_flux", _owned, KOKKOS_LAMBDA( int n ) {
                const Cell c = cells.cell( n );
                for ( int d = 0; d < 2; ++d )
                    for ( int s = 0; s <= cells.last( c, d ); ++s )
                    {
                        const Cell r = c.shift( d, s ), l = r.shift( d, -1 );
                        const Scalar positive = velocity( r, d, 0 );
                        const Scalar negative = velocity( r, d, 1 );
                        flux( r, d ) =
                            ( positive == 0
                                  ? 0
                                  : positive * enthalpy( l.b, l.i, l.j, 0 ) ) -
                            ( negative == 0
                                  ? 0
                                  : negative * enthalpy( r.b, r.i, r.j, 0 ) );
                    }
            } );
        _photon_flux.synchronize();

        Kokkos::parallel_for(
            "photon_ssprk3", _owned, KOKKOS_LAMBDA( int n ) {
                const Cell c = cells.cell( n );
                const Scalar volume = cells.volume( c );
                Scalar divergence = 0;
                for ( int d = 0; d < 2; ++d )
                    for ( int s = 0; s < 2; ++s )
                    {
                        const Cell face = c.shift( d, s );
                        const Scalar area =
                            ( 2 * s - 1 ) * cells.area( face, d );
                        const Scalar f = flux( face, d );
                        divergence += ( area / volume ) * f;
                        if ( cells.physical( face, d ) )
                            escape( n ) += area * f;
                    }
                const Scalar trial =
                    band( c.b, c.i, c.j, 0 ) - dt * ( divergence + work( n ) );
                const Scalar initial = base( c.b, c.i, c.j, 0 );
                using View = Band::FieldValues;
                using namespace time_integrator;
                const Scalar result =
                    stage == 1 ? trial
                    : stage == 2
                        ? ShuOsherStage<2, View>::combine( initial, trial )
                        : ShuOsherStage<3, View>::combine( initial, trial );
                next( c.b, c.i, c.j, 0 ) = result;
                if ( !( trial >= 0 && Kokkos::isfinite( trial ) &&
                        result >= 0 && Kokkos::isfinite( result ) ) )
                    energy( n ) = std::numeric_limits<Scalar>::infinity();
                else if ( stage == 3 )
                    energy( n ) += volume * result;
            } );
    }

    // One collective per stage, including ranks with no owned cells.
    Scalar total[2] = {};
    Kokkos::parallel_reduce(
        "advected_photon_energy", _owned,
        KOKKOS_LAMBDA( int n, Scalar& contained, Scalar& lost ) {
            contained += energy( n );
            lost += escape( n );
        },
        Kokkos::Sum<Scalar>( total[0] ), Kokkos::Sum<Scalar>( total[1] ) );
    if ( mesh.globalGrid()->commSize() > 1 )
        MPI_Allreduce( MPI_IN_PLACE, total, 2, MPI_DOUBLE, MPI_SUM,
                       mesh.globalGrid()->comm() );
    if ( !std::isfinite( total[0] ) || !std::isfinite( total[1] ) )
        throw std::runtime_error( "Invalid explicit radiation state at stage " +
                                  std::to_string( stage ) );
    if ( stage == 3 )
        stored = total[0];
    advected += dt * ( stage == 3 ? 2. / 3 : 1. / 6 ) * total[1];
}

} // namespace radiation
} // namespace heliosk

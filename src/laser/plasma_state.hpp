//---------------------------------------------------------------------------//
/*! \file plasma_state.hpp
    \brief Single-temperature material/propagation states and limited cell
   reconstruction. */
#ifndef HELIOSK_LASER_PLASMA_STATE_HPP
#define HELIOSK_LASER_PLASMA_STATE_HPP

#include "laser/laser_config.hpp"
#include "math/slope_limiter.hpp"
#include "mesh/field.hpp"
#include "multiphase/conservative_level_set.hpp"
#include "physics/physical_constants.hpp"
#include <Kokkos_Core.hpp>
#include <limits>
#include <mpi.h>
#include <sstream>
#include <stdexcept>
namespace heliosk
{
namespace laser
{
struct PlasmaState
{
    Scalar electron_density;
    Scalar electron_temperature;
    Scalar effective_charge;
};

//! Ionization needs a positive temperature for every material with a
//! nonzero mass and volume. Frozen mixture acoustics alone cannot ensure it.
template <class Model>
KOKKOS_INLINE_FUNCTION bool
admissiblePlasmaState( const Scalar* u, const Scalar* p,
                       const typename Model::Params& eos )
{
    const Scalar rho = u[Model::ConservedIndex::rho];
    const Scalar pressure = p[Model::PrimitiveIndex::p];
    if ( !Kokkos::isfinite( rho ) || rho < 0 || !Kokkos::isfinite( pressure ) )
        return false;
    if constexpr ( model::ConservativeLevelSet<Model> )
    {
        if ( rho > 0 )
        {
            const Scalar alpha = p[Model::PrimitiveIndex::alpha];
            const Scalar liquid = u[Model::ConservedIndex::liquid_mass];
            return Model::validComposition( u ) &&
                   Model::EOSType::admissiblePressure( alpha, pressure, eos,
                                                       hydro::pressure_min ) &&
                   ( alpha <= 0 || liquid <= 0 ||
                     pressure + eos.liquid.pressure_offset > 0 ) &&
                   ( alpha >= 1 || liquid >= rho ||
                     pressure + eos.gas.pressure_offset > 0 );
        }
    }
    return pressure >= 0;
}

KOKKOS_INLINE_FUNCTION PlasmaState plasmaState( Scalar rho, Scalar pressure,
                                                const PlasmaConfig& c )
{
    const Scalar ni =
        Kokkos::fmax( rho, 0.0 ) / ( c.atomic_mass_A * physics::atomic_mass );
    const Scalar te =
        ni > 0.0
            ? pressure / ( ( 1.0 + c.ionization_Z ) * ni * physics::boltzmann )
            : c.temperature_floor;
    return { c.ionization_Z * ni, Kokkos::fmax( te, c.temperature_floor ),
             c.ionization_Z };
}

template <class Space>
struct PlasmaField
{
    using PlasmaValues = Kokkos::View<Scalar***, Kokkos::LayoutRight, Space>;
    PlasmaValues values;
    //! Full material electron state for output; ray propagation may be
    //! gas-only.
    PlasmaValues material;
    //! Liquid indicator and negative distance gradient for surface incidence.
    PlasmaValues liquid;
    Kokkos::Array<int, 3> extent{ 0, 0, 1 };
    int ng = 0;

    KOKKOS_INLINE_FUNCTION int index( int i, int j, int k ) const
    {
        return i + extent[0] * ( j + extent[1] * k );
    }
};

//! Hydro ghosts must already have been exchanged, including physical fills.
template <class Model, class State, class Mesh>
PlasmaField<typename State::FieldMemory> buildPlasmaField(
    const State& state, const Mesh& mesh, const typename Model::Params& eos,
    const PlasmaConfig& material, const MetalOptics& metal_optics = {} )
{
    using PlasmaMemory = typename State::FieldMemory;
    using ExecutionSpace = typename State::ExecutionSpace;
    PlasmaField<PlasmaMemory> p;
    p.ng = mesh.haloWidth();
    for ( std::size_t d = 0; d < Dim; ++d )
        p.extent[d] = mesh.blockCells()[d] + 2 * p.ng;
    const int count = p.extent[0] * p.extent[1] * p.extent[2];
    p.values = typename PlasmaField<PlasmaMemory>::PlasmaValues(
        Kokkos::view_alloc( Kokkos::WithoutInitializing, "laser_plasma" ),
        mesh.numLocalBlocks(), count, 3 + 2 * Dim );
    if constexpr ( model::ConservativeLevelSet<Model> )
    {
        p.material = typename PlasmaField<PlasmaMemory>::PlasmaValues(
            "laser_material", mesh.numLocalBlocks(), count, 3 );
        p.liquid = typename PlasmaField<PlasmaMemory>::PlasmaValues(
            "laser_liquid", mesh.numLocalBlocks(), count, 1 + Dim );
    }
    else
        // Without a separate liquid surface the ray and material states
        // coincide, including in all halo cells.
        p.material = p.values;
    const auto u = state.view();
    const auto v = p.values;
    const auto full = p.material;
    const auto liquid = p.liquid;
    const auto extent = p.extent;
    Kokkos::View<int, PlasmaMemory> invalid( "laser_invalid_plasma" );
    Kokkos::deep_copy( invalid, 0 );
    Kokkos::parallel_for(
        "laser_plasma_state",
        Kokkos::RangePolicy<ExecutionSpace>( 0, mesh.numLocalBlocks() * count ),
        KOKKOS_LAMBDA( int q ) {
            // NVCC requires capture before the first if constexpr.
            (void)liquid;
            (void)full;
            (void)metal_optics;
            const int b = q / count, n = q % count;
            const int i = n % extent[0], j = ( n / extent[0] ) % extent[1];
            const int k = n / ( extent[0] * extent[1] );
            Scalar conserved[Model::ConservedIndex::ncons],
                prim[Model::PrimitiveIndex::nprim]{};
            for ( int c = 0; c < Model::ConservedIndex::ncons; ++c )
                conserved[c] = mesh::component( u, b, i, j, k, c );
            const Scalar rho = conserved[Model::ConservedIndex::rho];
            if ( rho > 0.0 )
                Model::consToPrim( conserved, prim, eos );
            const Scalar pressure = prim[Model::PrimitiveIndex::p];
            if ( !admissiblePlasmaState<Model>( conserved, prim, eos ) )
            {
                Kokkos::atomic_add( &invalid(), 1 );
                return;
            }
            auto s = plasmaState( rho, pressure, material );
            if constexpr ( requires {
                               Model::EOSType::meanCharge( rho, pressure, eos );
                           } )
            {
                // Pressure is nearly constant across a coexistence isotherm.
                // Evaluate the FEOS charge and temperature from energy
                // directly.
                if ( rho > 0 )
                {
                    Scalar thermal = conserved[Model::ConservedIndex::E];
                    for ( std::size_t d = 0; d < Dim; ++d )
                    {
                        const Scalar m =
                            conserved[Model::ConservedIndex::rhou + d];
                        thermal -= 0.5 * m * m / rho;
                    }
                    const Scalar t = Kokkos::fmax(
                        Model::EOSType::temperature( rho, thermal, eos ),
                        material.temperature_floor );
                    const Scalar z = Model::EOSType::meanCharge( rho, t, eos );
                    s = { z * rho /
                              ( material.atomic_mass_A * physics::atomic_mass ),
                          t, z };
                }
            }
            else if constexpr ( requires {
                                    Model::electronState(
                                        conserved, prim, eos,
                                        s.electron_density,
                                        s.electron_temperature,
                                        s.effective_charge );
                                } )
            {
                Model::electronState( conserved, prim, eos, s.electron_density,
                                      s.electron_temperature,
                                      s.effective_charge );
                s.electron_temperature = Kokkos::fmax(
                    s.electron_temperature, material.temperature_floor );
            }
            if constexpr ( model::ConservativeLevelSet<Model> )
            {
                full( b, n, 0 ) = s.electron_density;
                full( b, n, 1 ) = s.electron_temperature;
                full( b, n, 2 ) = s.effective_charge;
                liquid( b, n, 0 ) = Kokkos::fmin(
                    1.0,
                    Kokkos::fmax( 0.0, prim[Model::PrimitiveIndex::alpha] ) );
                if ( metal_optics.enabled )
                {
                    // Diffuse liquid tails are not a physical plasma corona.
                    // Condensed material is handled at alpha=1/2; only the
                    // gas contributes to propagation outside that surface.
                    Model::electronState(
                        conserved, prim, eos, s.electron_density,
                        s.electron_temperature, s.effective_charge, false );
                    s.electron_temperature = Kokkos::fmax(
                        s.electron_temperature, material.temperature_floor );
                }
            }
            v( b, n, 0 ) = s.electron_density;
            v( b, n, 1 ) = s.electron_temperature;
            v( b, n, 2 ) = s.effective_charge;
        } );
    int local_bad = 0, global_bad = 0;
    Kokkos::deep_copy( local_bad, invalid );
    MPI_Allreduce( &local_bad, &global_bad, 1, MPI_INT, MPI_SUM,
                   mesh.globalGrid()->comm() );
    if ( global_bad )
    {
        const auto host =
            Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace{}, u );
        int rank = mesh.globalGrid()->commRank();
        int reporter = local_bad ? rank : std::numeric_limits<int>::max();
        int first_rank;
        MPI_Allreduce( &reporter, &first_rank, 1, MPI_INT, MPI_MIN,
                       mesh.globalGrid()->comm() );
        std::string detail;
        if ( rank == first_rank )
        {
            for ( int b = 0; b < mesh.numLocalBlocks() && detail.empty(); ++b )
                for ( int n = 0; n < count && detail.empty(); ++n )
                {
                    const int i = n % p.extent[0];
                    const int j = ( n / p.extent[0] ) % p.extent[1];
                    const int k = n / ( p.extent[0] * p.extent[1] );
                    Scalar conserved[Model::ConservedIndex::ncons],
                        prim[Model::PrimitiveIndex::nprim]{};
                    for ( int c = 0; c < Model::ConservedIndex::ncons; ++c )
                        conserved[c] = mesh::component( host, b, i, j, k, c );
                    const Scalar rho = conserved[Model::ConservedIndex::rho];
                    if ( rho > 0.0 )
                        Model::consToPrim( conserved, prim, eos );
                    const Scalar pressure = prim[Model::PrimitiveIndex::p];
                    if ( !admissiblePlasmaState<Model>( conserved, prim, eos ) )
                    {
                        bool owned = true;
                        const int coord[3] = { i, j, k };
                        for ( std::size_t d = 0; d < Dim; ++d )
                            owned = owned && coord[d] >= p.ng &&
                                    coord[d] < p.ng + mesh.blockCells()[d];
                        std::ostringstream text;
                        text.precision( 17 );
                        text << " rank=" << rank << " local_block=" << b
                             << " cell=(" << i << ',' << j << ',' << k << ')'
                             << ( owned ? " owned" : " halo" ) << " rho=" << rho
                             << " p=" << pressure
                             << " E=" << conserved[Model::ConservedIndex::E];
                        if constexpr ( model::ConservativeLevelSet<Model> )
                            text << " alpha="
                                 << prim[Model::PrimitiveIndex::alpha]
                                 << " p+p_inf_liquid="
                                 << pressure + eos.liquid.pressure_offset
                                 << " p+p_inf_gas="
                                 << pressure + eos.gas.pressure_offset;
                        detail = text.str();
                    }
                }
        }
        int length = static_cast<int>( detail.size() );
        MPI_Bcast( &length, 1, MPI_INT, first_rank, mesh.globalGrid()->comm() );
        detail.resize( length );
        MPI_Bcast( detail.data(), length, MPI_CHAR, first_rank,
                   mesh.globalGrid()->comm() );
        throw std::runtime_error(
            "laser: nonphysical hydro state in plasma reconstruction;" +
            detail );
    }

    const auto dx = mesh.template blockCellSizes<PlasmaMemory>();
    Kokkos::parallel_for(
        "laser_plasma_slopes",
        Kokkos::RangePolicy<ExecutionSpace>( 0, mesh.numLocalBlocks() * count ),
        KOKKOS_LAMBDA( int q ) {
            // NVCC requires capture before the first if constexpr.
            (void)metal_optics;
            (void)liquid;
            (void)eos;
            (void)dx;
            const int b = q / count, n = q % count;
            const int coord[3] = { n % extent[0], ( n / extent[0] ) % extent[1],
                                   n / ( extent[0] * extent[1] ) };
            const int stride[3] = { 1, extent[0], extent[0] * extent[1] };
            if constexpr ( model::ConservativeLevelSet<Model> )
                if ( metal_optics.enabled )
                    for ( std::size_t d = 0; d < Dim; ++d )
                        if ( coord[d] > 0 && coord[d] + 1 < extent[d] )
                            liquid( b, n, 1 + d ) =
                                ( multiphase::levelSetDistance(
                                      liquid( b, n - stride[d], 0 ),
                                      eos.interface_width ) -
                                  multiphase::levelSetDistance(
                                      liquid( b, n + stride[d], 0 ),
                                      eos.interface_width ) ) /
                                ( 2.0 * dx( b, d ) );
            for ( int f = 0; f < 2; ++f )
            {
                Scalar slope[Dim], excursion = 0.0;
                for ( std::size_t d = 0; d < Dim; ++d )
                {
                    slope[d] = 0.0;
                    if ( coord[d] > 0 && coord[d] + 1 < extent[d] )
                    {
                        const Scalar left = v( b, n - stride[d], f );
                        const Scalar right = v( b, n + stride[d], f );
                        const Scalar center = v( b, n, f );
                        slope[d] = math::minmod(
                            ( right - left ) / ( 2.0 * dx( b, d ) ),
                            2.0 * ( center - left ) / dx( b, d ),
                            2.0 * ( right - center ) / dx( b, d ) );
                    }
                    excursion += 0.5 * Kokkos::abs( slope[d] ) * dx( b, d );
                }
                // A multidimensional rescaling is necessary: independent MC
                // slopes alone do not guarantee positivity at cell corners.
                const Scalar floor = f == 0 ? 0.0 : material.temperature_floor;
                const Scalar scale =
                    excursion > 0.0
                        ? Kokkos::fmin(
                              1.0, Kokkos::fmax( 0.0, v( b, n, f ) - floor ) /
                                       excursion )
                        : 1.0;
                for ( std::size_t d = 0; d < Dim; ++d )
                    v( b, n, 3 + f * Dim + d ) = scale * slope[d];
            }
        } );
    Kokkos::fence();
    return p;
}
} // namespace laser
} // namespace heliosk

#endif // end HELIOSK_LASER_PLASMA_STATE_HPP

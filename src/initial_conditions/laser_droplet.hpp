//---------------------------------------------------------------------------//
/*! \file laser_droplet.hpp
    \brief Circular/spherical SI fluid target for laser
   heating.
 */
#ifndef HELIOSK_INITIAL_CONDITIONS_LASER_DROPLET_HPP
#define HELIOSK_INITIAL_CONDITIONS_LASER_DROPLET_HPP

#include "initial_conditions/cell_state.hpp"
#include "laser/laser_config.hpp"
#include "physics/physical_constants.hpp"
namespace heliosk
{
namespace initial_conditions
{
template <class M>
struct LaserDroplet
{
    using ModelType = M;
    Kokkos::Array<Scalar, Dim> center;
    Scalar radius, interface_width, density, ambient_density, pressure;
    Scalar temperature, ambient_temperature;

    //! Copy the host configuration into a device-callable initial condition.
    LaserDroplet( const laser::PlasmaConfig& material,
                  const laser::DropletConfig& droplet )
        : radius( droplet.radius )
        , interface_width( droplet.interface_width )
        , density( droplet.density )
        , ambient_density( droplet.ambient_density )
        , pressure( 0 )
        , temperature( droplet.temperature )
        , ambient_temperature( droplet.ambient_temperature )
    {
        if constexpr ( !model::eos::Tabulated<typename M::EOSType> )
            pressure = ( 1.0 + material.ionization_Z ) * density /
                       ( material.atomic_mass_A * physics::atomic_mass ) *
                       physics::boltzmann * temperature;
        for ( std::size_t d = 0; d < Dim; ++d )
            center[d] = droplet.center[d];
    }

    KOKKOS_INLINE_FUNCTION void
    operator()( const Kokkos::Array<Scalar, Dim>& x,
                const Kokkos::Array<Scalar, Dim>& /*xi*/, Scalar* U,
                const typename M::Params& params ) const noexcept
    {
        Scalar distance2 = 0.0;
        for ( std::size_t d = 0; d < Dim; ++d )
            distance2 += ( x[d] - center[d] ) * ( x[d] - center[d] );
        const Scalar fraction =
            interface_width == 0
                ? Scalar( distance2 < radius * radius )
                : 0.5 * ( 1.0 -
                          Kokkos::tanh( ( Kokkos::sqrt( distance2 ) - radius ) /
                                        interface_width ) );
        const Scalar rho =
            ambient_density + ( density - ambient_density ) * fraction;
        if constexpr ( model::eos::Tabulated<typename M::EOSType> )
        {
            // Initialize a single equilibrium fluid. There is no advected
            // indicator and no surface source of mass or latent heat.
            const Scalar t =
                temperature +
                ( 1 - fraction ) * ( ambient_temperature - temperature );
            for ( int m = 0; m < M::ncons(); ++m )
                U[m] = 0;
            U[M::ConservedIndex::rho] = rho;
            U[M::ConservedIndex::E] =
                rho * M::EOSType::specificEnergy( rho, t, params );
            return;
        }
        Scalar P[M::PrimitiveIndex::nprim]{};
        P[M::PrimitiveIndex::rho] = rho;
        // Uniform pressure avoids launching a spurious initial blast wave.
        // Temperature varies inversely with density under the ideal-1T EOS.
        P[M::PrimitiveIndex::p] = pressure;
        M::primToCons( P, U, params );
    }
};
} // namespace initial_conditions
} // namespace heliosk

#endif // end HELIOSK_INITIAL_CONDITIONS_LASER_DROPLET_HPP

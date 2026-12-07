#ifndef HELIOSK_CASE_LASER_DROPLET_HPP
#define HELIOSK_CASE_LASER_DROPLET_HPP

#include "case/case_base.hpp"
#include "laser/laser_config.hpp"
#include "physics/physical_constants.hpp"

/*! \file laser_droplet.hpp
    \brief Pressure-balanced circular/spherical SI fluid target for laser
   heating.
 */
namespace heliosk
{
namespace cases
{
template <class M>
struct LaserDroplet
{
    using ModelType = M;
    laser::PlasmaConfig material;
    laser::DropletConfig droplet;

    KOKKOS_INLINE_FUNCTION void
    operator()( const Kokkos::Array<Scalar, Dim>& x,
                const Kokkos::Array<Scalar, Dim>& /*xi*/, Scalar* U,
                const typename M::Params& params ) const noexcept
    {
        Scalar distance2 = 0.0;
        for ( std::size_t d = 0; d < Dim; ++d )
            distance2 +=
                ( x[d] - droplet.center[d] ) * ( x[d] - droplet.center[d] );
        const Scalar fraction =
            0.5 * ( 1.0 - Kokkos::tanh(
                              ( Kokkos::sqrt( distance2 ) - droplet.radius ) /
                              droplet.interface_width ) );
        Scalar P[M::PIdx::nprim]{};
        P[M::PIdx::rho] =
            droplet.ambient_density +
            ( droplet.density - droplet.ambient_density ) * fraction;
        // Uniform pressure avoids launching a spurious initial blast wave.
        // Temperature varies inversely with density under the ideal-1T EOS.
        P[M::PIdx::p] = ( 1.0 + material.ionization_Z ) * droplet.density /
                        ( material.atomic_mass_A * physics::atomic_mass ) *
                        physics::boltzmann * droplet.temperature;
        M::primToCons( P, U, params );
    }
};
} // namespace cases
} // namespace heliosk

#endif // end HELIOSK_CASE_LASER_DROPLET_HPP

//---------------------------------------------------------------------------//
/*! \file laser_plasma.hpp
    \brief SI, pre-ionized ramp and planar fluid-target optical demonstrations.
 */
#ifndef HELIOSK_INITIAL_CONDITIONS_LASER_PLASMA_HPP
#define HELIOSK_INITIAL_CONDITIONS_LASER_PLASMA_HPP

#include "initial_conditions/cell_state.hpp"
#include "laser/laser_config.hpp"
#include "laser/optics.hpp"
#include "physics/physical_constants.hpp"
namespace heliosk
{
namespace initial_conditions
{
template <class M>
struct LaserPlasma
{
    using ModelType = M;
    laser::PlasmaConfig material;
    Scalar nc;
    bool slab;

    KOKKOS_INLINE_FUNCTION void
    operator()( const Kokkos::Array<Scalar, Dim>& /*x*/,
                const Kokkos::Array<Scalar, Dim>& xi, Scalar* U,
                const typename M::Params& params ) const noexcept
    {
        const Scalar fraction =
            slab ? 0.01 + 4.99 * 0.5 *
                              ( 1.0 + Kokkos::tanh( ( xi[0] - 0.5 ) / 0.025 ) )
                 : Kokkos::fmax( 1.0e-5, 1.2 * xi[0] );
        const Scalar z = material.ionization_Z;
        const Scalar ni = fraction * nc / z;
        const Scalar temperature = slab ? 1.0e6 / ( 1.0 + fraction ) : 1.0e6;
        Scalar P[M::PrimitiveIndex::nprim]{};
        P[M::PrimitiveIndex::rho] =
            ni * material.atomic_mass_A * physics::atomic_mass;
        P[M::PrimitiveIndex::p] =
            ( 1.0 + z ) * ni * physics::boltzmann * temperature;
        M::primToCons( P, U, params );
    }
};
} // namespace initial_conditions
} // namespace heliosk

#endif // end HELIOSK_INITIAL_CONDITIONS_LASER_PLASMA_HPP

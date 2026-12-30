//---------------------------------------------------------------------------//
/*! \file all_speed_hllc.hpp
    \brief HLLC-LM with pressure-sensitive HLLE dissipation at strong shocks.
*/
#ifndef HELIOSK_HYDRO_RIEMANN_ALL_SPEED_HLLC_HPP
#define HELIOSK_HYDRO_RIEMANN_ALL_SPEED_HLLC_HPP

#include "hydro/acoustics/adiabatic.hpp"
#include "hydro/riemann/hll.hpp"
#include "hydro/riemann/hllc.hpp"
#include "hydro/riemann/wave_speed/roe_average.hpp"
#include "model/eos/ideal_gas.hpp"
#include "model/eos/stiffened_gas.hpp"

namespace heliosk
{
namespace riemann
{

//! Retain HLLC contact resolution at equal pressure. Near a strong shock
//! add shear and contact dissipation on transverse faces as well, where the
//! normal Mach number alone cannot distinguish a shock from smooth flow.
template <class M>
    requires std::same_as<typename M::EOSType, model::eos::IdealGas> ||
             std::same_as<typename M::EOSType, model::eos::StiffenedGas> ||
             model::eos::Tabulated<typename M::EOSType>
struct AllSpeedHLLC
{
    using ModelType = M;
    using Params = typename M::Params;
    using Wave = RoeAverage<M, hydro::Adiabatic<M>>;
    using Contact = HLLC<M, Wave, LowMachOn<0.1>>;
    using Shock = HLLE<M, Wave>;

    KOKKOS_INLINE_FUNCTION static Scalar pressureJump( Scalar a, Scalar b )
    {
        return Kokkos::abs( a - b ) / ( a + b );
    }

    //! Measure a pressure difference against the acoustic pressure scale.
    KOKKOS_INLINE_FUNCTION static Scalar pressureJump( Scalar a, Scalar b,
                                                       const Params& params )
    {
        if constexpr ( std::same_as<typename M::EOSType,
                                    model::eos::StiffenedGas> )
            return Kokkos::abs( a - b ) / ( ( a + params.pressure_offset ) +
                                            ( b + params.pressure_offset ) );
        else
            return pressureJump( a, b );
    }

    KOKKOS_INLINE_FUNCTION static void solve( const Params& params,
                                              const Scalar* l, const Scalar* r,
                                              int dir, Scalar* flux )
    {
        Scalar speed;
        solve( params, l, r, dir, flux, speed );
    }

    KOKKOS_INLINE_FUNCTION static void
    solve( const Params& params, const Scalar* l, const Scalar* r, int dir,
           Scalar* flux, Scalar& speed, Scalar nearby_jump = 0 )
    {
        constexpr int p = M::PrimitiveIndex::p;
        const Scalar jump =
            Kokkos::max( nearby_jump, pressureJump( l[p], r[p], params ) );
        if ( jump >= 0.25 )
        {
            Shock::solve( params, l, r, dir, flux, speed );
            return;
        }
        Contact::solve( params, l, r, dir, flux, speed );
        if ( jump <= 0.05 )
            return;
        Scalar hlle[M::ncons()], hlle_speed;
        Shock::solve( params, l, r, dir, hlle, hlle_speed );
        const Scalar fraction = ( jump - 0.05 ) / 0.2;
        for ( int m = 0; m < M::ncons(); ++m )
            flux[m] += fraction * ( hlle[m] - flux[m] );
        speed += fraction * ( hlle_speed - speed );
    }
};

} // namespace riemann
} // namespace heliosk

#endif // end HELIOSK_HYDRO_RIEMANN_ALL_SPEED_HLLC_HPP

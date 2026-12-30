//---------------------------------------------------------------------------//
/*!
  \file cut_cell_model.hpp
  \brief Two inviscid fluids occupying disjoint parts of a Cartesian cell.

  The two Euler vectors are integrals divided by the full cell volume.
  A vanishing phase has zero mass, momentum and energy. Neither stencil
  extensions nor interface traces belong to the conserved state.
*/
#ifndef HELIOSK_MODEL_CUT_CELL_MODEL_HPP
#define HELIOSK_MODEL_CUT_CELL_MODEL_HPP

#include "model/eos/feos.hpp"
#include "model/sharp_interface_model.hpp"

namespace heliosk
{
namespace model
{
//---------------------------------------------------------------------------//
struct CutCellEOS
{
    enum class Law
    {
        IdealGas,
        StiffenedGas,
        Feos
    };

    struct Material : StiffenedMaterial
    {
        Law law = Law::StiffenedGas;
        eos::Feos::Params table{};

        bool valid() const
        {
            if ( law == Law::Feos )
                return eos::Feos::valid( table );
            return eos::StiffenedGas::valid( *this ) &&
                   ( law == Law::StiffenedGas ||
                     ( law == Law::IdealGas && pressure_offset == 0 ) );
        }

        KOKKOS_INLINE_FUNCTION Scalar soundSpeedSquared( const Scalar* w ) const
        {
            const Scalar rho = w[0], p = w[Dim + 1];
            if ( law == Law::Feos )
                return eos::Feos::soundSpeedSquared( rho, p, table );
            return eos::StiffenedGas::soundSpeedSquared( rho, p, *this );
        }

        KOKKOS_INLINE_FUNCTION bool supports( Scalar rho, Scalar p,
                                              Scalar minimum ) const
        {
            if ( law != Law::Feos )
                return eos::StiffenedGas::admissiblePressure( p, *this,
                                                              minimum );
            using E = eos::Feos;
            return rho >= table.density()[0] &&
                   rho <= table.density()[table.nr - 1] &&
                   p >= E::pressureAtTemperature(
                            rho, E::minimumTemperature( table ), table ) &&
                   p <= E::pressureAtTemperature(
                            rho, E::maximumTemperature( table ), table );
        }
    };

    struct Params
    {
        Material liquid, gas;
        int reinitialization_interval = 1;
        int reinitialization_steps = 4;
        Scalar reinitialization_cfl = 0.3;
        static constexpr bool preserve_cut_geometry = true;
        static constexpr Scalar surface_tension = 0;
        static constexpr Scalar capillary_cfl = 0.5;

        KOKKOS_INLINE_FUNCTION const Material& phase( int phase ) const
        {
            return phase == 0 ? liquid : gas;
        }
    };

    static bool valid( const Params& p )
    {
        return p.liquid.valid() && p.gas.valid() &&
               p.reinitialization_interval == 1 &&
               p.reinitialization_steps > 0 && p.reinitialization_steps <= 20 &&
               p.reinitialization_cfl > 0 && p.reinitialization_cfl <= 1. / Dim;
    }
};

//---------------------------------------------------------------------------//
struct CutCellModel
{
    using EOSType = CutCellEOS;
    using Params = EOSType::Params;
    using Material = EOSType::Material;
    using AnalyticPhase = SharpPhaseModel;
    using TabulatedPhase = EulerModel<eos::Feos>;
    using ConservedIndex = SharpInterfaceModel::ConservedIndex;
    using PrimitiveIndex = SharpInterfaceModel::PrimitiveIndex;

    static constexpr bool uses_euler_flux = true;
    static constexpr bool has_sharp_interface = true;
    static constexpr bool has_material_cut_cells = true;
    static constexpr int phase_components = Dim + 2;

    KOKKOS_INLINE_FUNCTION static constexpr int ncons()
    {
        return ConservedIndex::ncons;
    }
    KOKKOS_INLINE_FUNCTION static constexpr int nprim()
    {
        return PrimitiveIndex::nprim;
    }
    KOKKOS_INLINE_FUNCTION static constexpr int numMass() { return 2; }
    KOKKOS_INLINE_FUNCTION static constexpr Kokkos::Array<int, 2> massIndices()
    {
        return { 0, phase_components };
    }
    KOKKOS_INLINE_FUNCTION static bool isNormalMomentum( int c, int d )
    {
        return SharpInterfaceModel::isNormalMomentum( c, d );
    }
    KOKKOS_INLINE_FUNCTION static Scalar getDensity( const Scalar* w )
    {
        return w[PrimitiveIndex::rho];
    }

    KOKKOS_INLINE_FUNCTION static Scalar fraction( Scalar alpha, int phase )
    {
        return phase == 0 ? alpha : 1 - alpha;
    }

    //! An ideal gas is the zero-offset member of the stiffened-gas family.
    KOKKOS_INLINE_FUNCTION static void
    phaseConserved( const Scalar* w, Scalar* q, const Material& m )
    {
        if ( m.law == EOSType::Law::Feos )
            EulerModel<eos::Feos>::primToCons( w, q, m.table );
        else
            SharpPhaseModel::primToCons( w, q, m );
    }

    KOKKOS_INLINE_FUNCTION static void
    phasePrimitive( const Scalar* q, Scalar* w, const Material& m )
    {
        if ( m.law == EOSType::Law::Feos )
            EulerModel<eos::Feos>::consToPrim( q, w, m.table );
        else
            SharpPhaseModel::consToPrim( q, w, m );
    }

    KOKKOS_INLINE_FUNCTION static void primToCons( const Scalar* w, Scalar* q,
                                                   const Params& params )
    {
        using C = ConservedIndex;
        using P = PrimitiveIndex;
        q[C::phi] = w[P::phi];
        q[C::alpha] = w[P::alpha];
        for ( int k = 0; k < 2; ++k )
        {
            const int offset = k * phase_components;
            const Scalar a = fraction( w[P::alpha], k );
            if ( a > 0 )
                phaseConserved( w + P::liquid + offset, q + offset,
                                params.phase( k ) );
            for ( int c = 0; c < phase_components; ++c )
                q[offset + c] = a > 0 ? a * q[offset + c] : 0;
        }
    }

    //! Emit separate phase traces and the local majority material for plots.
    KOKKOS_INLINE_FUNCTION static void consToPrim( const Scalar* q, Scalar* w,
                                                   const Params& params )
    {
        using C = ConservedIndex;
        using P = PrimitiveIndex;
        const Scalar alpha = q[C::alpha];
        for ( int k = 0; k < 2; ++k )
        {
            const int offset = k * phase_components;
            const Scalar a = fraction( alpha, k );
            Scalar* phase = w + P::liquid + offset;
            if ( a > 0 )
            {
                Scalar u[phase_components];
                for ( int c = 0; c < phase_components; ++c )
                    u[c] = q[offset + c] / a;
                phasePrimitive( u, phase, params.phase( k ) );
            }
            else
                for ( int c = 0; c < phase_components; ++c )
                    phase[c] = 0;
        }
        const int selected = alpha >= 0.5 ? P::liquid : P::gas;
        for ( int c = 0; c < phase_components; ++c )
            w[c] = w[selected + c];
        w[P::liquid_mass_fraction] = q[0] / ( q[0] + q[C::gas] );
        w[P::phi] = q[C::phi];
        w[P::alpha] = alpha;
    }

    //! Physical Euler flux per phase, before multiplication by face aperture.
    KOKKOS_INLINE_FUNCTION static void
    fluxFromPrim( const Scalar* w, int dir, Scalar* f, const Params& params )
    {
        for ( int k = 0; k < 2; ++k )
        {
            const int offset = k * phase_components;
            const auto* p = w + PrimitiveIndex::liquid + offset;
            if ( fraction( w[PrimitiveIndex::alpha], k ) == 0 )
                for ( int c = 0; c < phase_components; ++c )
                    f[offset + c] = 0;
            else if ( params.phase( k ).law == EOSType::Law::Feos )
                EulerModel<eos::Feos>::fluxFromPrim( p, dir, f + offset,
                                                     params.phase( k ).table );
            else
                SharpPhaseModel::fluxFromPrim( p, dir, f + offset,
                                               params.phase( k ) );
        }
        f[ConservedIndex::phi] = f[ConservedIndex::alpha] = 0;
    }
    KOKKOS_INLINE_FUNCTION static void
    fluxFromCons( const Scalar* q, int dir, Scalar* f, const Params& params )
    {
        Scalar w[PrimitiveIndex::nprim];
        consToPrim( q, w, params );
        fluxFromPrim( w, dir, f, params );
    }

    KOKKOS_INLINE_FUNCTION static Scalar
    soundSpeedSquared( const Scalar* w, const Params& params )
    {
        using P = PrimitiveIndex;
        return params.phase( w[P::alpha] < 0.5 ).soundSpeedSquared( w );
    }

    static std::vector<std::string> primitiveVarNames()
    {
        auto names = SharpPhaseModel::primitiveVarNames();
        for ( const std::string prefix : { "liquid_", "gas_" } )
            for ( const auto& field : SharpPhaseModel::primitiveVarNames() )
                names.push_back( prefix + field );
        names.insert( names.end(), { "liquid_mass_fraction", "level_set",
                                     "volume_fraction" } );
        return names;
    }
    static std::vector<std::string> conservativeVarNames()
    {
        std::vector<std::string> names;
        for ( const std::string prefix : { "liquid_partial_", "gas_partial_" } )
            for ( const auto& field : SharpPhaseModel::conservativeVarNames() )
                names.push_back( prefix + field );
        names.insert( names.end(), { "level_set", "volume_fraction" } );
        return names;
    }
};

} // namespace model
} // namespace heliosk

#endif // end HELIOSK_MODEL_CUT_CELL_MODEL_HPP

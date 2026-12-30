//---------------------------------------------------------------------------//
/*!
  \file conservation_laws.hpp
  \brief Thermodynamic and transport laws used by finite-volume fluxes.
*/
#ifndef HELIOSK_MODEL_CONSERVATION_LAWS_HPP
#define HELIOSK_MODEL_CONSERVATION_LAWS_HPP

#include <concepts>
#include <type_traits>

#include "math/precision.hpp"

namespace heliosk
{
namespace model
{

namespace eos
{
//! A single phase relates pressure and internal energy at fixed density.
template <class Gas>
concept EquationOfState = std::is_trivially_copyable_v<typename Gas::Params> &&
                          requires( Scalar rho, Scalar p, Scalar rho_e,
                                    const typename Gas::Params& params ) {
                              { Gas::valid( params ) } -> std::same_as<bool>;
                              {
                                  Gas::pressure( rho, rho_e, params )
                              } -> std::same_as<Scalar>;
                              {
                                  Gas::internalEnergy( rho, p, params )
                              } -> std::same_as<Scalar>;
                              {
                                  Gas::soundSpeedSquared( rho, p, params )
                              } -> std::same_as<Scalar>;
                          };
//! Equilibrium tables are indexed by density and temperature. Their
//! admissible range is checked in the conserved variables.
template <class Gas>
concept Tabulated =
    EquationOfState<Gas> && requires( Scalar rho, Scalar rho_e, Scalar t,
                                      const typename Gas::Params& params ) {
        { Gas::inRange( rho, rho_e, params ) } -> std::same_as<bool>;
        { Gas::temperature( rho, rho_e, params ) } -> std::same_as<Scalar>;
        { Gas::specificEnergy( rho, t, params ) } -> std::same_as<Scalar>;
    };
} // namespace eos

//---------------------------------------------------------------------------//
//! Pointwise conservation laws, independent of the mesh and time integrator.
template <class M>
concept PhysicalModel =
    std::is_trivially_copyable_v<typename M::Params> &&
    requires( const Scalar* primitive, const Scalar* conserved, Scalar* state,
              int dir, const typename M::Params& params ) {
        M::PrimitiveIndex::u;
        M::PrimitiveIndex::p;
        { M::ncons() } -> std::same_as<int>;
        { M::nprim() } -> std::same_as<int>;
        { M::primToCons( primitive, state, params ) } -> std::same_as<void>;
        { M::consToPrim( conserved, state, params ) } -> std::same_as<void>;
        {
            M::fluxFromPrim( primitive, dir, state, params )
        } -> std::same_as<void>;
        {
            M::fluxFromCons( conserved, dir, state, params )
        } -> std::same_as<void>;
        { M::getDensity( primitive ) } -> std::same_as<Scalar>;
    };

//! The inviscid part of the momentum and energy flux is Eulerian.
template <class M>
concept EulerFluxModel = PhysicalModel<M> && M::uses_euler_flux;

//! A continuous liquid indicator is transported with the mixture.
template <class M>
concept ConservativeLevelSet = EulerFluxModel<M> && M::has_level_set;

//! A signed distance separates two independently evolving Euler states.
template <class M>
concept SharpInterface = EulerFluxModel<M> && M::has_sharp_interface;

//! Each material owns the conserved integral over its physical subcell.
template <class M>
concept MaterialCutCell = SharpInterface<M> && M::has_material_cut_cells;

//! Transport laws used by the viscous fluxes and the diffusive CFL bound.
template <class M>
concept ViscousModel =
    EulerFluxModel<M> &&
    requires( const typename M::Params& params, Scalar rho, Scalar p,
              const Scalar ( &gradient )[Dim][Dim], int i, int j ) {
        { M::temperature( rho, p ) } -> std::same_as<Scalar>;
        { M::shearViscosity( params ) } -> std::same_as<Scalar>;
        { M::secondViscosity( params ) } -> std::same_as<Scalar>;
        { M::isochoricHeatCapacity( params ) } -> std::same_as<Scalar>;
        { M::thermalConductivity( params ) } -> std::same_as<Scalar>;
        { M::viscousStress( gradient, i, j, params ) } -> std::same_as<Scalar>;
    };

} // namespace model
} // namespace heliosk

#endif // end HELIOSK_MODEL_CONSERVATION_LAWS_HPP
